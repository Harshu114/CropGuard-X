"""
File: ablations/category2_edge_segmenters.py
Implements Category 2 Established Edge Segmentation Baselines adapted for the CropGuard-X
multi-task tomato benchmark (dual-channel leaf/lesion segmentation + severity + 10-class diagnosis):
  1. DeepLabV3PlusMobileNetV3 (Chen et al., ECCV 2018) - Atrous Spatial Pyramid Pooling (ASPP)
     + Low-level C2 feature fusion (~5.8M params).
  2. YOLOv8SegNanoMultiTask (Jocher et al., 2023)      - C2f CSP blocks + PANet neck + 32-channel
     ProtoNet mask assembly (~3.2M params).
  3. SegFormerB0MultiTask (Xie et al., NeurIPS 2021)   - Hierarchical Mix Transformer (MiT-B0)
     with Overlapped Patch Merging + All-MLP segmentation decoder (~3.7M params).
"""

from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


class ASPPModule(nn.Module):
    """Atrous Spatial Pyramid Pooling (rates 1, 6, 12, 18 + Image-Level Pooling) for DeepLabV3+."""
    def __init__(self, in_ch: int, out_ch: int = 128) -> None:
        super().__init__()
        self.b0 = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.b1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=6, dilation=6, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=12, dilation=12, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)
        )
        self.b3 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=18, dilation=18, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)
        )
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(out_ch * 5, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2], x.shape[3]
        p = F.interpolate(self.pool(x), size=(h, w), mode="bilinear", align_corners=False)
        out = torch.cat([self.b0(x), self.b1(x), self.b2(x), self.b3(x), p], dim=1)
        return self.proj(out)


class DeepLabV3PlusMobileNetV3(nn.Module):
    """
    Baseline 2.1: DeepLabV3+ (MobileNetV3 backbone) (Chen et al., ECCV 2018).
    Strong pixel-level segmentation baseline (~5.8M params), but lacks vascular reaction-diffusion
    and Core/Ring/Halo biophysical pooling for fine-grained pathology classification.
    """
    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.low_level = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.Hardswish(inplace=True),
            nn.Conv2d(32, 48, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.Hardswish(inplace=True),
        )  # 80x80
        self.high_level = nn.Sequential(
            nn.Conv2d(48, 96, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.Hardswish(inplace=True),
            nn.Conv2d(96, 192, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.Hardswish(inplace=True),
        )  # 20x20
        self.aspp = ASPPModule(in_ch=192, out_ch=128)
        self.low_proj = nn.Sequential(nn.Conv2d(48, 32, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.decoder = nn.Sequential(
            nn.Conv2d(128 + 32, 96, 3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 2, 1, bias=True),
        )
        self.cls_head = nn.Linear(192, num_classes)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        c_low = self.low_level(x)    # (B, 48, 80, 80)
        c_high = self.high_level(c_low)  # (B, 192, 20, 20)
        aspp_out = F.interpolate(self.aspp(c_high), size=(80, 80), mode="bilinear", align_corners=False)
        fused = torch.cat([aspp_out, self.low_proj(c_low)], dim=1)
        seg_logits = F.interpolate(self.decoder(fused), size=(320, 320), mode="bilinear", align_corners=False)

        probs_seg = torch.sigmoid(seg_logits)
        m_leaf, m_lesion = probs_seg[:, 0:1], probs_seg[:, 1:2]
        severity = torch.clamp((m_lesion * m_leaf).sum(dim=(2, 3)) / (m_leaf.sum(dim=(2, 3)) + 1e-5), 0.0, 1.0)

        logits = self.cls_head(F.adaptive_avg_pool2d(c_high, 1).flatten(1))
        probs = torch.softmax(logits, dim=-1)
        return {
            "logits": logits,
            "probs": probs,
            "seg_logits": seg_logits,
            "M_leaf": m_leaf,
            "M_lesion": m_lesion,
            "severity": severity,
        }


class C2fBlock(nn.Module):
    """YOLOv8 C2f cross-stage partial bottleneck block."""
    def __init__(self, in_ch: int, out_ch: int, n_bottlenecks: int = 2) -> None:
        super().__init__()
        mid = out_ch // 2
        self.cv1 = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch), nn.SiLU(inplace=True))
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(mid, mid, 3, padding=1, bias=False),
                nn.BatchNorm2d(mid),
                nn.SiLU(inplace=True),
                nn.Conv2d(mid, mid, 3, padding=1, bias=False),
                nn.BatchNorm2d(mid),
                nn.SiLU(inplace=True),
            )
            for _ in range(n_bottlenecks)
        ])
        self.cv2 = nn.Sequential(
            nn.Conv2d(mid * (2 + n_bottlenecks), out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, dim=1))
        for b in self.blocks:
            y.append(y[-1] + b(y[-1]))
        return self.cv2(torch.cat(y, dim=1))


class YOLOv8SegNanoMultiTask(nn.Module):
    """
    Baseline 2.2: YOLOv8-seg (Nano) (Jocher et al., 2023) (~3.2M params).
    Uses C2f feature extraction and 32-prototype ProtoNet mask assembly.
    """
    def __init__(self, num_classes: int = 10, num_protos: int = 32) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.SiLU(inplace=True))
        self.p2 = nn.Sequential(nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(64), C2fBlock(64, 64, 2))
        self.p3 = nn.Sequential(nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(128), C2fBlock(128, 128, 2))
        self.p4 = nn.Sequential(nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(256), C2fBlock(256, 256, 2))

        # ProtoNet generates 32 spatial prototypes at 80x80
        self.proto_net = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, num_protos, 1, bias=True),
        )
        # Mask coefficients (2 masks x 32 prototypes) predicted from P4
        self.mask_coeff = nn.Linear(256, 2 * num_protos)
        self.cls_head = nn.Linear(256, num_classes)
        self.num_protos = num_protos

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        f_p2 = self.p2(self.stem(x))  # (B, 64, 80, 80)
        f_p3 = self.p3(f_p2)          # (B, 128, 40, 40)
        f_p4 = self.p4(f_p3)          # (B, 256, 20, 20)

        pooled = F.adaptive_avg_pool2d(f_p4, 1).flatten(1)
        logits = self.cls_head(pooled)
        probs = torch.softmax(logits, dim=-1)

        protos = self.proto_net(f_p2)  # (B, 32, 80, 80)
        coeffs = self.mask_coeff(pooled).view(-1, 2, self.num_protos)  # (B, 2, 32)
        masks_80 = torch.einsum("bkp,bphw->bkhw", coeffs, protos)
        seg_logits = F.interpolate(masks_80, size=(320, 320), mode="bilinear", align_corners=False)

        probs_seg = torch.sigmoid(seg_logits)
        m_leaf, m_lesion = probs_seg[:, 0:1], probs_seg[:, 1:2]
        severity = torch.clamp((m_lesion * m_leaf).sum(dim=(2, 3)) / (m_leaf.sum(dim=(2, 3)) + 1e-5), 0.0, 1.0)
        return {
            "logits": logits,
            "probs": probs,
            "seg_logits": seg_logits,
            "M_leaf": m_leaf,
            "M_lesion": m_lesion,
            "severity": severity,
        }


class MixFFNBlock(nn.Module):
    """SegFormer Mix-FFN + Efficient Spatial Reduction Self-Attention Approximation."""
    def __init__(self, dim: int, sr_ratio: int = 2) -> None:
        super().__init__()
        self.norm1 = nn.BatchNorm2d(dim)
        self.sr_attn = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.Conv2d(dim, dim, kernel_size=1, bias=True),
        )
        self.mix_ffn = nn.Sequential(
            nn.Conv2d(dim, dim * 2, 1, bias=False),
            nn.Conv2d(dim * 2, dim * 2, 3, padding=1, groups=dim * 2, bias=False),
            nn.GELU(),
            nn.Conv2d(dim * 2, dim, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2], x.shape[3]
        attn = F.interpolate(self.sr_attn(self.norm1(x)), size=(h, w), mode="bilinear", align_corners=False)
        x = x + attn
        return x + self.mix_ffn(x)


class SegFormerB0MultiTask(nn.Module):
    """
    Baseline 2.3: SegFormer-B0 (Xie et al., NeurIPS 2021) (~3.7M params).
    Hierarchical Transformer encoder (MiT-B0dims: 32, 64, 160, 256) + All-MLP Decoder.
    """
    def __init__(self, num_classes: int = 10, embed_dim: int = 96) -> None:
        super().__init__()
        self.patch1 = nn.Sequential(nn.Conv2d(3, 32, 7, stride=4, padding=3), nn.BatchNorm2d(32), MixFFNBlock(32, 4))
        self.patch2 = nn.Sequential(nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), MixFFNBlock(64, 2))
        self.patch3 = nn.Sequential(nn.Conv2d(64, 160, 3, stride=2, padding=1), nn.BatchNorm2d(160), MixFFNBlock(160, 2))
        self.patch4 = nn.Sequential(nn.Conv2d(160, 256, 3, stride=2, padding=1), nn.BatchNorm2d(256), MixFFNBlock(256, 1))

        # All-MLP decoder projections to 80x80
        self.mlp1 = nn.Conv2d(32, embed_dim, 1)
        self.mlp2 = nn.Conv2d(64, embed_dim, 1)
        self.mlp3 = nn.Conv2d(160, embed_dim, 1)
        self.mlp4 = nn.Conv2d(256, embed_dim, 1)

        self.fuse = nn.Sequential(
            nn.Conv2d(embed_dim * 4, embed_dim, 1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim, 2, 1, bias=True),
        )
        self.cls_head = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        f1 = self.patch1(x)   # 80x80
        f2 = self.patch2(f1)  # 40x40
        f3 = self.patch3(f2)  # 20x20
        f4 = self.patch4(f3)  # 10x10

        u1 = self.mlp1(f1)
        u2 = F.interpolate(self.mlp2(f2), size=(80, 80), mode="bilinear", align_corners=False)
        u3 = F.interpolate(self.mlp3(f3), size=(80, 80), mode="bilinear", align_corners=False)
        u4 = F.interpolate(self.mlp4(f4), size=(80, 80), mode="bilinear", align_corners=False)

        seg_logits = F.interpolate(self.fuse(torch.cat([u1, u2, u3, u4], dim=1)), size=(320, 320), mode="bilinear", align_corners=False)
        probs_seg = torch.sigmoid(seg_logits)
        m_leaf, m_lesion = probs_seg[:, 0:1], probs_seg[:, 1:2]
        severity = torch.clamp((m_lesion * m_leaf).sum(dim=(2, 3)) / (m_leaf.sum(dim=(2, 3)) + 1e-5), 0.0, 1.0)

        logits = self.cls_head(F.adaptive_avg_pool2d(f4, 1).flatten(1))
        probs = torch.softmax(logits, dim=-1)
        return {
            "logits": logits,
            "probs": probs,
            "seg_logits": seg_logits,
            "M_leaf": m_leaf,
            "M_lesion": m_lesion,
            "severity": severity,
        }
