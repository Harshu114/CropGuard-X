"""
File 4: models/heads.py
Implements:
1. BilinearSegDecoder: Predicts 2-channel 320x320 masks (M_leaf, M_lesion) and continuous
   physically grounded severity ratio (Soft-Intersection of lesion inside leaf).
2. Morphological Band Decomposition (B_core, B_ring, B_halo) via Static INT8 ONNX-native
   `F.max_pool2d` morphological dilation/erosion at 40x40 (R2-AUDIT-04) + Orthogonal Split
   into B_nec (6D necrotic-zone features) and B_sys (6D whole-leaf systemic features) to
   prevent 0/0 collapse on diffuse viral mottling (AUDIT-03).
3. LesionGatedClsHead with BiophysicalProj (12 -> 16 -> 10 = 368 params) fused into the
   10-class diagnostic logits.
4. Learned AbstainHead auxiliary logit branch.
"""

from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


class BilinearSegDecoder(nn.Module):
    """
    Lightweight segmentation decoder producing dual-channel high-resolution (320x320) masks:
      Channel 0: Whole-leaf silhouette logits (L_leaf)
      Channel 1: Necrotic/chlorotic lesion mask logits (L_lesion)
    Plus physically grounded soft-intersection severity estimation in [0, 1].
    """
    def __init__(self, in_channels: int = 96, mid_channels: int = 48) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.Hardswish(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.Hardswish(inplace=True),
        )
        self.mask_out = nn.Conv2d(mid_channels, 2, kernel_size=1, bias=True)

    def forward(self, p3_fused: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = F.interpolate(p3_fused, size=(80, 80), mode="bilinear", align_corners=False)
        x = self.conv1(x)
        x = F.interpolate(x, size=(160, 160), mode="bilinear", align_corners=False)
        x = self.conv2(x)
        logits_160 = self.mask_out(x)
        seg_logits = F.interpolate(logits_160, size=(320, 320), mode="bilinear", align_corners=False)

        probs = torch.sigmoid(seg_logits)
        m_leaf = probs[:, 0:1]
        m_lesion = probs[:, 1:2]

        m_leaf_40 = F.avg_pool2d(m_leaf, kernel_size=8, stride=8)
        m_lesion_40 = F.avg_pool2d(m_lesion, kernel_size=8, stride=8)

        intersection = (m_lesion * m_leaf).sum(dim=(2, 3))
        leaf_area = m_leaf.sum(dim=(2, 3)) + 1e-5
        severity = torch.clamp(intersection / leaf_area, 0.0, 1.0)

        return {
            "seg_logits": seg_logits,
            "M_leaf": m_leaf,
            "M_lesion": m_lesion,
            "M_leaf_40": m_leaf_40,
            "M_lesion_40": m_lesion_40,
            "severity": severity,
        }


class BiophysicalProj(nn.Module):
    """
    Projects the 12D orthogonal biophysical vector B_total = [B_nec (6D) || B_sys (6D)]
    into 10-class log-Space adjustments:
      Linear(12, 16, bias=True)  -> 12*16 + 16 = 208 params
      Hardswish()                -> 0 params
      Linear(16, 10, bias=False) -> 16*10 = 160 params
      Total = 368 parameters (AUDIT-05 & R2-AUDIT-02).
    """
    def __init__(self, in_dim: int = 12, hidden_dim: int = 16, num_classes: int = 10) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim, bias=True)
        self.act = nn.Hardswish(inplace=True)
        self.fc2 = nn.Linear(hidden_dim, num_classes, bias=False)

    def forward(self, b_total: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(b_total)))


def compute_morphological_biophysical_features(
    s_final: torch.Tensor,
    t0: torch.Tensor,
    r_map: torch.Tensor,
    k_map: torch.Tensor,
    vein_ridge_40: torch.Tensor,
    m_leaf_40: torch.Tensor,
    m_lesion_40: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """
    Implements AUDIT-03 (Orthogonal B_nec / B_sys Split) and R2-AUDIT-04 (Static INT8 ONNX-Native
    Core / Ring / Halo Morphological Band Decomposition via `F.max_pool2d`).
    """
    eps = 1e-4
    m_core = -F.max_pool2d(-m_lesion_40, kernel_size=3, stride=1, padding=1)
    m_dilated = F.max_pool2d(m_lesion_40, kernel_size=3, stride=1, padding=1)
    m_ring = torch.clamp(m_lesion_40 - m_core, min=0.0)
    m_halo = torch.clamp(m_dilated - m_lesion_40, min=0.0) * m_leaf_40

    u = s_final[:, 0:1]
    v = s_final[:, 1:2]
    w = s_final[:, 2:3]

    core_sum = m_core.sum(dim=(2, 3)) + eps
    ring_sum = m_ring.sum(dim=(2, 3)) + eps
    halo_sum = m_halo.sum(dim=(2, 3)) + eps
    lesion_sum = m_lesion_40.sum(dim=(2, 3)) + eps
    leaf_sum = m_leaf_40.sum(dim=(2, 3)) + eps

    # B_nec (6D): Pooled strictly on Core / Ring / Halo masks
    w_core = (w * m_core).sum(dim=(2, 3)) / core_sum
    w_ring = (w * m_ring).sum(dim=(2, 3)) / ring_sum
    b_nec_0_target_contrast = w_core - w_ring

    v_halo = (v * m_halo).sum(dim=(2, 3)) / halo_sum
    v_ring = (v * m_ring).sum(dim=(2, 3)) / ring_sum
    b_nec_1_halo_shift = v_halo - v_ring

    b_nec_2_vein_arrest = (vein_ridge_40 * (1.0 - k_map) * m_ring).sum(dim=(2, 3)) / ring_sum
    b_nec_3_margin_flux = (u * r_map * m_ring).sum(dim=(2, 3)) / ring_sum
    b_nec_4_foci_peak = (t0 * m_lesion_40).sum(dim=(2, 3)) / lesion_sum
    b_nec_5_area_ratio = torch.clamp(lesion_sum / leaf_sum, 0.0, 1.0)

    b_nec = torch.cat(
        [
            b_nec_0_target_contrast,
            b_nec_1_halo_shift,
            b_nec_2_vein_arrest,
            b_nec_3_margin_flux,
            b_nec_4_foci_peak,
            b_nec_5_area_ratio,
        ],
        dim=1,
    )

    # B_sys (6D): Pooled across the whole-leaf silhouette M_leaf_40 (AUDIT-03)
    u_leaf_mean = (u * m_leaf_40).sum(dim=(2, 3)) / leaf_sum
    v_leaf_mean = (v * m_leaf_40).sum(dim=(2, 3)) / leaf_sum
    v_leaf_var = ((v - v_leaf_mean.unsqueeze(-1).unsqueeze(-1)) ** 2 * m_leaf_40).sum(dim=(2, 3)) / leaf_sum
    r_leaf_mean = (r_map * m_leaf_40).sum(dim=(2, 3)) / leaf_sum
    k_leaf_mean = (k_map * m_leaf_40).sum(dim=(2, 3)) / leaf_sum
    vein_chlorosis_coupling = (v * vein_ridge_40 * m_leaf_40).sum(dim=(2, 3)) / leaf_sum

    b_sys = torch.cat(
        [
            u_leaf_mean,
            v_leaf_mean,
            torch.sqrt(v_leaf_var + eps),
            r_leaf_mean,
            k_leaf_mean,
            vein_chlorosis_coupling,
        ],
        dim=1,
    )

    b_total = torch.cat([b_nec, b_sys], dim=1)
    return {
        "B_nec": b_nec,
        "B_sys": b_sys,
        "B_total": b_total,
        "M_core_40": m_core,
        "M_ring_40": m_ring,
        "M_halo_40": m_halo,
    }


class LesionGatedClsHead(nn.Module):
    """
    10-Class Disease Classification Head combining lesion-gated visual pooling on C5/P3
    with the 368-parameter BiophysicalProj (FINAL-01).
    """
    def __init__(self, c5_dim: int = 320, p3_dim: int = 96, num_classes: int = 10, biophys_hidden: int = 16) -> None:
        super().__init__()
        self.p3_proj = nn.Sequential(
            nn.Conv2d(p3_dim, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.Hardswish(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Linear(c5_dim + 128, 128, bias=True),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(128, num_classes, bias=True),
        )
        self.biophys_proj = BiophysicalProj(in_dim=12, hidden_dim=biophys_hidden, num_classes=num_classes)

    def forward(
        self,
        c5: torch.Tensor,
        p3_fused: torch.Tensor,
        m_lesion_40: torch.Tensor,
        m_leaf_40: torch.Tensor,
        b_total: torch.Tensor,
    ) -> torch.Tensor:
        c5_pool = F.adaptive_avg_pool2d(c5, 1).flatten(1)
        p3_feat = self.p3_proj(p3_fused)
        gate_weight = 0.65 * m_lesion_40 + 0.35 * m_leaf_40 + 1e-4
        p3_gated = (p3_feat * gate_weight).sum(dim=(2, 3)) / gate_weight.sum(dim=(2, 3))

        vis_logits = self.classifier(torch.cat([c5_pool, p3_gated], dim=1))
        bio_logits = self.biophys_proj(b_total)
        return vis_logits + bio_logits


class AbstainHead(nn.Module):
    """Auxiliary learned visual epistemic uncertainty head operating on C5 + P3."""
    def __init__(self, c5_dim: int = 320, num_classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(c5_dim + num_classes, 32, bias=True),
            nn.Hardswish(inplace=True),
            nn.Linear(32, 1, bias=True),
        )

    def forward(self, c5: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        c5_pool = F.adaptive_avg_pool2d(c5, 1).flatten(1)
        return torch.sigmoid(self.net(torch.cat([c5_pool, logits], dim=1)))
