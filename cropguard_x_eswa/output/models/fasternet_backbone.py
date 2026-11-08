"""
File 2: models/fasternet_backbone.py
FasterNet-T0 hierarchical 4-stage backbone with Partial Convolution (PConv, r=1/4),
internal non-learnable ImageNet normalization buffer, and multi-scale feature extraction
returning C2 (40x80x80, stride /4), C3 (80x40x40, stride /8), C4 (160x20x20, stride /16),
and C5 (320x10x10, stride /32), alongside the raw normalized RGB tensor for C2 vascular routing.
"""

from typing import Dict, Tuple
import torch
import torch.nn as nn


class PartialConv2d(nn.Module):
    """
    FasterNet Partial Convolution (PConv): applies a 3x3 spatial Conv2d to only
    the first c_p = dim // 4 channels and leaves the remaining 3/4 channels untouched.
    """
    def __init__(self, dim: int, n_div: int = 4) -> None:
        super().__init__()
        self.dim_conv3 = dim // n_div
        self.dim_untouched = dim - self.dim_conv3
        self.partial_conv3 = nn.Conv2d(
            self.dim_conv3, self.dim_conv3, kernel_size=3, stride=1, padding=1, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = torch.split(x, [self.dim_conv3, self.dim_untouched], dim=1)
        x1 = self.partial_conv3(x1)
        return torch.cat((x1, x2), dim=1)


class FasterNetBlock(nn.Module):
    """
    FasterNet-T0 Building Block:
    PConv(3x3, r=1/4) -> PWConv(1x1, expansion=2) -> BN -> Hardswish -> PWConv(1x1) + Residual.
    """
    def __init__(self, dim: int, mlp_ratio: int = 2) -> None:
        super().__init__()
        hidden_dim = int(dim * mlp_ratio)
        self.pconv = PartialConv2d(dim, n_div=4)
        self.pwconv1 = nn.Conv2d(dim, hidden_dim, kernel_size=1, stride=1, bias=False)
        self.bn = nn.BatchNorm2d(hidden_dim)
        self.act = nn.Hardswish(inplace=True)
        self.pwconv2 = nn.Conv2d(hidden_dim, dim, kernel_size=1, stride=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.pconv(x)
        x = self.pwconv1(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.pwconv2(x)
        return shortcut + x


class FasterNetT0Backbone(nn.Module):
    """
    4-Stage FasterNet-T0 Backbone outputting {C2, C3, C4, C5} for 320x320x3 RGB inputs:
      - C2: (B,  40, 80, 80) at stride /4  (Used for Nyquist-safe secondary vein extraction)
      - C3: (B,  80, 40, 40) at stride /8
      - C4: (B, 160, 20, 20) at stride /16
      - C5: (B, 320, 10, 10) at stride /32
    """
    def __init__(
        self,
        in_chans: int = 3,
        dims: Tuple[int, int, int, int] = (40, 80, 160, 320),
        depths: Tuple[int, int, int, int] = (1, 2, 8, 2),
    ) -> None:
        super().__init__()
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )

        # Stem: stride 4 patch embedding -> 40 x 80 x 80
        self.stem = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=4, stride=4, bias=False),
            nn.BatchNorm2d(dims[0]),
        )

        # Stage 1 (C2: 40 x 80 x 80)
        self.stage1 = nn.Sequential(*[FasterNetBlock(dims[0]) for _ in range(depths[0])])

        # Downsample 1->2 (stride 2 -> 80 x 40 x 40)
        self.down1_2 = nn.Sequential(
            nn.Conv2d(dims[0], dims[1], kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(dims[1]),
        )
        self.stage2 = nn.Sequential(*[FasterNetBlock(dims[1]) for _ in range(depths[1])])

        # Downsample 2->3 (stride 2 -> 160 x 20 x 20)
        self.down2_3 = nn.Sequential(
            nn.Conv2d(dims[1], dims[2], kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(dims[2]),
        )
        self.stage3 = nn.Sequential(*[FasterNetBlock(dims[2]) for _ in range(depths[2])])

        # Downsample 3->4 (stride 2 -> 320 x 10 x 10)
        self.down3_4 = nn.Sequential(
            nn.Conv2d(dims[2], dims[3], kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(dims[3]),
        )
        self.stage4 = nn.Sequential(*[FasterNetBlock(dims[3]) for _ in range(depths[3])])

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Accepts raw [0, 1] RGB tensor x of shape (B, 3, 320, 320).
        Returns dictionary with normalized input and C2..C5 feature maps.
        """
        x_norm = (x - self.mean) / self.std
        c2 = self.stage1(self.stem(x_norm))
        c3 = self.stage2(self.down1_2(c2))
        c4 = self.stage3(self.down2_3(c3))
        c5 = self.stage4(self.down3_4(c4))
        return {
            "x_rgb": x,
            "C2": c2,  # (B, 40, 80, 80)
            "C3": c3,  # (B, 80, 40, 40)
            "C4": c4,  # (B, 160, 20, 20)
            "C5": c5,  # (B, 320, 10, 10)
        }
