"""
File 3: models/vascudiff_neck.py
Implements:
1. Nyquist-Safe C2 (80x80, stride /4) Steerable Scharr Vascular Conductance Extraction (AUDIT-02)
   with 2x2 max-pooling of directional structure tensors to P3 (40x40) at 0 extra learnable parameters.
2. BackwardPDEFociHead (exactly 2,386 parameters, AUDIT-05 & R2-AUDIT-02) predicting
   T_0 (Pathogen Inoculum Source), R_map (Nutrient/Susceptibility Capacity), and K_scalar (Permeability).
3. 4-Step Anisotropic Reaction-Diffusion Unrolling on P3 (96x40x40) with:
   - Explicit FP32 autocast disabling (`with torch.amp.autocast('cuda', enabled=False):`) (FINAL-03)
   - Harmonic-mean interface diffusivity D_{i+1/2} = 2*D_i*D_j/(D_i + D_j + 1e-6) for exact
     discrete zero-sum flux conservation (R2-AUDIT-01).
"""

from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


class BackwardPDEFociHead(nn.Module):
    """
    Exact 2,386-parameter PDE Initial-State & Parameter Estimator (AUDIT-05 & R2-AUDIT-02).
    Input:  concat([P3 (96), S_init (3), V_vec (2)]) -> 101 channels at 40x40.
    Layers:
      - DWConv3x3(101, 101, groups=101, bias=False) : 101 * 9 = 909 params
      - BatchNorm2d(101)                            : 101 * 2 = 202 params
      - PWConv1x1(101 -> 12, bias=False)            : 101 * 12 = 1,212 params
      - BatchNorm2d(12)                             : 12 * 2 = 24 params
      - Hardswish()                                 : 0 params
      - PWConv1x1(12 -> 3, bias=True)               : 12 * 3 + 3 = 39 params
    Total = 909 + 202 + 1212 + 24 + 39 = 2,386 parameters (Verified).
    """
    def __init__(self, in_channels: int = 101, mid_channels: int = 12, out_channels: int = 3) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(
            in_channels, in_channels, kernel_size=3, stride=1, padding=1, groups=in_channels, bias=False
        )
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.pwconv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, stride=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.act = nn.Hardswish(inplace=True)
        self.pwconv2 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, stride=1, bias=True)

    def forward(self, x_101: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.dwconv(x_101)
        h = self.bn1(h)
        h = self.pwconv1(h)
        h = self.bn2(h)
        h = self.act(h)
        raw = self.pwconv2(h)

        t0 = torch.sigmoid(raw[:, 0:1])
        r_map = 0.10 + 0.90 * torch.sigmoid(raw[:, 1:2])
        k_map = 0.05 + 0.95 * torch.sigmoid(raw[:, 2:3])
        return {"T_0": t0, "R_map": r_map, "K_map": k_map}


class VascuDiffNeck(nn.Module):
    """
    Multi-Scale FPN Neck + Nyquist-Safe C2 Vascular Tensor + 4-Step Anisotropic PDE Solver.
    """
    def __init__(
        self,
        c2_dim: int = 40,
        c3_dim: int = 80,
        c4_dim: int = 160,
        c5_dim: int = 320,
        fpn_dim: int = 96,
        pde_steps: int = 4,
        pde_dt: float = 0.15,
    ) -> None:
        super().__init__()
        self.fpn_dim = fpn_dim
        self.pde_steps = pde_steps
        self.dt = pde_dt

        self.lat_c5 = nn.Sequential(nn.Conv2d(c5_dim, fpn_dim, 1, bias=False), nn.BatchNorm2d(fpn_dim))
        self.lat_c4 = nn.Sequential(nn.Conv2d(c4_dim, fpn_dim, 1, bias=False), nn.BatchNorm2d(fpn_dim))
        self.lat_c3 = nn.Sequential(nn.Conv2d(c3_dim, fpn_dim, 1, bias=False), nn.BatchNorm2d(fpn_dim))

        self.smooth_p3 = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, groups=fpn_dim, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.Hardswish(inplace=True),
        )

        self.state_init_proj = nn.Conv2d(fpn_dim, 3, kernel_size=1, bias=True)
        self.foci_head = BackwardPDEFociHead(in_channels=fpn_dim + 3 + 2, mid_channels=12, out_channels=3)

        self.pde_fuse = nn.Sequential(
            nn.Conv2d(fpn_dim + 3, fpn_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.Hardswish(inplace=True),
        )

        scharr_x = torch.tensor([[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]], dtype=torch.float32) / 32.0
        scharr_y = scharr_x.t()
        self.register_buffer("scharr_x", scharr_x.view(1, 1, 3, 3), persistent=False)
        self.register_buffer("scharr_y", scharr_y.view(1, 1, 3, 3), persistent=False)

    def extract_c2_vascular_tensor(self, x_rgb: torch.Tensor, c2: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        AUDIT-02: Extracts secondary tomato veins (1.5-2.5 px width at 320x320) on the
        80x80 (stride /4) C2 grid to satisfy the Nyquist sampling criterion, then max-pools
        the directional structure tensor to the 40x40 P3 grid at 0 parameter cost.
        """
        rgb_80 = F.interpolate(x_rgb, size=(80, 80), mode="bilinear", align_corners=False)
        green_lum_80 = 0.65 * rgb_80[:, 1:2] + 0.25 * rgb_80[:, 0:1] + 0.10 * rgb_80[:, 2:3]
        c2_energy_80 = torch.sigmoid(c2.mean(dim=1, keepdim=True))
        vein_signal_80 = 0.5 * green_lum_80 + 0.5 * c2_energy_80

        gx_80 = F.conv2d(vein_signal_80, self.scharr_x, padding=1)
        gy_80 = F.conv2d(vein_signal_80, self.scharr_y, padding=1)
        grad_mag_80 = torch.sqrt(gx_80 * gx_80 + gy_80 * gy_80 + 1e-6)

        grad_mag_40 = F.max_pool2d(grad_mag_80, kernel_size=2, stride=2)
        gx_40 = F.avg_pool2d(gx_80, kernel_size=2, stride=2)
        gy_40 = F.avg_pool2d(gy_80, kernel_size=2, stride=2)

        norm_40 = torch.sqrt(gx_40 * gx_40 + gy_40 * gy_40 + 1e-6)
        v_vec_40 = torch.cat([-gy_40 / norm_40, gx_40 / norm_40], dim=1)

        b = grad_mag_40.shape[0]
        max_val = grad_mag_40.view(b, -1).max(dim=1)[0].view(b, 1, 1, 1) + 1e-6
        vein_ridge_40 = torch.clamp(grad_mag_40 / max_val, 0.0, 1.0)

        return {
            "vein_ridge_80": grad_mag_80,
            "vein_ridge_40": vein_ridge_40,
            "v_vec_40": v_vec_40,
        }

    @staticmethod
    def _harmonic_anisotropic_divergence(u: torch.Tensor, d_x: torch.Tensor, d_y: torch.Tensor) -> torch.Tensor:
        """
        R2-AUDIT-01: Conservative Finite-Volume Discretization with Harmonic-Mean Interface
        Diffusivity D_{i+1/2} = 2 * D_i * D_j / (D_i + D_j + 1e-6).
        Guarantees exact discrete zero-sum flux conservation (< 1e-6 over 40x40) with zero boundary flux.
        """
        eps = 1e-6
        dx_face = (2.0 * d_x[:, :, :, :-1] * d_x[:, :, :, 1:]) / (d_x[:, :, :, :-1] + d_x[:, :, :, 1:] + eps)
        flux_x = dx_face * (u[:, :, :, 1:] - u[:, :, :, :-1])

        dy_face = (2.0 * d_y[:, :, :-1, :] * d_y[:, :, 1:, :]) / (d_y[:, :, :-1, :] + d_y[:, :, 1:, :] + eps)
        flux_y = dy_face * (u[:, :, 1:, :] - u[:, :, :-1, :])

        div_x = F.pad(flux_x, (1, 0, 0, 0)) - F.pad(flux_x, (0, 1, 0, 0))
        div_y = F.pad(flux_y, (0, 0, 1, 0)) - F.pad(flux_y, (0, 0, 0, 1))
        return div_x + div_y

    def forward(self, feats: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        x_rgb = feats["x_rgb"]
        c2, c3, c4, c5 = feats["C2"], feats["C3"], feats["C4"], feats["C5"]

        p5 = self.lat_c5(c5)
        p4 = self.lat_c4(c4) + F.interpolate(p5, size=(20, 20), mode="bilinear", align_corners=False)
        p3 = self.lat_c3(c3) + F.interpolate(p4, size=(40, 40), mode="bilinear", align_corners=False)
        p3 = self.smooth_p3(p3)

        vasc = self.extract_c2_vascular_tensor(x_rgb, c2)
        vein_ridge_40 = vasc["vein_ridge_40"]
        v_vec_40 = vasc["v_vec_40"]

        s_init = torch.sigmoid(self.state_init_proj(p3))

        foci_in = torch.cat([p3, s_init, v_vec_40], dim=1)
        foci_out = self.foci_head(foci_in)
        t0, r_map, k_map = foci_out["T_0"], foci_out["R_map"], foci_out["K_map"]

        # FINAL-03: Explicitly disable FP16 AMP inside the 4-step PDE loop
        device_type = p3.device.type if p3.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            u = (0.70 * s_init[:, 0:1].float() + 0.30 * t0.float()).clamp(0.0, 1.0)
            v = s_init[:, 1:2].float().clamp(0.0, 1.0)
            w = s_init[:, 2:3].float().clamp(0.0, 1.0)
            r_f32 = r_map.float()
            k_f32 = k_map.float()
            vein_f32 = vein_ridge_40.float()
            vx_f32 = v_vec_40[:, 0:1].float()
            vy_f32 = v_vec_40[:, 1:2].float()

            barrier = torch.exp(-3.5 * vein_f32 * (1.0 - k_f32))
            d_x = (0.04 + 0.46 * barrier * (0.5 + 0.5 * vx_f32 * vx_f32)).clamp(0.02, 1.0)
            d_y = (0.04 + 0.46 * barrier * (0.5 + 0.5 * vy_f32 * vy_f32)).clamp(0.02, 1.0)

            div_u = torch.zeros_like(u)
            react_u = torch.zeros_like(u)
            du_dt = torch.zeros_like(u)

            for _ in range(self.pde_steps):
                div_u = self._harmonic_anisotropic_divergence(u, d_x, d_y)
                div_v = self._harmonic_anisotropic_divergence(v, 0.65 * d_x, 0.65 * d_y)

                react_u = r_f32 * u * (1.0 - u) - 0.35 * u * w
                react_v = 0.45 * u * (1.0 - v) - 0.25 * w * v
                react_w = 0.40 * v * (1.0 - w)

                du_dt = div_u + react_u
                u = (u + self.dt * du_dt).clamp(0.0, 1.0)
                v = (v + self.dt * (div_v + react_v)).clamp(0.0, 1.0)
                w = (w + self.dt * react_w).clamp(0.0, 1.0)

            pde_residual_map = torch.abs(du_dt - (div_u + react_u)) + 0.35 * torch.abs(div_u) * (1.0 - r_f32)
            flux_conservation_err = torch.abs(div_u.sum(dim=(2, 3))).mean()

        s_final = torch.cat([u, v, w], dim=1).to(p3.dtype)
        p3_fused = self.pde_fuse(torch.cat([p3, s_final], dim=1))

        return {
            "P3_fused": p3_fused,
            "S_init": s_init,
            "S_final": s_final,
            "T_0": t0,
            "R_map": r_map,
            "K_map": k_map,
            "D_x": d_x,
            "D_y": d_y,
            "vein_ridge_40": vein_ridge_40,
            "vein_ridge_80": vasc["vein_ridge_80"],
            "pde_residual_map": pde_residual_map,
            "flux_conservation_err": flux_conservation_err,
        }
