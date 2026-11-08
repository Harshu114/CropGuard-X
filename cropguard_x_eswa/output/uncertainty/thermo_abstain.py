"""
File 6: uncertainty/thermo_abstain.py
Implements the Entropy-Coupled Thermodynamic PDE Abstention Gate (R2-AUDIT-03):
  S_thermo(x) = H_norm(P(y|x)) * (1 + lambda_H * E_PDE_norm(x))
"""

from typing import Dict
import math
import torch
import torch.nn as nn


class ThermoPDEAbstainGate(nn.Module):
    """
    Zero-parameter Thermodynamic + Information-Theoretic Abstention Gate.
    """
    def __init__(
        self,
        num_classes: int = 10,
        tau_energy: float = 0.42,
        tau_entropy: float = 0.65,
        lambda_h: float = 0.50,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.tau_energy = tau_energy
        self.tau_entropy = tau_entropy
        self.lambda_h = lambda_h
        self.max_entropy = math.log(float(num_classes))

    def forward(
        self,
        probs: torch.Tensor,
        pde_residual_map: torch.Tensor,
        m_leaf_40: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        eps = 1e-6
        clamped_probs = torch.clamp(probs, min=eps, max=1.0)
        shannon_h = -torch.sum(clamped_probs * torch.log(clamped_probs), dim=-1, keepdim=True)
        h_norm = torch.clamp(shannon_h / self.max_entropy, 0.0, 1.0)

        leaf_area = m_leaf_40.sum(dim=(2, 3)) + eps
        e_pde_raw = (pde_residual_map * m_leaf_40).sum(dim=(2, 3)) / leaf_area
        e_pde_norm = torch.tanh(2.5 * e_pde_raw)

        s_thermo = h_norm * (1.0 + self.lambda_h * (e_pde_norm / max(self.tau_energy, eps)))
        abstain_flag = (s_thermo >= self.tau_entropy).to(probs.dtype)
        naive_additive_flag = ((h_norm >= self.tau_entropy) | (e_pde_norm >= self.tau_energy)).to(probs.dtype)

        return {
            "E_PDE": e_pde_norm,
            "H_norm": h_norm,
            "S_thermo": s_thermo,
            "abstain_flag": abstain_flag,
            "naive_additive_flag": naive_additive_flag,
        }
