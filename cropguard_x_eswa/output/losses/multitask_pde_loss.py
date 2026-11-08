"""
File 9: losses/multitask_pde_loss.py
Implements the Multi-Task Physics-Guided Training Objective:
  1. Label-Smoothed Cross-Entropy Loss for 10-class tomato disease classification
  2. Dual-Channel BCE + Soft-Dice Loss for 320x320 leaf and lesion masks
  3. Smooth-L1 Loss for continuous severity estimation
  4. Physics-Guided PDE Conservation & Thermodynamic Consistency Regularizer
"""

from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiTaskPDELoss(nn.Module):
    """
    Composite loss function for CropGuard-X training.
    """
    def __init__(
        self,
        w_cls: float = 1.0,
        w_seg: float = 0.8,
        w_sev: float = 0.5,
        w_pde: float = 0.2,
        label_smoothing: float = 0.05,
    ) -> None:
        super().__init__()
        self.w_cls = w_cls
        self.w_seg = w_seg
        self.w_sev = w_sev
        self.w_pde = w_pde
        self.ce_loss = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    @staticmethod
    def _soft_dice_loss(probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        eps = 1e-5
        inter = (probs * targets).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
        dice = (2.0 * inter + eps) / (union + eps)
        return 1.0 - dice.mean()

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        logits = outputs["logits"]
        seg_logits = outputs["seg_logits"]
        pred_sev = outputs["severity"]

        target_labels = batch["label"]
        target_masks = batch["masks"]
        target_sev = batch["severity"]

        loss_cls = self.ce_loss(logits, target_labels)

        loss_bce = F.binary_cross_entropy_with_logits(seg_logits, target_masks)
        seg_probs = torch.sigmoid(seg_logits)
        loss_dice = self._soft_dice_loss(seg_probs, target_masks)
        loss_seg = 0.5 * loss_bce + 0.5 * loss_dice

        loss_sev = F.smooth_l1_loss(pred_sev, target_sev)

        target_lesion_40 = F.avg_pool2d(target_masks[:, 1:2], kernel_size=8, stride=8)
        loss_foci = F.mse_loss(outputs["T_0"], target_lesion_40)
        loss_pde = loss_foci + 0.1 * outputs["E_PDE"].mean() + outputs["flux_conservation_err"]

        total_loss = (
            self.w_cls * loss_cls
            + self.w_seg * loss_seg
            + self.w_sev * loss_sev
            + self.w_pde * loss_pde
        )

        return {
            "loss_total": total_loss,
            "loss_cls": loss_cls.detach(),
            "loss_seg": loss_seg.detach(),
            "loss_sev": loss_sev.detach(),
            "loss_pde": loss_pde.detach(),
        }
