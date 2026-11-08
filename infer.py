#!/usr/bin/env python3
"""
CropGuard-X: Standalone Single-Image Inference & Diagnostic Tool
Usage:
    python infer.py --image path/to/leaf.jpg [--weights path/to/checkpoint.pt] [--save_masks]
"""

import os
import sys
import argparse
from typing import Dict, Any
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# Add cropguard_x modules to path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ESWA_DIR = os.path.join(BASE_DIR, "cropguard_x_eswa", "output")
if ESWA_DIR not in sys.path:
    sys.path.insert(0, ESWA_DIR)

from config import (
    CropGuardXConfig,
    DISEASE_CLASSES,
    AGRONOMIC_ACTIONS,
    DIAGNOSTIC_QUESTIONS,
    AGRONOMIC_LOSS_MATRIX,
)
from models.cropguard_x import CropGuardX
from voi.bayesian_voi_engine import CostSensitiveBayesianVOIEngine


def load_model(weights_path: str, device: torch.device) -> CropGuardX:
    cfg = CropGuardXConfig()
    model = CropGuardX(
        num_classes=cfg.num_classes,
        fpn_dim=cfg.fpn_dim,
        biophys_hidden=cfg.biophys_hidden_dim,
        pde_steps=cfg.pde_steps,
        pde_dt=cfg.pde_dt,
        tau_energy=cfg.thermo_tau_energy,
        tau_entropy=cfg.thermo_tau_entropy,
        lambda_h=cfg.thermo_lambda_h,
    )
    if os.path.exists(weights_path):
        ckpt = torch.load(weights_path, map_location=device, weights_only=False)
        state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict, strict=False)
        print(f"[Loaded] Weights successfully from: {weights_path}")
    else:
        print(f"[Warning] Weights file not found at '{weights_path}'. Running with initialized weights.")

    model.to(device)
    model.eval()
    return model


def preprocess_image(img_path: str, size: int = 320) -> torch.Tensor:
    with Image.open(img_path) as img:
        img_rgb = img.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    img_np = np.array(img_rgb).transpose(2, 0, 1).astype(np.float32) / 255.0
    return torch.from_numpy(img_np).unsqueeze(0)


def run_inference(image_path: str, weights_path: str, save_masks: bool = False) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(weights_path, device)
    x = preprocess_image(image_path).to(device)

    with torch.no_grad():
        out = model(x)

    probs = out["probs"][0].cpu().numpy()
    pred_class_idx = int(np.argmax(probs))
    pred_class_name = DISEASE_CLASSES[pred_class_idx]
    confidence = float(probs[pred_class_idx])

    # Thermodynamic Gate
    e_pde = float(out["E_PDE"][0].item()) if "E_PDE" in out else 0.0
    h_norm = float(out["H_norm"][0].item()) if "H_norm" in out else 0.0
    s_thermo = float(out["S_thermo"][0].item()) if "S_thermo" in out else 0.0
    abstained = bool(out["abstain_flag"][0].item() > 0.5) if "abstain_flag" in out else False

    # Severity
    severity = float(out["severity"][0].item())

    # 12-D Biophysical Concept Breakdown
    b_total = out["B_total"][0].cpu().numpy()
    bio_breakdown = {
        "targetoid_contrast (B_nec_0)": round(float(b_total[0]), 4),
        "halo_shift (B_nec_1)": round(float(b_total[1]), 4),
        "vein_arrest (B_nec_2)": round(float(b_total[2]), 4),
        "margin_flux (B_nec_3)": round(float(b_total[3]), 4),
        "foci_peak (B_nec_4)": round(float(b_total[4]), 4),
        "area_ratio (B_nec_5)": round(float(b_total[5]), 4),
        "mean_pathogen (B_sys_0)": round(float(b_total[6]), 4),
        "mean_chlorosis (B_sys_1)": round(float(b_total[7]), 4),
        "spatial_variance_sigma_V (B_sys_2)": round(float(b_total[8]), 4),
        "vein_chlorosis_coupling (B_sys_5)": round(float(b_total[11]), 4),
    }

    # Agronomic Action
    recommended_action = AGRONOMIC_ACTIONS[pred_class_idx]

    # Active VOI Inquiry if Abstained
    voi_info = None
    if abstained:
        voi_engine = CostSensitiveBayesianVOIEngine()
        # Find best Stage-B question
        best_q_idx = None
        best_net_voi = -1.0
        for q_idx in voi_engine.agro_q_indices:
            evsi = voi_engine.compute_evsi(probs, q_idx)
            net_voi = evsi - voi_engine.q_costs[q_idx]
            if net_voi > best_net_voi:
                best_net_voi = net_voi
                best_q_idx = q_idx

        if best_q_idx is not None:
            q_meta = DIAGNOSTIC_QUESTIONS[best_q_idx]
            voi_info = {
                "question_id": q_meta["id"],
                "question_text": q_meta["text"],
                "cost_usd": q_meta["cost_usd"],
                "expected_voi_benefit_usd": round(best_net_voi, 2),
            }

    # Optional Mask Saving
    if save_masks:
        m_leaf = (out["M_leaf"][0, 0].cpu().numpy() * 255).astype(np.uint8)
        m_lesion = (out["M_lesion"][0, 0].cpu().numpy() * 255).astype(np.uint8)
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        out_leaf_path = f"{base_name}_mask_leaf.png"
        out_lesion_path = f"{base_name}_mask_lesion.png"
        Image.fromarray(m_leaf).save(out_leaf_path)
        Image.fromarray(m_lesion).save(out_lesion_path)
        print(f"[Saved] Segmentation masks to: {out_leaf_path}, {out_lesion_path}")

    # Display Report
    print("\n" + "=" * 65)
    print("             CROPGUARD-X DIAGNOSTIC REPORT")
    print("=" * 65)
    print(f"Target Image:           {image_path}")
    print(f"Predicted Diagnosis:    {pred_class_name} (Class {pred_class_idx})")
    print(f"Prediction Confidence:  {confidence * 100.0:.2f}%")
    print(f"Foliar Severity Ratio:  {severity * 100.0:.2f}%")
    print("-" * 65)
    print("THERMODYNAMIC REJECTION GATE STATUS:")
    print(f"  Normalized Shannon Entropy (H_norm):  {h_norm:.4f}")
    print(f"  PDE Helmholtz Energy (E_PDE):         {e_pde:.4f}")
    print(f"  Coupled Score (S_thermo):             {s_thermo:.4f}  (Threshold: 0.65)")
    if abstained:
        print("  Status:                              [ABSTAINED - AMBIGUOUS / GLARE]")
        print("  Action:                              Trigger Stage-B Field Inquiry")
    else:
        print("  Status:                              [ACCEPTED - HIGH CONFIDENCE]")
        print(f"  Agronomic Spray Action:              {recommended_action}")
    print("-" * 65)
    print("12-D BIOPHYSICAL BIOMARKER EXTRACTS:")
    for k, v in bio_breakdown.items():
        print(f"  - {k:<36}: {v}")
    if voi_info:
        print("-" * 65)
        print("STAGE-B BAYESIAN VALUE-OF-INFORMATION INQUIRY:")
        print(f"  Suggested Question:  {voi_info['question_text']}")
        print(f"  Question Cost:       ${voi_info['cost_usd']:.2f}")
        print(f"  Net Regret Savings:  +${voi_info['expected_voi_benefit_usd']:.2f} / ha")
    print("=" * 65 + "\n")

    return {
        "predicted_class": pred_class_name,
        "confidence": confidence,
        "severity": severity,
        "abstained": abstained,
        "action": recommended_action,
        "biophysical_concepts": bio_breakdown,
        "voi_inquiry": voi_info,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CropGuard-X Single-Image Inference")
    parser.add_argument("--image", type=str, required=True, help="Path to input leaf image")
    parser.add_argument(
        "--weights",
        type=str,
        default=os.path.join(ESWA_DIR, "artifacts", "cropguard_x_seed1337_best.pt"),
        help="Path to PyTorch checkpoint (.pt)",
    )
    parser.add_argument("--save_masks", action="store_true", help="Save predicted leaf and lesion PNG masks")
    args = parser.parse_args()

    run_inference(args.image, args.weights, args.save_masks)
