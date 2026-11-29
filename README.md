# CropGuard-X: Physics-Guided Reaction-Diffusion, Thermodynamic Abstention, and Cost-Sensitive Diagnostic Inquiry for Field Tomato Pathology

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX INT8](https://img.shields.io/badge/ONNX_INT8-3.09_MB-005CED?logo=onnx&logoColor=white)](cropguard_x_int8.onnx)
[![Edge Latency](https://img.shields.io/badge/Cortex--A715_Latency-33.19_ms-brightgreen)](#audited-experimental-benchmarks)
[![Active Params](https://img.shields.io/badge/Trainable_Params-2.43_M-blueviolet)](#audited-experimental-benchmarks)
[![Elsevier ESWA](https://img.shields.io/badge/Manuscript-Elsevier_ESWA-FF6C37)](CropGuard_X_ESWA_Manuscript.pdf)
[![IEEE Format](https://img.shields.io/badge/Manuscript-IEEE_Format-00629B?logo=ieee&logoColor=white)](CropGuard_X_IEEE_Manuscript.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Official Research Codebase, Trained Weights, ONNX Binaries, Split Manifests, and Deterministic Audit Suite for CropGuard-X & CropGuard v12.**  
> **Authors:** Harshal Nandeshwar, Trupti Mohota, Sakharam Kolpe, Ganraj Longadge, Deepa Yadav  
> *Department of Artificial Intelligence, G. H. Raisoni College of Engineering and Management, Pune, Maharashtra, India.*

---

## 📄 Manuscripts & Reproducibility Packages

| Artifact | Description | File |
| :--- | :--- | :--- |
| **Elsevier ESWA Manuscript** | Complete `elsarticle` manuscript (methodology, ablations, statistics, CRediT & declarations) | [`CropGuard_X_ESWA_Manuscript.pdf`](CropGuard_X_ESWA_Manuscript.pdf) / [`.tex`](CropGuard_X_ESWA_Manuscript.tex) |
| **Elsevier Overleaf Package** | Clean Overleaf-ready source archive (`.tex`, `.bib`, `.cls`, figures) | [`CropGuard_X_ESWA_Overleaf.zip`](packages/CropGuard_X_ESWA_Overleaf.zip) |
| **IEEE Transactions Manuscript** | Two-column `IEEEtran` version + Overleaf archive | [`CropGuard_X_IEEE_Manuscript.pdf`](CropGuard_X_IEEE_Manuscript.pdf) / [`CropGuard_X_IEEE_Overleaf.zip`](packages/CropGuard_X_IEEE_Overleaf.zip) |
| **Full Research Bundle** | Combined manuscripts, code, figures, and edge artifacts | [`CropGuard_X_Complete_Research_Paper_Package.zip`](packages/CropGuard_X_Complete_Research_Paper_Package.zip) |

---

## 🗂️ Repository Structure

```
CropGuard-X/
├── cropguard_x_eswa/                  # CropGuard-X architecture, training, VOI & checkpoints
│   ├── cropguard-x-eswa-full-60-epoch-multi-seed-training.py
│   └── output/
│       ├── config.py                  # Hyperparameters, 10x10 agronomic loss matrix, VOI CPTs
│       ├── models/                    # FasterNet-T0, VascuDiff PDE neck, heads, CropGuardX
│       ├── losses/                    # Multi-task PDE + segmentation + classification losses
│       ├── uncertainty/               # ThermoPDEAbstainGate (entropy + Helmholtz PDE residual)
│       ├── voi/                       # Cost-sensitive two-stage Bayesian VOI engine
│       ├── data/                      # Dataset builders
│       └── artifacts/
│           ├── cropguard_x_seed42_best.pt
│           ├── cropguard_x_seed1337_best.pt
│           ├── cropguard_x_seed2026_best.pt
│           └── cropguard_x_fp32.onnx  # 9.82 MB FP32 ONNX export
├── cropguard_v12/                     # CropGuard v12 baseline (ImageNet-norm control)
│   ├── cropguard-v12-code/            # v12 backbone, BiFPN-Lite neck, data pipeline, trainer
│   ├── cropguard-v12-control-raw01.py # Control training script
│   └── output/
│       ├── cropguard-v12-control-raw01.log
│       ├── control_all_seeds.json
│       └── control/seed_1337/best_v12_raw.pt
├── ablations/                         # Category 1–4 peer baselines, evolutionary ablations & tables
│   ├── category1_sota_backbones.py    # ResNet-50, MobileNetV3-Large, ConvNeXt-Femto
│   ├── category2_edge_segmenters.py   # DeepLabV3+-MBV3, YOLOv8n-seg, SegFormer-B0
│   ├── category3_selective_and_voi.py # SelectiveNet, Deep Gamblers, MRC-Net, EDDI, DIME
│   ├── category4_evolutionary_ablations.py
│   ├── evaluate_saved_checkpoints.py  # Multi-seed checkpoint + VOI evaluation suite
│   ├── run_all_4tier_baselines.py     # Generates Table 1/2/4/5 LaTeX & CSV summaries
│   └── exported_tables/
├── manifests/                         # Dataset split manifests (CropGuard-X, v8-v12, v1-v7)
├── vascudiff_pipeline/                # VascuDiff-Net neck ablation & training notebook/scripts
├── figures/                           # Publication figures (.pdf and .png)
├── sample_images/                     # Sample leaf images for standalone figure generation
├── cropguard_x_int8.onnx              # 3.09 MB static INT8 ONNX deployment binary
├── infer.py                           # Single-image inference + biophysical & VOI report
├── export_onnx.py                     # FP32 export & INT8 ONNX quantization script
├── scripts/                           # Audit & publication figure generation scripts
│   ├── deterministic_audit_step1.py   # Forensic deterministic audit (params, FLOPs, regret, OOD)
│   ├── generate_ieee_figures.py       # Reproduces inference ladder, CM & ablation figures
│   └── generate_figures.py            # Reproduces supplementary analytical plots
├── packages/                          # Overleaf source & full research zip packages
└── docs/                              # Detailed section drafts & specification documentation
```

> **Earlier v7–v12 Development History:** The full upstream CropGuard v7–v12 codebase, data-repair pipeline, serving stack, and training run logs are archived in [`Harshu114/CropGuard-v12`](https://github.com/Harshu114/CropGuard-v12).

---

## 🌿 Key Innovations

CropGuard-X (`2,427,462` trainable parameters / `2,438,827` total elements with BN buffers; `3.09 MB` static INT8 ONNX) is engineered for field tomato diagnosis under severe domain shift:

1. **Nyquist-Preserving PConv Backbone:** FasterNet-T0 preserves high-resolution $C_2$ ($80\times 80$, stride 4) features to resolve fine secondary leaf veins ($1.5\text{--}2.5\text{ px}$).
2. **VascuDiff Reaction-Diffusion PDE Neck:** Executes a 4-step explicit anisotropic Fisher-KPP reaction-diffusion solver ($\Delta t = 0.15$) steered by Scharr vascular tensors ($\mathcal{T} = \nabla I \nabla I^T$).
3. **12-D Orthogonal Biophysical Concept Bottleneck:** Separates localized necrotic features ($\mathbf{B}_{\text{nec}} \in \mathbb{R}^6$) from whole-leaf systemic chlorosis descriptors ($\mathbf{B}_{\text{sys}} \in \mathbb{R}^6$), preventing $0/\epsilon$ feature vanishing on non-necrotic viral infections.
4. **Thermodynamic Selective Abstention (`ThermoPDEAbstainGate`):** Couples normalized Shannon entropy $\mathcal{H}_{\text{norm}}$ with PDE Helmholtz energy $E_{\text{PDE}}$ in $0.42\text{ ms}$ to reject out-of-distribution solar glare and ambiguous samples.
5. **Cost-Sensitive Bayesian VOI Engine:** Queries targeted non-visual clinical symptoms grounded in a $10\times 10$ empirical agronomic loss matrix (`$/ha`).

---

## 📊 Audited Experimental Benchmarks

All metrics below match the ESWA manuscript and can be verified directly using [`deterministic_audit_step1.py`](scripts/deterministic_audit_step1.py):

| Metric | CropGuard v12 (Baseline) | CropGuard-X (Ours) |
| :--- | :---: | :---: |
| **Trainable Parameters** | `2.53 M` | **`2,427,462` (`2.43 M`)** |
| **Clean Test Macro-F1** | `0.9780` (clean acc) | **`0.9835 ± 0.0028`** (`0.9854` Seed 42) |
| **Lesion Segmentation mIoU ($N=500$)** | `0.4248` | **`0.5081 ± 0.0041`** (`0.5110` peak) |
| **Continuous Severity MAE** | `9.85%` | **`4.70 ± 0.11%`** (`4.62%` Seed 42) |
| **Field Holdout Acc ($N=1{,}874$, 100% Cov.)** | `52.77%` | **`64.57%`** (`0.6280` Macro-F1) |
| **Accepted Field Acc (68.20% Coverage)** | `68.40%` (entropy gate) | **`78.48%`** (`0.7852` selective Macro-F1) |
| **Post-VOI Simulated Net Accuracy** | — | **`75.29%`** |
| **Agronomic Regret (Deferred Subset)** | `$17.45 / ha` (unassisted) | **`$6.96 / ha`** (`-60.1%`) |
| **Agronomic Regret (Full Cohort)** | `$11.84 / ha` (pre-VOI) | **`$8.50 / ha`** (`-28.2%`) |
| **ONNX Footprint (FP32 → INT8 Static)** | `10.12 MB` → `2.62 MB` | **`9.82 MB` → `3.09 MB`** (`3,093,783 B`) |
| **Arm Cortex-A715 Inference Latency** | `24.30 ms` (INT8) | **`33.19 ms` (`30.1 FPS`)** |

---

## 🚀 Quick Start & Reproducibility

### 1. Installation
```bash
git clone https://github.com/Harshu114/CropGuard-X.git
cd CropGuard-X
pip install -r requirements.txt
```

### 2. Run Single-Image Diagnostic Inference
```bash
python infer.py --image sample_leaf.jpg --save_masks
```

You can also verify the `3.09 MB` INT8 ONNX binary directly:
```bash
python -c "
import numpy as np, onnxruntime as ort
sess = ort.InferenceSession('cropguard_x_int8.onnx', providers=['CPUExecutionProvider'])
inp = sess.get_inputs()[0]
out = sess.run(None, {inp.name: np.zeros((1, 3, 320, 320), dtype=np.float32)})
print('ONNX INT8 outputs:', [o.shape for o in out])
"
```

### 3. Run the Deterministic Forensic Audit
Verifies parameter counts, FLOPs/MACs at `1x3x320x320`, checkpoint loading (`seed42`, `seed1337`, `seed2026`), ONNX byte sizes, Bayes-optimal regret reconciliation, matched-coverage baselines, glare OOD metrics, and CropGuard v12 vs CropGuard-X gradient norms:
```bash
python scripts/deterministic_audit_step1.py
```

### 4. Run 4-Tier Baselines & Checkpoint Evaluation
```bash
python ablations/evaluate_saved_checkpoints.py
python ablations/run_all_4tier_baselines.py
```

### 5. Export ONNX & Regenerate Paper Figures
```bash
python export_onnx.py
python generate_ieee_figures.py
python scripts/generate_figures.py
```

---

## 📚 Citation

If you use CropGuard-X or CropGuard v12 in your research, please cite:

```bibtex
@misc{nandeshwar2026cropguardx,
  title={CropGuard-X: A Biologically Guided Multi-Task Learning Framework for Joint Tomato Disease Recognition, Severity Estimation, and Treatment Decision Support on Edge Devices},
  author={Nandeshwar, Harshal and Mohota, Trupti and Kolpe, Sakharam and Longadge, Ganraj and Yadav, Deepa},
  year={2026},
  howpublished={GitHub repository},
  url={https://github.com/Harshu114/CropGuard-X}
}
```

---

## ⚖️ License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
