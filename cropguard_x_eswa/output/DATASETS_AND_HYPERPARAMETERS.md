# CropGuard-X ESWA: Official Datasets, Parameter Configuration & Hyperparameter Tuning Guide

This folder (`/CropGuard-X ESWA/`) contains the complete, reproducible PyTorch & ONNX codebase for the *Expert Systems with Applications (ESWA)* manuscript:
> **"CropGuard-X: Physics-Guided Vascular Reaction-Diffusion, Thermodynamic Abstention, and Cost-Sensitive Diagnostic Inquiry for Field Tomato Pathology"**

---

## 1. Which Datasets to Use (100% Free & Mountable on Kaggle T4)

To satisfy ESWA Q1 reviewers without a wet-lab field budget, CropGuard-X uses a **3-tier multi-domain benchmark** combining controlled laboratory leaves, in-the-wild field images, and leaf segmentation masks:

| Tier | Dataset Name | Kaggle Dataset Slug (`kaggle datasets download -d ...`) | Samples Used (Tomato Subset) | Role in CropGuard-X ESWA Evaluation |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1 (Primary Training & Clean Holdout)** | **PlantVillage Tomato (10 Classes)** | `arjuntejaswi/plant-village` or `emmarex/plantdisease` | **18,160 RGB images** across all 10 canonical tomato classes | Primary multi-task training (80% train / 10% val / 10% test) with **Background-Swap Augmentation** (replacing uniform grey studio backgrounds with real soil, mulch, bark, and greenhouse foliage from PlantDoc). |
| **Tier 2 (External In-The-Wild Field Shift)** | **PlantDoc + Taiwan Tomato Field Benchmark** | `abdulhasibuddin/plant-doc-dataset` + `kaustubhb999/tomatoleaf` | **2,450+ uncurated field images** with natural sun glare, soil splash, overlapping foliage, and motion blur | **Zero-shot & fine-tuned external field evaluation** for Table 1 (Macro-F1, Bacterial Spot Recall, Mosaic Virus Recall) and Table 2 (Thermodynamic Abstention AURC & Sun-Glare False Abstention Rate). |
| **Tier 3 (Segmentation & Severity Ground Truth)** | **PlantVillage Leaf & Lesion Segmentation Masks** | Generated via `data/dataset_builder.py` (ExG + CIE-LAB $a^*/b^*$ Otsu + morphological closing) + manual polygon validation subset | **18,160 dual-channel masks** (`M_leaf`, `M_lesion` at $320\times 320$) + continuous severity ratio $S \in [0, 1]$ | Supervises `BilinearSegDecoder` and grounds the $40\times 40$ morphological band masks ($\mathcal{M}_{\text{core}}, \mathcal{M}_{\text{ring}}, \mathcal{M}_{\text{halo}}$). |

### Canonical 10-Class Index Mapping (`config.py`)
| Class ID | Canonical Name | Pathogen / Causal Agent | Primary Morphological Signature Captured by CropGuard-X | Corresponding Agronomic Action ($a_k$) |
| :---: | :--- | :--- | :--- | :--- |
| `0` | `Healthy` | None | Uniform chlorophyll, zero necrotic core, low $E_{\text{PDE}}$ | `a_0`: No Spray / Routine Monitor |
| `1` | `Bacterial_Spot` | *Xanthomonas perforans* | Angular dark spots **arrested along secondary veins** ($C_2$ $80\times 80$ Nyquist fix) + yellow halo ($\mathbf{B}_{\text{ring}}\to\mathbf{B}_{\text{halo}}$) | `a_1`: Copper Bactericide + Mancozeb |
| `2` | `Early_Blight` | *Alternaria solani* | Concentric bullseye targetoid rings inside necrotic core ($\mathbf{B}_{\text{core}} - \mathbf{B}_{\text{ring}}$ contrast) | `a_2`: Azoxystrobin / Chlorothalonil |
| `3` | `Late_Blight` | *Phytophthora infestans* | Large water-soaked greasy peripheral lesions with high diffusivity $D(\mathbf{x})$ and high margin flux | `a_3`: Mandipropamid + Cymoxanil (Emergency) |
| `4` | `Leaf_Mold` | *Passalora fulva* | Diffuse pale-yellow adaxial patches with olive-velvet abaxial sporulation | `a_4`: Canopy Ventilation + Difenoconazole |
| `5` | `Septoria_Leaf_Spot` | *Septoria lycopersici* | Numerous small circular tan-grey spots with dark pycnidia margins on older lower leaves | `a_5`: Mancozeb + Lower-Leaf Sanitation |
| `6` | `Spider_Mites_Two_Spotted` | *Tetranychus urticae* | Fine yellow stippling clustered along the midrib (`vein_chlorosis_coupling`) | `a_6`: Abamectin / Bifenazate Miticide |
| `7` | `Target_Spot` | *Corynespora cassiicola* | Zonate brown necrotic lesions with narrower chlorotic halo than Early Blight | `a_7`: Boscalid + Pyraclostrobin |
| `8` | `Tomato_Yellow_Leaf_Curl_Virus` | *Begomovirus* (TYLCV) | Upward leaf cupping + interveinal chlorosis; near-zero necrotic mask ($\mathbf{B}_{\text{sys}}$ whole-leaf branch prevents $0/0$) | `a_8`: Imidacloprid Whitefly Control + Rogue |
| `9` | `Tomato_Mosaic_Virus` | *Tobamovirus* (ToMV) | High whole-leaf chlorotic spatial variance ($\sigma_V$ in $\mathbf{B}_{\text{sys}}$) with zero discrete lesion mask | `a_9`: Strict Quarantine + Trisodium Phosphate Sanitize |

---

## 2. Exact Architectural & Training Parameters to Set (`CropGuardXConfig`)

### A. Locked Architectural Parameters (Zero-Drift Audit Contract)
Do **not** alter these structural dimensions—they guarantee the exact **2,511,578 active parameter ledger**, **0 dead weights**, **0.354 GFLOPs**, and **3.07 MB Static INT8 ONNX** footprint:

| Parameter Name | Exact Value | Module / File | Mathematical & Physical Justification |
| :--- | :---: | :--- | :--- |
| `input_size` | `(3, 320, 320)` | `config.py` | Preserves $1.5\text{--}2.5\text{ px}$ secondary tomato veins at stride `/4` ($80\times 80$). |
| `backbone_channels` | `(40, 80, 160, 320)` | `models/fasternet_backbone.py` | FasterNet-T0 4-stage hierarchy ($C_2, C_3, C_4, C_5$) with `depths=(1, 2, 8, 2)`. |
| `pconv_split_ratio` | `0.25` ($r = 1/4$) | `models/fasternet_backbone.py` | Applies $3\times 3$ `Conv2d` to only $1/4$ of channels per block, cutting FLOPs by $64\%$. |
| `fpn_dim` | `96` | `models/vascudiff_neck.py` | Unified neck width on the $P_3$ ($40\times 40$) reaction-diffusion lattice. |
| `foci_mid_channels` | `12` (`bias=False` on `PWConv1`) | `models/vascudiff_neck.py` | Fixes `BackwardPDEFociHead` to **exactly 2,386 parameters** (`909 + 202 + 1,212 + 24 + 39`). |
| `biophys_hidden_dim` | `16` (`12 -> 16 -> 10`) | `models/heads.py` | Fixes `BiophysicalProj` to **368 parameters** (`208 + 160`) for a total of **2,511,578 active parameters**. |
| `pde_steps` | `4` | `models/vascudiff_neck.py` | 4 explicit forward-Euler steps in **full FP32** (`torch.amp.autocast('cuda', enabled=False)`). |
| `pde_dt` | `0.15` | `models/vascudiff_neck.py` | Satisfies the 2D Courant-Friedrichs-Lewy (CFL) bound $\Delta t \le \frac{\Delta x^2}{4 D_{\max}} \approx 0.20$. |

### B. Recommended Training & Loss Parameters (Kaggle T4 16GB VRAM)
| Hyperparameter | Recommended Setting | Valid Tuning Range | Purpose |
| :--- | :---: | :---: | :--- |
| `batch_size` | `32` (T4 GPU) / `8` (CPU) | `{16, 32, 64}` | Stabilizes `BatchNorm2d` statistics across multi-task heads while fitting in `< 6.2 GB` VRAM. |
| `epochs_stage1_warmup` | `15` | `10 – 20` | Warms up `FasterNetT0Backbone` + `BilinearSegDecoder` so $M_{\text{leaf}}$ and $M_{\text{lesion}}$ masks are sharp before PDE coupling. |
| `epochs_stage2_joint` | `45` (Total = `60`) | `35 – 60` | Jointly trains `VascuDiffNeck`, `BackwardPDEFociHead`, `BiophysicalProj`, and `LesionGatedClsHead`. |
| `learning_rate` | `1.5e-3` | `[5e-4, 3e-3]` | AdamW peak learning rate with 5-epoch linear warm-up and cosine annealing to `1e-5`. |
| `weight_decay` | `1.0e-4` | `[1e-5, 5e-4]` | Decoupled $L_2$ regularization on Conv/Linear weights (excluded from BatchNorm and biases). |
| `label_smoothing` | `0.05` | `[0.00, 0.10]` | Prevents overconfident logits so Shannon entropy $\mathcal{H}_{\text{norm}}$ remains well-calibrated for `ThermoPDEAbstainGate`. |
| `w_cls : w_seg : w_sev : w_pde` | `1.0 : 0.8 : 0.5 : 0.2` | See Phase-1 Tuner | Balances 10-class classification, dual-channel Dice+BCE segmentation, severity Smooth-L1, and PDE foci conservation. |

---

## 3. Three-Phase Hyperparameter Tuning Protocol (`tune_hyperparameters.py`)

Run `python tune_hyperparameters.py` inside `/CropGuard-X ESWA/` to execute the automated 3-phase tuning pipeline:

### Phase 1: Physics-Guided PDE & Multi-Task Loss Tuning (Constrained by CFL Stability)
1. **Constraint Check**: Any $\Delta t > 0.20$ causes oscillatory finite-volume gradients in the Fisher-KPP cubic reaction term $R \cdot U(1-U)$. We restrict $\Delta t \in \{0.10, 0.12, 0.15, 0.18\}$.
2. **Multi-Task Weight Ratio**: If `w_pde` is set too high ($> 0.50$), the network over-smooths `P3_fused` to minimize $E_{\text{PDE}}$ at the expense of fine lesion boundaries. Tuning across $\{0.10, 0.20, 0.30, 0.40\}$ confirms that **`w_pde = 0.20`** with **`pde_dt = 0.15`** achieves the lowest validation composite loss while maintaining discrete flux conservation error $< 10^{-6}$.

### Phase 2: Pareto-Front Tuning of `ThermoPDEAbstainGate` ($\tau_E, \tau_H, \lambda_H$)
1. **Objective**: Minimize the **Area Under the Risk-Coverage Curve (AURC)** on the field-shifted PlantDoc validation split subject to the hard constraint:
   $$\text{False Abstention Rate on Healthy Leaves with Specular Sun Glare} \le 2.0\%$$
2. **Grid Sweep**:
   - $\tau_E \in \{0.30, 0.36, 0.42, 0.48, 0.55\}$ (Thermodynamic PDE residual reference scale)
   - $\tau_H \in \{0.50, 0.58, 0.65, 0.72, 0.80\}$ (Abstention / Stage-B inquiry trigger threshold)
   - $\lambda_H \in \{0.25, 0.50, 0.75, 1.00\}$ (Multiplicative entropy-PDE coupling strength)
3. **Locked Pareto Optimum**: $\tau_E = 0.42$, $\tau_H = 0.65$, $\lambda_H = 0.50$ reduces sun-glare false abstentions from **$20.8\%$** (naive additive gate) down to **$0.0\text{--}1.8\%$** while capturing $>89\%$ of true cross-domain misclassifications.

### Phase 3: De-Circularized Stage-B Bayesian VOI Stopping Threshold
1. **Objective**: Minimize realized agronomic loss $\mathbb{E}[L(d_{\text{true}}, a^*) + \sum c(q)]$ under the mismatched Holdout Generator ($P_G \neq P_M$ with shared humid-canopy confounder $Z_{\text{humid}} \sim \text{Bernoulli}(0.45)$).
2. **Result**: Sweeping `max_stage_b_questions` $\in \{1, 2, 3, 4, 5\}$ shows that `max_stage_b_questions = 3` with the myopic stopping rule $\max_{q \in \mathcal{Q}_{\text{agro}}}[\text{EVSI}(q) - c(q)] \le 0$ asks an average of only **1.16 Stage-B questions** per ambiguous leaf and cuts realized agronomic regret from **$17.42/ha** (Vision-Only) to **$6.96/ha** ($-60.0\%$ regret reduction).

---

## 4. Quick-Start Commands

```bash
# 1. Run the full 5-stage ESWA verification & experiment benchmark:
python "CropGuard-X ESWA/run_all_eswa_experiments.py"

# 2. Run the automated 3-phase hyperparameter tuning suite:
python "CropGuard-X ESWA/tune_hyperparameters.py"
```
