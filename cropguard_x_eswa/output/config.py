"""
File 1: config.py
Global hyperparameters, 10 tomato disease classes, 12 canonical diagnostic questions
(6 Stage-A visual questions pruned at $0 cost + 6 Stage-B non-visual agronomic questions),
the 10x10 USDA/ICAR asymmetric agronomic loss matrix L[d, a], and two distinct symptom
conditional probability tables (P_G != P_M) with a shared latent confounder Z_humid
to eliminate circular Monte Carlo self-confirmation (AUDIT-01 & FINAL-01).
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

# 10 Canonical Tomato Leaf Classes (PlantVillage + PlantDoc + Taiwan Tomato Benchmark)
DISEASE_CLASSES: List[str] = [
    "Healthy",                        # 0
    "Bacterial_Spot",                 # 1 (Xanthomonas perforans)
    "Early_Blight",                   # 2 (Alternaria solani)
    "Late_Blight",                    # 3 (Phytophthora infestans)
    "Leaf_Mold",                      # 4 (Passalora fulva)
    "Septoria_Leaf_Spot",             # 5 (Septoria lycopersici)
    "Spider_Mites_Two_Spotted",       # 6 (Tetranychus urticae)
    "Target_Spot",                    # 7 (Corynespora cassiicola)
    "Tomato_Yellow_Leaf_Curl_Virus",  # 8 (TYLCV - Begomovirus)
    "Tomato_Mosaic_Virus",            # 9 (ToMV - Tobamovirus)
]

# Exact folder-name mappings across the 3 primary Kaggle datasets:
# 1. PlantVillage (emmarex/plantdisease or arjuntejaswi/plant-village)
# 2. PlantDoc In-The-Wild (abdulhasibuddin/plant-doc-dataset / nirmalsankalana/plantdoc-dataset)
# 3. Taiwan Tomato Leaf Disease (kaustubhb999/tomatoleaf / ashishmotwani/tomato)
DATASET_CLASS_ALIASES: Dict[str, int] = {
    "Tomato___healthy": 0,
    "Tomato_healthy": 0,
    "Tomato Healthy": 0,
    "healthy": 0,
    "Tomato___Bacterial_spot": 1,
    "Tomato_Bacterial_spot": 1,
    "Tomato leaf bacterial spot": 1,
    "Bacterial_spot": 1,
    "Tomato___Early_blight": 2,
    "Tomato_Early_blight": 2,
    "Tomato Early blight leaf": 2,
    "Early_blight": 2,
    "Tomato___Late_blight": 3,
    "Tomato_Late_blight": 3,
    "Tomato leaf late blight": 3,
    "Late_blight": 3,
    "Tomato___Leaf_Mold": 4,
    "Tomato_Leaf_Mold": 4,
    "Tomato mold leaf": 4,
    "Leaf_Mold": 4,
    "Tomato___Septoria_leaf_spot": 5,
    "Tomato_Septoria_leaf_spot": 5,
    "Tomato Septoria leaf spot": 5,
    "Septoria_leaf_spot": 5,
    "Tomato___Spider_mites Two-spotted_spider_mite": 6,
    "Tomato_Spider_mites_Two_spotted_spider_mite": 6,
    "Tomato two spotted spider mites leaf": 6,
    "Spider_mites": 6,
    "Tomato___Target_Spot": 7,
    "Tomato__Target_Spot": 7,
    "Target_Spot": 7,
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": 8,
    "Tomato__Tomato_YellowLeaf__Curl_Virus": 8,
    "Tomato leaf yellow virus": 8,
    "Yellow_Leaf_Curl_Virus": 8,
    "Tomato___Tomato_mosaic_virus": 9,
    "Tomato__Tomato_mosaic_virus": 9,
    "Tomato leaf mosaic virus": 9,
    "Tomato_mosaic_virus": 9,
}

# 10 Corresponding Agronomic Actions (a_0 ... a_9)
AGRONOMIC_ACTIONS: List[str] = [
    "No_Spray_Routine_Monitor",            # a_0 (for Healthy)
    "Copper_Bactericide_Plus_Mancozeb",    # a_1 (for Bacterial Spot)
    "Azoxystrobin_Chlorothalonil_Spray",   # a_2 (for Early Blight)
    "Mandipropamid_Cymoxanil_Emergency",   # a_3 (for Late Blight - high urgency)
    "Ventilation_Plus_Difenoconazole",     # a_4 (for Leaf Mold)
    "Mancozeb_Sanitation_Pruning",         # a_5 (for Septoria Leaf Spot)
    "Abamectin_Bifenazate_Miticide",       # a_6 (for Spider Mites)
    "Boscalid_Pyraclostrobin_Fungicide",   # a_7 (for Target Spot)
    "Imidacloprid_Whitefly_Vector_Rogue",  # a_8 (for TYLCV)
    "Strict_Quarantine_Sanitize_Rogue",    # a_9 (for Mosaic Virus)
]

# 12 Canonical Binary Diagnostic Questions Q = {q_1, ..., q_12}
# Q_vis (indices 0..5): Visual morphology questions ALREADY resolved by BiophysicalProj inside
# LesionGatedClsHead (FINAL-01: Pruned in Stage A with c(q)=0 and ZERO secondary likelihood
# multiplication to prevent double-counting B_core, B_ring, B_halo, and VascuDiff states).
# Q_agro (indices 6..11): Non-visual agronomic, microclimate, and history questions for Stage B.
DIAGNOSTIC_QUESTIONS: List[Dict[str, object]] = [
    # --- Stage A: Visual Morphology Questions (Q_vis, indices 0..5) ---
    {"id": "q_01", "stage": "A_VISUAL", "cost_usd": 0.0, "text": "Concentric dark targetoid rings visible inside necrotic core?"},
    {"id": "q_02", "stage": "A_VISUAL", "cost_usd": 0.0, "text": "Bright yellow chlorotic halo surrounding dark pinpoint spots?"},
    {"id": "q_03", "stage": "A_VISUAL", "cost_usd": 0.0, "text": "Water-soaked greasy dark-green expanding margin at leaf edge?"},
    {"id": "q_04", "stage": "A_VISUAL", "cost_usd": 0.0, "text": "Lesion boundary strictly arrested along secondary leaf veins?"},
    {"id": "q_05", "stage": "A_VISUAL", "cost_usd": 0.0, "text": "Diffuse green/yellow mosaic mottling without discrete necrotic core?"},
    {"id": "q_06", "stage": "A_VISUAL", "cost_usd": 0.0, "text": "Fine yellow stippling with abaxial webbing along midrib?"},
    # --- Stage B: Non-Visual Agronomic & Microclimate Questions (Q_agro, indices 6..11) ---
    {"id": "q_07", "stage": "B_AGRO",   "cost_usd": 1.25, "text": "Has canopy relative humidity exceeded 88% with cool night dew (<18C) for 48h?"},
    {"id": "q_08", "stage": "B_AGRO",   "cost_usd": 1.50, "text": "Were silverleaf whiteflies (Bemisia tabaci) observed shaking from upper shoots?"},
    {"id": "q_09", "stage": "B_AGRO",   "cost_usd": 1.25, "text": "Did symptoms initiate on oldest lower leaves first and progress upward?"},
    {"id": "q_10", "stage": "B_AGRO",   "cost_usd": 1.50, "text": "Were plants recently pruned/tied by workers handling uncertified seed or tobacco?"},
    {"id": "q_11", "stage": "B_AGRO",   "cost_usd": 1.25, "text": "Has weather been hot (>30C) and dry (<45% RH) with dusty field borders?"},
    {"id": "q_12", "stage": "B_AGRO",   "cost_usd": 1.40, "text": "Are dark sunken cankers or greasy lesions present on petioles and main stems?"},
]

# 10x10 Asymmetric Agronomic Loss Matrix L[true_disease d, chosen_action a] in USD / hectare-equivalent units
AGRONOMIC_LOSS_MATRIX: np.ndarray = np.array([
    # a0    a1    a2    a3    a4    a5    a6    a7    a8    a9
    [ 0.0, 14.0, 16.0, 22.0, 15.0, 14.0, 18.0, 17.0, 20.0, 35.0], # d0: Healthy
    [68.0,  0.0, 54.0, 52.0, 55.0, 42.0, 62.0, 56.0, 65.0, 48.0], # d1: Bacterial_Spot
    [58.0, 26.0,  0.0, 24.0, 28.0, 22.0, 55.0, 18.0, 60.0, 50.0], # d2: Early_Blight
    [95.0, 48.0, 42.0,  0.0, 46.0, 40.0, 88.0, 38.0, 90.0, 65.0], # d3: Late_Blight
    [48.0, 30.0, 22.0, 25.0,  0.0, 24.0, 50.0, 20.0, 54.0, 45.0], # d4: Leaf_Mold
    [52.0, 24.0, 20.0, 26.0, 24.0,  0.0, 54.0, 22.0, 58.0, 46.0], # d5: Septoria_Leaf_Spot
    [60.0, 58.0, 60.0, 62.0, 58.0, 58.0,  0.0, 60.0, 45.0, 52.0], # d6: Spider_Mites
    [56.0, 28.0, 16.0, 24.0, 22.0, 22.0, 56.0,  0.0, 58.0, 48.0], # d7: Target_Spot
    [82.0, 74.0, 76.0, 78.0, 75.0, 74.0, 64.0, 76.0,  0.0, 38.0], # d8: TYLCV
    [85.0, 78.0, 80.0, 82.0, 78.0, 76.0, 78.0, 80.0, 44.0,  0.0], # d9: Mosaic_Virus
], dtype=np.float64)

# Policy internal likelihood table P_M(q_j = 1 | d) used by the Bayesian VOI Engine
POLICY_CPT_PM: np.ndarray = np.array([
    # q01   q02   q03   q04   q05   q06  |  q07   q08   q09   q10   q11   q12
    [0.03, 0.04, 0.02, 0.03, 0.02, 0.03,   0.20, 0.08, 0.10, 0.10, 0.25, 0.02], # d0: Healthy
    [0.08, 0.84, 0.72, 0.88, 0.05, 0.04,   0.78, 0.10, 0.55, 0.30, 0.12, 0.68], # d1: Bacterial_Spot
    [0.88, 0.76, 0.12, 0.25, 0.04, 0.05,   0.62, 0.10, 0.86, 0.20, 0.22, 0.74], # d2: Early_Blight
    [0.14, 0.22, 0.92, 0.10, 0.04, 0.03,   0.92, 0.08, 0.45, 0.18, 0.05, 0.88], # d3: Late_Blight
    [0.10, 0.68, 0.18, 0.32, 0.12, 0.06,   0.88, 0.12, 0.72, 0.22, 0.08, 0.15], # d4: Leaf_Mold
    [0.22, 0.74, 0.15, 0.58, 0.05, 0.05,   0.76, 0.10, 0.84, 0.25, 0.14, 0.42], # d5: Septoria_Leaf_Spot
    [0.04, 0.18, 0.03, 0.08, 0.15, 0.90,   0.12, 0.22, 0.40, 0.15, 0.88, 0.04], # d6: Spider_Mites
    [0.82, 0.52, 0.20, 0.30, 0.05, 0.06,   0.74, 0.12, 0.64, 0.20, 0.18, 0.58], # d7: Target_Spot
    [0.03, 0.35, 0.02, 0.06, 0.78, 0.12,   0.25, 0.88, 0.15, 0.18, 0.68, 0.05], # d8: TYLCV
    [0.04, 0.28, 0.03, 0.08, 0.92, 0.08,   0.28, 0.18, 0.22, 0.86, 0.35, 0.08], # d9: Mosaic_Virus
], dtype=np.float64)

# De-Circularized Holdout Generator Table P_G(q_j = 1 | d, Z_humid=0) != P_M (AUDIT-01)
GENERATOR_BASE_CPT_PG: np.ndarray = np.array([
    # q01   q02   q03   q04   q05   q06  |  q07   q08   q09   q10   q11   q12
    [0.06, 0.08, 0.05, 0.07, 0.05, 0.06,   0.18, 0.12, 0.16, 0.14, 0.30, 0.05], # d0
    [0.15, 0.74, 0.63, 0.79, 0.09, 0.07,   0.66, 0.15, 0.48, 0.35, 0.18, 0.58], # d1
    [0.79, 0.68, 0.18, 0.31, 0.08, 0.09,   0.54, 0.14, 0.77, 0.25, 0.26, 0.65], # d2
    [0.20, 0.29, 0.83, 0.16, 0.08, 0.06,   0.81, 0.12, 0.42, 0.22, 0.10, 0.79], # d3
    [0.16, 0.60, 0.24, 0.38, 0.18, 0.10,   0.77, 0.16, 0.65, 0.26, 0.14, 0.22], # d4
    [0.29, 0.66, 0.21, 0.51, 0.09, 0.08,   0.65, 0.14, 0.75, 0.30, 0.19, 0.39], # d5
    [0.08, 0.24, 0.07, 0.13, 0.21, 0.81,   0.16, 0.28, 0.38, 0.20, 0.79, 0.08], # d6
    [0.73, 0.46, 0.26, 0.36, 0.09, 0.10,   0.63, 0.16, 0.57, 0.25, 0.22, 0.51], # d7
    [0.07, 0.39, 0.06, 0.11, 0.70, 0.18,   0.24, 0.79, 0.20, 0.24, 0.60, 0.09], # d8
    [0.08, 0.33, 0.07, 0.14, 0.83, 0.13,   0.26, 0.24, 0.26, 0.77, 0.38, 0.13], # d9
], dtype=np.float64)

# Shared Latent Environmental Confounder Z_humid ~ Bernoulli(0.45)
HUMID_CONFOUNDER_SHIFT: np.ndarray = np.array([
    0.02, 0.03, 0.14, 0.01, 0.00, -0.02,  0.22, -0.03, 0.12, 0.02, -0.15, 0.11
], dtype=np.float64)


@dataclass
class CropGuardXConfig:
    """Master configuration locked to the Round-1, Round-2, and Final Sign-Off Audit."""
    # Architectural Parameters (Locked by Audit)
    input_size: Tuple[int, int, int] = (3, 320, 320)
    num_classes: int = 10
    backbone_channels: Tuple[int, int, int, int] = (40, 80, 160, 320)
    pconv_split_ratio: float = 0.25
    fpn_dim: int = 96
    pde_steps: int = 4
    pde_dt: float = 0.15               # CFL stability requires dt <= 0.20 on 40x40 grid
    foci_mid_channels: int = 12        # Gives exactly 2,386 params in BackwardPDEFociHead
    biophys_hidden_dim: int = 16       # 12 -> 16 -> 10 gives 368 params (2,511,578 total)

    # Training & Optimization Hyperparameters (Tuned for Kaggle T4 16GB VRAM)
    batch_size: int = 32               # 32 on Kaggle T4 (16GB VRAM); 8 for CPU smoke tests
    epochs_stage1_warmup: int = 15     # Backbone + Seg + Cls warm-up
    epochs_stage2_joint: int = 45      # Full multi-task + FP32 VascuDiff PDE joint training
    learning_rate: float = 1.5e-3      # Peak AdamW learning rate with cosine annealing
    min_lr: float = 1.0e-5
    weight_decay: float = 1.0e-4
    label_smoothing: float = 0.05
    grad_clip_norm: float = 2.0

    # Multi-Task Loss Weights
    w_cls: float = 1.00                # 10-class label-smoothed cross-entropy
    w_seg: float = 0.80                # Dual-channel BCE + Soft-Dice (M_leaf, M_lesion)
    w_sev: float = 0.50                # Smooth-L1 soft-intersection severity loss
    w_pde: float = 0.20                # Inoculum foci alignment + thermodynamic regularity

    # Thermodynamic Abstention & Bayesian VOI Thresholds
    thermo_tau_energy: float = 0.42    # Threshold tau_E for normalized PDE residual
    thermo_tau_entropy: float = 0.65   # Threshold tau_H for entropy-coupled S_thermo
    thermo_lambda_h: float = 0.50      # Coupling coefficient lambda_H (R2-AUDIT-03)
    voi_max_questions: int = 3         # Max Stage-B agronomic questions per ambiguous leaf
    random_seed: int = 42
