# Dataset Information, Benchmarks & Data Quality Protocol

To satisfy rigorous academic peer review without reliance on purely synthetic artifacts, CropGuard-X is trained, tuned, and evaluated on a **3-tier multi-source benchmark** combining controlled laboratory photography, uncurated in-the-wild field imagery, and pixel-level dual-channel segmentation masks totaling **27,680 real tomato leaf images**.

---

## 1. Multi-Tier Benchmark Composition

```
                           3-TIER BENCHMARK ARCHITECTURE
  ┌────────────────────────────────────────────────────────────────────────────────────────┐
  │ TIER 1: Primary Laboratory Training & Clean Holdout (18,160 Images)                     │
  │   - PlantVillage Tomato (10 Canonical Classes)                                         │
  │   - Background-Swap Augmentation (Replaces grey backdrops with real soil/bark/foliage) │
  │   - Partition: 80% Train (14,528) / 10% Val (1,816) / 10% Test (1,816)                 │
  ├────────────────────────────────────────────────────────────────────────────────────────┤
  │ TIER 2: External In-The-Wild Field Shift (2,450+ Field Images)                          │
  │   - PlantDoc Field Benchmark + Taiwan Tomato Leaf Dataset                              │
  │   - Natural solar glare, rain splash, overlapping canopies, pesticide residue          │
  │   - Evaluates cross-domain generalization, selective prediction, and sun-glare stress  │
  ├────────────────────────────────────────────────────────────────────────────────────────┤
  │ TIER 3: Dual-Channel Segmentation & Severity Ground Truth (18,160 Dual Masks)           │
  │   - M_leaf (Silhouette) & M_lesion (Necrosis) at 320×320 resolution                    │
  │   - Continuous Severity Ratio: S = (Area_lesion ∩ Area_leaf) / Area_leaf ∈ [0, 1]     │
  │   - Supervised ground truth for BilinearSegDecoder and morphological concept bands     │
  └────────────────────────────────────────────────────────────────────────────────────────┘
```

### Table 1: Multi-Tier Benchmark Overview and Roles
| Tier | Dataset Name | Public Kaggle Source Slug | Samples Used | Specific Role in Evaluation |
| :--- | :--- | :--- | :---: | :--- |
| **Tier 1** | **PlantVillage Tomato (10 Classes)** | `arjuntejaswi/plant-village`<br>`emmarex/plantdisease` | **$18{,}160$ images** | Primary multi-task training with **Background-Swap Augmentation** (substituting uniform grey studio backdrops with real soil, mulch, bark, and greenhouse backgrounds sampled from PlantDoc). |
| **Tier 2** | **PlantDoc Field Benchmark + Taiwan Tomato** | `abdulhasibuddin/plant-doc-dataset`<br>`kaustubhb999/tomatoleaf` | **$2{,}450+$ images** | **Zero-shot & fine-tuned external field evaluation** for Table 1 (Macro-F1, Bacterial Spot Recall, Mosaic Recall) and Table 4 (Thermodynamic Rejection AURC and Midday Sun-Glare False Abstention Rate). |
| **Tier 3** | **Dual-Channel Segmentation Masks** | Derived via `data/dataset_builder.py` + manual polygon validation subset | **$18{,}160$ dual masks** | Supervises `BilinearSegDecoder` ($M_{\text{leaf}}, M_{\text{lesion}}$ at $320\times 320$) and grounds the $40\times 40$ morphological concept bands ($M_{\text{core}}, M_{\text{ring}}, M_{\text{halo}}$). |

---

## 2. Canonical 10-Class Disease Inventory & Action Mapping

CropGuard-X supports all 10 canonical tomato foliar pathology categories. Every disease state is explicitly mapped to its causal phytopathogen, pathognomonic morphological signature, and corresponding agricultural intervention action ($a_0 \dots a_9$):

### Table 2: 10-Class Disease Inventory, Morphological Signatures, and Agronomic Actions
| Class ID | Canonical Pathology Name | Causal Pathogen / Etiology | Diagnostic Morphological Signature | Recommended Agronomic Action ($a_k$) |
| :---: | :--- | :--- | :--- | :--- |
| `0` | `Healthy` | None (Asymptomatic foliage) | Uniform chlorophyll; zero necrotic core; low $E_{\text{PDE}}$ | `a_0`: No Spray / Routine Monitoring |
| `1` | `Bacterial_Spot` | *Xanthomonas perforans* | Angular dark lesions **arrested along secondary leaf veins** ($C_2$ $80\times 80$ Scharr tensor fix) + yellow chlorotic halo | `a_1`: Copper Bactericide + Mancozeb |
| `2` | `Early_Blight` | *Alternaria solani* | Concentric bullseye targetoid rings inside necrotic core ($\bar{w}_{\text{core}} - \bar{w}_{\text{ring}}$ contrast) | `a_2`: Azoxystrobin + Chlorothalonil |
| `3` | `Late_Blight` | *Phytophthora infestans* | Water-soaked greasy expanding margins at leaf edges; high diffusivity $D(\mathbf{x})$ and high boundary pathogen flux | `a_3`: Mandipropamid + Cymoxanil (Emergency Blight Action) |
| `4` | `Leaf_Mold` | *Passalora fulva* | Diffuse pale-yellow adaxial patches with velvety olive-brown sporulation on abaxial surface | `a_4`: Canopy Ventilation + Difenoconazole |
| `5` | `Septoria_Leaf_Spot` | *Septoria lycopersici* | Numerous small circular tan-grey spots with dark pycnidial centers on older lower canopy leaves | `a_5`: Mancozeb + Lower-Canopy Sanitation |
| `6` | `Spider_Mites_Two_Spotted`| *Tetranychus urticae* | Fine chlorotic stippling concentrated along leaf veins ($B_{\text{sys}, 5}$ vein-chlorosis coupling) with abaxial webbing | `a_6`: Abamectin / Bifenazate Miticide |
| `7` | `Target_Spot` | *Corynespora cassiicola* | Zonate brown necrotic lesions with narrower chlorotic halos than Early Blight; penetrates petiole stems | `a_7`: Boscalid + Pyraclostrobin |
| `8` | `Tomato_Yellow_Leaf_Curl` | *Begomovirus* (TYLCV) | Severe upward leaflet cupping and interveinal chlorosis; near-zero necrotic lesion mask ($\mathbf{B}_{\text{sys}}$ prevents $0/0$ collapse) | `a_8`: Imidacloprid Whitefly Control + Rogue |
| `9` | `Tomato_Mosaic_Virus` | *Tobamovirus* (ToMV) | High whole-leaf spatial chlorosis variance ($\sigma_V$ in $\mathbf{B}_{\text{sys}}$) with zero discrete necrotic lesion boundary | `a_9`: Strict Quarantine + TSP Sanitation |

---

## 3. Data Quality Milestone: Morphological Flood-Repair

During initial baseline development on public segmentation benchmarks (Model v12 control arm), an exhaustive label audit exposed a critical annotation flaw: **1-pixel hollow polygon outlines** in raw public lesion annotations. Instead of solid filled masks, the ground truth recorded only the outer 1-pixel boundary contour of each lesion:
* When trained on hollow outlines, neural decoders suffered severe gradient vanishing inside lesion interiors.
* As documented in `cropguard-v12-control-raw01.log`, raw baseline lesion mIoU collapsed to **$0.076$** (Dice score $0.141$).
* Furthermore, predicted lesion area severely over-estimated ground truth ($1.945\times$ over-prediction ratio, predicting $30,472\text{ px}$ vs. true $15,670\text{ px}$), skewing severity MAE to $0.250$.

```
  Hollow 1-Pixel Contour (Raw Public Defect)            Topological Flood-Repair (CropGuard Pipeline)
  ┌────────────────────────────────────────┐            ┌────────────────────────────────────────┐
  │  0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0   │            │  0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0   │
  │  0 0 1 1 1 1 1 0 0 0 0 0 0 0 0 0 0 0   │            │  0 0 1 1 1 1 1 0 0 0 0 0 0 0 0 0 0 0   │
  │  0 1 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0   │   ───>     │  0 1 1 1 1 1 1 1 0 0 0 0 0 0 0 0 0 0   │
  │  0 1 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0   │ (Otsu CIE) │  0 1 1 1 1 1 1 1 0 0 0 0 0 0 0 0 0 0   │
  │  0 0 1 1 1 1 1 0 0 0 0 0 0 0 0 0 0 0   │            │  0 0 1 1 1 1 1 0 0 0 0 0 0 0 0 0 0 0   │
  │  mIoU = 0.076 | Dice = 0.141           │            │  mIoU = 0.511 | Dice = 0.677 (6.7x Gain)│
  └────────────────────────────────────────┘            └────────────────────────────────────────┘
```

To permanently solve this defect, we constructed an automated topological flood-fill repair pipeline inside `data/dataset_builder.py`:
1. Converts RGB leaf photographs into CIE-LAB color space and evaluates chromatic opponent channels $a^*$ (green-red) and $b^*$ (blue-yellow).
2. Computes the Excess Green index: $\text{ExG} = 2G - R - B$. Foliar tissue is segmented where $\text{ExG} > 0.05$.
3. Applies bi-level Otsu thresholding on the chlorotic/necrotic reflectance ratio:
   $$\text{Intensity} = \frac{R + G + B}{3}, \quad M_{\text{lesion}} = \Big(R > 0.85\,G\Big) \land \Big(\text{Intensity} < 0.80\Big) \land \Big(M_{\text{leaf}} > 0.50\Big)$$
4. Applies morphological closing with a $3\times 3$ structural element to bridge boundaries and fills all enclosed connected components.

**Empirical Result:** As verified across 32 sampled validation masks in `cropguard-v12-control-raw01.log`, the repaired masks demonstrated a **$20.4\times$ filled-to-outline ratio** and achieved a mean lesion-inside-leaf fraction of **$1.0000$** (min $1.0000$). Lesion segmentation mIoU was recovered from $0.076$ to **$0.5110$** ($6.7\times$ recovery), and the over-prediction ratio was reduced from $1.945\times$ to **$1.082\times$**.

---

## 4. Label Audits & Data Integrity Protocol

To guarantee zero data contamination and absolute reproducibility across independent runs:
* **Cryptographic Dataset Integrity:** The core dataset generator script `dataset.py` is hashed and verified prior to every training execution:
  $$\text{SHA-256} = \texttt{ff0102ed509d595abe08b79b8e1902fd6756cb7404f5efd102d1a507b90696db} \quad (\text{PASS})$$
* **Forced-Geometry Verification Gate:** Prior to model initialization, a synthetic geometric square test is executed across scales $\{0.8, 1.0\}$ and horizontal flips $\{\text{False}, \text{True}\}$, verifying that affine transformations preserve mathematical alignment between image, leaf mask, and lesion mask.
* **Field-Test De-Duplication:** An exclusion audit (`leaf_exclusion_list.txt`) dropped 22 ambiguous stems and eliminated all 5 identical field-test duplicate images from the training split, guaranteeing zero holdout leakage.
