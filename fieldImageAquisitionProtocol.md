# Field Image Acquisition Protocol & Optical Calibration

Autonomous computer vision models deployed in agricultural environments operate under severe physical and optical disturbances. This document establishes the **Standard Operating Procedure (SOP)** for foliar image acquisition, camera sensor calibration, specular solar glare mitigation, and canopy stratification for CropGuard-X.

---

## 1. Optical Sensor & Camera Hardware Specifications

```
                              OPTICAL CAPTURE SETUP
  ┌────────────────────────────────────────────────────────────────────────┐
  │ Sensor Architecture:   Commercial 1/2.55" to 1/1.3" Mobile CMOS Sensor │
  │ Native Resolution:     12 MP to 48 MP Bayer Array                      │
  │ Preprocessing Pipeline: Bilinear downsample + Center crop to 320×320×3  │
  │ Working Distance:      15 cm to 30 cm from adaxial leaf surface        │
  │ Effective Field of View: 24 mm to 28 mm (35mm equivalent focal length) │
  │ Shutter Speed:         ≥ 1/250 s (Mitigates wind flutter & hand tremor)│
  │ Aperture:              f/1.8 to f/2.2 (Shallow depth-of-field isolation│
  │ ISO Sensitivity:       Auto (ISO 50 to ISO 400, minimizing noise)     │
  └────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Diurnal Illumination Dynamics & Specular Solar Glare Physics

### 2.1. The Biophysics of Waxy Cuticle Reflectance
The foliar epidermis of *Solanum lycopersicum* is coated with a hydrophobic epicuticular wax layer consisting of long-chain hydrocarbons, fatty acids, and triterpenoids. Under direct solar irradiance (>80,000 lux between 11:00 AM and 2:00 PM), this waxy surface exhibits strong **Fresnel specular reflection** governed by:
$$R_s = \left(\frac{n_1 \cos\theta_i - n_2 \cos\theta_t}{n_1 \cos\theta_i + n_2 \cos\theta_t}\right)^2, \quad R_p = \left(\frac{n_1 \cos\theta_t - n_2 \cos\theta_i}{n_1 \cos\theta_t + n_2 \cos\theta_i}\right)^2$$
where $n_1 \approx 1.0$ (air), $n_2 \approx 1.48\text{--}1.52$ (plant cuticular wax), $\theta_i$ is the angle of solar incidence, and $\theta_t$ is the angle of refraction. Near Brewster's angle ($\theta_B \approx 56^\circ$), reflected light is heavily polarized, creating high-intensity specular highlights.

```
       Direct Noon Sunlight (80,000 lux)
                 \
                  \
                   \ θ_i = 56°
                    \
  ───────────────────\────── Specular Glare (White Saturation: R=G=B=255)
  Waxy Epicuticular Wax Layer (n = 1.50)
  ═════════════════════════════════════════  Parenchymal Chloroplasts (Diffuse Scatter)
  Spongy Mesophyll Tissue
```

### 2.2. Failure Mode of Naive Vision Models
In conventional RGB sensors, specular solar reflections saturate pixel wells across all three color channels ($R \approx G \approx B \approx 255$). This causes two catastrophic failure modes:
1. **Chlorophyll Signature Erasure:** Saturated white reflections obliterate the typical green reflectance peak ($550\text{ nm}$), converting dark green tissue into high-luminance white patches. Standard CNN feature extractors interpret these saturated boundaries as foreign anomalies or chlorotic lesions.
2. **Entropy Inflation & False Abstentions:** Softmax probabilities become dispersed across multiple disease classes. Naive entropy thresholding or maximum softmax probability (MSP) gates interpret this high entropy as out-of-distribution anomaly, triggering false abstention rates of **$20.8\%$ on completely healthy foliage**.

### 2.3. The CropGuard-X Solution
CropGuard-X resolves specular glare via `ThermoPDEAbstainGate`. Although specular glare disperses softmax probabilities ($\mathcal{H}_{\text{norm}} \approx 0.68$), the underlying waxy cuticle remains physically sound, resulting in a near-zero PDE transport residual ($E_{\text{PDE}} \approx 0.05 \ll \tau_E = 0.42$). The multiplicative coupling term:
$$S_{\text{thermo}}(\mathbf{x}) = \mathcal{H}_{\text{norm}}(\mathbf{x}) \cdot \left(1 + \lambda_H\,\frac{E_{\text{PDE}}(\mathbf{x})}{\tau_E}\right)$$
remains below the abstention threshold ($\tau_H = 0.65$), reducing false alarms on healthy foliage under direct noon solar glare from $20.8\%$ to **$< 1.8\%$**.

---

## 3. Canopy Stratification & Scouting Protocol

Foliar pathogen infections in tomato crops exhibit strong vertical canopy stratification dictated by spore dispersal mechanisms and microclimatic relative humidity gradients:

```
  CANOPY STRATIFICATION & PRIMARY PATHOLOGY DISTRIBUTION
  ┌────────────────────────────────────────────────────────────────────────┐
  │ UPPER CANOPY (Apical Shoots & Young Leaves)                            │
  │   - Primary Threats: TYLCV (Whitefly Vectors), Spider Mites, ToMV      │
  │   - Symptoms: Leaflet curling, yellow mosaic mottling, fine stippling  │
  ├────────────────────────────────────────────────────────────────────────┤
  │ MIDDLE CANOPY (Active Transpiration Zone)                              │
  │   - Primary Threats: Early Blight, Leaf Mold, Target Spot              │
  │   - Symptoms: Targetoid bullseye rings, adaxial yellow patches         │
  ├────────────────────────────────────────────────────────────────────────┤
  │ LOWER CANOPY (High Humidity, Soil-Contact Zone)                        │
  │   - Primary Threats: Septoria Leaf Spot, Bacterial Spot, Late Blight   │
  │   - Symptoms: Water-soaked expanding margins, angular vein-arrested flecks
  └────────────────────────────────────────────────────────────────────────┘
```

### Standard Operating Procedure (SOP) for Field Scouting:
1. **Target Selection:**
   * For suspected viral vectors (TYLCV, ToMV) or acarine infestations (Spider Mites), inspect young terminal leaflets at the **upper canopy**.
   * For fungal blights (*Alternaria*, *Phytophthora*) and bacterial spot (*Xanthomonas*), inspect mature, shaded leaflets in the **lower and middle canopy** where dew persistence exceeds 6 hours.
2. **Adaxial vs. Abaxial Inspection:**
   * Photograph the **adaxial (upper) leaf surface** for primary diagnosis.
   * If Leaf Mold (*Passalora fulva*) or Spider Mites (*Tetranychus urticae*) are suspected, invert the leaflet and capture the **abaxial (underside) surface** to confirm olive-brown sporulation or silken webbing.
3. **Framing & Orientation:**
   * Hold the mobile camera **$20\pm 5\text{ cm}$** perpendicular to the leaf blade.
   * Ensure the entire leaf silhouette occupies at least **$60\%$ of the image frame**.
   * Avoid capturing bare soil directly behind the leaf edge; when feasible, position the scout's hand or foliage behind the target to isolate the leaf blade.
4. **Motion Flutter Mitigation:**
   * Tomato leaflets flutter under field wind speeds $>3\text{ m/s}$. The scout must lightly brace the petiole stem with their fingertips without obscuring lesion boundaries, allowing the camera autofocus to lock sharply on secondary veins.
