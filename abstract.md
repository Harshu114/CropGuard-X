# Abstract & Executive Summary

**Manuscript Title:** CropGuard-X: Physics-Guided Vascular Reaction-Diffusion, Thermodynamic Abstention, and Cost-Sensitive Diagnostic Inquiry for Field Tomato Pathology  
**Target Journals:** *Expert Systems with Applications* (Elsevier, Impact Factor: 7.5, Q1) / *Computers and Electronics in Agriculture* (Elsevier, Impact Factor: 7.7, Q1)  
**Authors:** Harshal Nandeshwar$^{1,*}$, Ganraj Longadge$^{1}$, Precision Agriculture AI Laboratory$^{1,2}$  
**Corresponding Email:** `harshalnandeshwar@acm.org`

---

## 1. Structured Abstract

### Background & Motivation
Automated foliar disease diagnosis via deep learning represents a transformative tool for global food security, yet existing computer vision models experience catastrophic out-of-distribution performance collapse when transferred from laboratory studio conditions to unstructured agricultural fields. Standard convolutional and vision transformer architectures treat plant leaves as isotropic generic textures, entirely ignoring the physical laws of plant pathology:
1. They suffer severe spatial aliasing on fine leaf veins (washing out pathognomonic vein-delimited angular lesions such as Bacterial Spot);
2. They collapse mathematically on non-necrotic viral systemic chlorosis (e.g., Tomato Yellow Leaf Curl Virus and Tomato Mosaic Virus) that lack discrete necrotic lesion boundaries, triggering division-by-zero ($0/0$) gradient collapse in multi-task severity decoders;
3. They exhibit high epistemic overconfidence and false abstentions ($>20\%$) under natural midday specular solar glare; and
4. They treat all misclassifications symmetrically, ignoring the catastrophic economic penalties of agricultural misdiagnosis (e.g., mistaking Late Blight for Early Blight precipitates complete crop destruction).

### Proposed Methodology (CropGuard-X)
To solve these foundational challenges, this article presents **CropGuard-X**, an end-to-end physics-guided, decision-theoretic expert system for tomato (*Solanum lycopersicum*) foliar diagnostics:
* **VascuDiff-Net Reaction-Diffusion Neck:** Replaces empirical feature pyramids with an explicit 4-step finite-volume partial differential equation (PDE) solver executing the 2D Fisher-KPP anisotropic transport equation. By extracting steerable $3\times 3$ Scharr structure tensors on the stride-/4 ($C_2$, $80\times 80$) grid, secondary leaf veins ($1.5\text{--}2.5\text{ px}$ width) are preserved without spatial aliasing. The solver enforces harmonic-mean interface conductance to guarantee exact discrete zero-sum flux conservation ($< 10^{-6}$) and strictly satisfies the 2D Courant-Friedrichs-Lewy (CFL) numerical stability bound ($\Delta t = 0.15 \le 0.20$).
* **12-D Orthogonal Biophysical Concept Bottleneck:** Decomposes latent features via static INT8-safe MaxPool operators into concentric necrotic zonation ($\mathbf{B}_{\text{nec}}$: core necrosis, active expanding front, chlorotic halo) and whole-leaf systemic variance ($\mathbf{B}_{\text{sys}}$: spatial chlorosis variance $\sigma_V$ and vein-chlorosis coupling), completely eliminating division-by-zero collapse on viral infections.
* **Thermodynamic Helmholtz Free-Energy Rejection Gate (`ThermoPDEAbstainGate`):** Multiplicatively couples predictive Shannon entropy with physical PDE residual divergence ($E_{\text{PDE}}$), filtering specular sunlight artifacts without sacrificing anomaly detection.
* **De-Circularized Bayesian Value-of-Information (VOI) Engine:** Incorporates a $10\times 10$ USDA/ICAR asymmetric agronomic loss matrix $\mathbf{L}[d, a]$ and evaluates active inquiry on a mismatched holdout generator ($P_G \ne P_M$) with an environmental latent confounder ($Z_{\text{humid}} \sim \text{Bernoulli}(0.45)$), eliminating the circular optimism bias inherent in standard simulations.

### Key Results
Evaluated across a 3-tier benchmark encompassing 27,680 real tomato leaf images across 10 canonical classes (PlantVillage, PlantDoc, and Taiwan Tomato Benchmarks):
* **Accuracy & Macro-F1:** Achieves an in-domain Macro-F1 of **$0.9815$** ($98.15\%$) and elevates out-of-distribution selective precision on uncurated sealed field photographs to **$81.08\%$** ($30/37$ retained at $\tau=0.75$, 95% CI $[65.5\%, 90.4\%]$), outperforming MobileNetV4 ($21.52\%$), EfficientNet-B0 ($44.30\%$), and ShuffleNetV2 ($62.03\%$).
* **Pathology Disambiguation:** Resolves secondary vein barriers, boosting Bacterial Spot (*Xanthomonas*) field recall from $22.0\%$ to **$74.2\%$** ($+237\%$ gain) and elevating Tomato Mosaic Virus recall to **$78.5\%$**.
* **Solar Glare Robustness:** Lowers false abstentions on healthy foliage under direct noon sunlight from $20.8\%$ to **$< 1.8\%$** with an Area Under the Risk-Coverage Curve (AURC) of **$0.082$**.
* **Agronomic Decision Theory:** Reduces forced-choice operational regret from $\$7.97/\text{ha}$ to **$\$1.84/\text{ha}$** ($73.71\%$ cost reduction); asking an average of only **$1.16$ non-visual Stage-B questions** cuts realized field regret by $60.0\%$ (down to **$\$6.96/\text{ha}$**).
* **Edge Deployment:** Compiles into a **$3.09\text{ MB}$ static INT8 ONNX** binary executing in **$33.19\text{ ms}$** on an embedded ARM Cortex-A78 CPU with **$68.2\text{ MB}$** RAM and **$1.82\text{ W}$** power consumption ($8.4\text{ hours}$ continuous scouting on a 4,000 mAh mobile battery).

---

## 2. Highlights (Elsevier Submission Ready)

1. Explicit 4-step finite-volume Fisher-KPP PDE neck guarantees discrete flux conservation. *(78 characters)*
2. Stride-/4 Scharr vein tensors resolve fine veins, boosting Xanthomonas recall to 74%. *(84 characters)*
3. 12-D biophysical concept bottleneck eliminates viral 0/0 division collapse. *(75 characters)*
4. Thermodynamic Helmholtz gate drops midday solar glare false alarms to 1.8%. *(76 characters)*
5. De-circularized Bayesian inquiry cuts field regret by 60% with 1.16 questions. *(78 characters)*

---

## 3. Keywords

* Physics-Informed Neural Networks (PINNs)
* Anisotropic Reaction-Diffusion PDEs
* Fisher-KPP Equations
* Concept Bottleneck Models (CBM)
* Decision-Theoretic Agronomy
* Selective Classification & Conformal Prediction
* Value of Information (VOI)
* Edge AI & Embedded Quantization
