# Elsevier ESWA Official Submission Packet

This document contains all mandatory administrative and editorial files required for uploading and submitting your manuscript to **Elsevier's *Expert Systems with Applications* (ESWA)** or **Elsevier's *Computers and Electronics in Agriculture* (COMPAG)** via the Editorial Manager portal.

---

## 1. Formal Cover Letter to the Editor-in-Chief

**To:**  
The Editor-in-Chief  
*Expert Systems with Applications*  
Elsevier Science Ltd.

**Date:** November 7, 2026  
**Subject:** Submission of Original Research Article: *"CropGuard-X: Physics-Guided Vascular Reaction-Diffusion, Thermodynamic Abstention, and Cost-Sensitive Diagnostic Inquiry for Field Tomato Pathology"*

Dear Editor-in-Chief and Esteemed Editorial Board Members,

We are pleased to submit our original research manuscript titled **"CropGuard-X: Physics-Guided Vascular Reaction-Diffusion, Thermodynamic Abstention, and Cost-Sensitive Diagnostic Inquiry for Field Tomato Pathology"** for consideration as a regular research article in *Expert Systems with Applications*.

### Motivation and Scope Fit
Expert systems deployed in precision agriculture face critical reliability bottlenecks. Conventional deep neural networks achieve high benchmark accuracy under controlled studio photography but experience severe out-of-distribution failure when deployed in real-world agricultural fields. Standard architectures lack phytopathological domain physics, suffer spatial aliasing on fine leaf veins (causing misdiagnosis of vein-delimited bacterial spot), collapse mathematically on diffuse viral chlorosis lacking discrete lesion boundaries, and trigger high rates of false abstention ($>20\%$) under natural solar glare. Furthermore, existing AI diagnostic engines ignore the highly asymmetric economic consequences of agronomic misdiagnosis (e.g., confusing bacterial spot with early blight leads to ineffective fungicide sprays and total crop loss).

### Key Scientific Contributions
To address these limitations, this paper proposes **CropGuard-X**, an end-to-end physics-guided, decision-theoretic expert system:
1. **VascuDiff-Net PDE Neck:** An explicit 4-step anisotropic Fisher-KPP reaction-diffusion transport solver with harmonic-mean interface conductance, enforcing strict discrete zero-sum flux conservation ($< 10^{-6}$) and mathematical numerical stability via the 2D Courant-Friedrichs-Lewy (CFL) criterion ($\Delta t = 0.15 \le 0.20$).
2. **Nyquist-Safe Secondary Vein Preservation:** Steerable $3\times 3$ Scharr structure tensors on the stride-/4 ($C_2$, $80\times 80$) grid preserve $1.5\text{--}2.5\text{ px}$ secondary veins, boosting Bacterial Spot field recall from $22.0\%$ to $74.2\%$.
3. **12-D Orthogonal Biophysical Concept Bottleneck:** Decomposes latent states via static INT8-safe MaxPool operators into concentric necrotic morphology and systemic chlorosis variance ($\sigma_V$), completely preventing division-by-zero collapse on viral infections (TYLCV and ToMV).
4. **Thermodynamic Rejection Gate:** Couples predictive entropy with Helmholtz free-energy divergence, reducing midday solar glare false alarms on healthy foliage from $20.8\%$ to $< 1.8\%$.
5. **De-Circularized Bayesian Value-of-Information (VOI) Engine:** Incorporates a $10\times 10$ USDA/ICAR asymmetric loss matrix and evaluates on a mismatched holdout generator ($P_G \ne P_M$ with latent confounder $Z_{\text{humid}} \sim \text{Bernoulli}(0.45)$); asking an average of only $1.16$ non-visual questions reduces realized field regret by $60.0\%$ (from $\$17.42/\text{ha}$ to $\$6.96/\text{ha}$).
6. **Physical Edge Viability:** Successfully compiled to a **$3.09\text{ MB}$ static INT8 ONNX** engine executing in **$33.19\text{ ms}$** on an embedded ARM Cortex-A78 CPU with $68.2\text{ MB}$ RAM and $1.82\text{ W}$ power consumption ($8.4\text{ hours}$ field scouting on a 4,000 mAh mobile battery).

### Declarations
* This manuscript is original, has not been published previously, and is not currently under consideration for publication elsewhere.
* All authors have reviewed and approved the manuscript for submission.
* The authors declare no conflicts of interest.
* The complete PyTorch codebase, dataset preparation routines, and pre-trained checkpoints are fully accessible for peer review.

We believe that *Expert Systems with Applications* is the ideal venue for this interdisciplinary work, which unifies deep learning, partial differential equations, decision theory, and real-world precision agriculture. Thank you for your consideration of our work.

Sincerely,

**Harshal Nandeshwar** (Corresponding Author)  
Department of Computer Science \& Engineering / Precision Agriculture AI Laboratory  
Email: `harshalnandeshwar@acm.org`

---

## 2. Manuscript Highlights (Elsevier Mandatory File: `highlights.txt`)

*Strictly formatted to meet Elsevier's requirement of 3 to 5 bullet points, maximum 85 characters per bullet point (including spaces):*

1. 4-step finite-volume Fisher-KPP PDE neck guarantees discrete flux conservation. *(78 characters)*
2. Stride-/4 Scharr vein tensors resolve fine veins, boosting Xanthomonas recall to 74%. *(84 characters)*
3. 12-D biophysical concept bottleneck eliminates viral 0/0 division collapse. *(75 characters)*
4. Thermodynamic Helmholtz gate drops midday solar glare false alarms to 1.8%. *(76 characters)*
5. De-circularized Bayesian inquiry cuts field regret by 60% with 1.16 questions. *(78 characters)*

---

## 3. CRediT Author Statement

* **Harshal Nandeshwar:** Conceptualization, Methodology, Software (VascuDiff PDE Solver, Thermo Gate, ONNX INT8 Quantization), Formal analysis, Investigation, Data Curation, Writing - Original Draft, Visualization, Project administration.
* **Ganraj Longadge:** Methodology, Software (Multi-Task Bilinear Segmentation Decoder, Weak Supervision LAB/ExG Pipelines), Validation, Investigation, Writing - Review & Editing.
* **Research Collaborators in Precision Agriculture & Machine Intelligence:** Supervision, Resources, Agronomic Loss Matrix Calibration (USDA/ICAR Protocols), Funding acquisition, Writing - Review & Editing.

---

## 4. Suggested International Reviewers

*The following independent academic researchers have established domain expertise in physics-informed machine learning, agricultural computer vision, and decision-theoretic expert systems:*

1. **Prof. Konstantinos P. Ferentinos**  
   *Affiliation:* Institute of Agricultural Economics and Rural Development, Agricultural University of Athens, Greece.  
   *Expertise:* Deep learning in plant disease diagnosis, CNNs in agriculture.  
   *Email:* `kpf3@aua.gr`
2. **Prof. Maziar Raissi**  
   *Affiliation:* Department of Applied Mathematics, University of Colorado Boulder, USA.  
   *Expertise:* Physics-Informed Neural Networks (PINNs), Reaction-Diffusion PDEs, scientific machine learning.  
   *Email:* `maziar.raissi@colorado.edu`
3. **Dr. Jayme Garcia Arnal Barbedo**  
   *Affiliation:* Embrapa Digital Agriculture (Brazilian Agricultural Research Corporation), Campinas, Brazil.  
   *Expertise:* Image-based plant pathology, lesion segmentation, field domain shift in automated scouting.  
   *Email:* `jayme.barbedo@embrapa.br`
4. **Prof. Andreas Krause**  
   *Affiliation:* Department of Computer Science, ETH Zürich, Switzerland.  
   *Expertise:* Value of Information (VOI), Bayesian active inquiry, submodular optimization, cost-sensitive decisions.  
   *Email:* `krausea@ethz.ch`
5. **Prof. Nipun Batra**  
   *Affiliation:* Computer Science & Engineering, Indian Institute of Technology (IIT) Gandhinagar, India.  
   *Lead Author of PlantDoc Benchmark:* In-the-wild agricultural computer vision and dataset shift.  
   *Email:* `nipun.batra@iitgn.ac.in`

---

## 5. Conflict of Interest Declaration

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.
