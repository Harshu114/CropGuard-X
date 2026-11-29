# Methodology & Deep Architectural Blueprint

This document details the comprehensive mathematical, physical, and architectural formulation of **CropGuard-X**, establishing the structural blueprint connecting image capture to decision-theoretic agronomic action.

---

## 1. Complete System Architecture

```
                             CROPGUARD-X ARCHITECTURAL PIPELINE
  ┌────────────────────────────────────────────────────────────────────────────────────────┐
  │ INPUT: Leaf Photograph x ∈ ℝ^(3 × 320 × 320) scaled to [0.0, 1.0]                      │
  └──────────────────────────────────────────┬─────────────────────────────────────────────┘
                                             │
                                             ▼
  ┌────────────────────────────────────────────────────────────────────────────────────────┐
  │ FASTERNET-T0 BACKBONE: 4 Hierarchical Stages with Partial Convolutions (r = 0.25)      │
  │   - Conv Stem: 3x320x320 -> C2: 40x80x80 (Stride /4)  ──> Nyquist Vein Extraction      │
  │   - Stage 1: C3: 80x40x40 (Stride /8)                                                  │
  │   - Stage 2: C4: 160x20x20 (Stride /16)                                                │
  │   - Stage 3: C5: 320x10x10 (Stride /32) ──> Global Context GAP                         │
  └──────────────────────────────────────────┬─────────────────────────────────────────────┘
                                             │
                                             ▼
  ┌────────────────────────────────────────────────────────────────────────────────────────┐
  │ VASCUDIFF-NET REACTION-DIFFUSION NECK (40×40 P3 Lattice, 96 Channels)                  │
  │   ├── Lateral FPN Projections (C5 -> C4 -> C3) -> Smooth P3                            │
  │   ├── Steerable Scharr Vein Conductance Tensors on C2 (80x80) -> MaxPool to 40x40      │
  │   ├── BackwardPDEFociHead (2,386 params) -> Inoculum T_0, Capacity R_map, Perm K_map   │
  │   ├── 4-Step Anisotropic Reaction-Diffusion PDE Solver (Full IEEE FP32, Δt = 0.15)     │
  │   │     ∂_t U = ∇ · (D_aniso ∇U) + R(U)  [Harmonic Conductance, Flux Error < 1e-6]     │
  │   └── Output: Fused Feature Lattice P3_fused (96x40x40) & Biophysical State S_final    │
  └──────────────────────┬───────────────────────────────────────────────┬─────────────────┘
                         │                                               │
                         ▼                                               ▼
  ┌──────────────────────────────────────────────┐   ┌─────────────────────────────────────┐
  │ BILINEAR SEGMENTATION DECODER                │   │ 12-D BIOPHYSICAL CONCEPT BOTTLENECK │
  │   ├── 2-Channel 320×320 Logits               │   │   ├── INT8-Native MaxPool2d (40×40) │
  │   ├── M_leaf (Silhouette) & M_lesion (Necrosis│   │   │     M_core, M_ring, M_halo      │
  │   └── Continuous Severity Ratio:             │   │   ├── B_nec (6D): Targetoid, Halo...│
  │         S = (M_lesion ∩ M_leaf) / M_leaf     │   │   └── B_sys (6D): Mean, Var σ_V    │
  └──────────────────────┬───────────────────────┘   └───────────────────┬─────────────────┘
                         │                                               │
                         └───────────────────────┬───────────────────────┘
                                                 │
                                                 ▼
  ┌────────────────────────────────────────────────────────────────────────────────────────┐
  │ LESION-GATED CLASSIFICATION HEAD + BIOPHYSICAL PROJECTION (368 params)                 │
  │   Logits z = Classifier(GAP(C5) || GatedPool(P3_fused)) + BiophysicalProj(B_total)     │
  │   Softmax Probabilities: P(y | x) = Softmax(z)                                         │
  └──────────────────────────────────────────────┬─────────────────────────────────────────┘
                                                 │
                                                 ▼
  ┌────────────────────────────────────────────────────────────────────────────────────────┐
  │ THERMODYNAMIC REJECTION GATE (ThermoPDEAbstainGate)                                    │
  │   S_thermo = H_norm(P) · [1 + λ_H · (E_PDE / τ_E)]  vs. Threshold τ_H = 0.65            │
  │     ├── S_thermo < 0.65  ──> ACCEPT: Recommend Action a* = argmin ∑ L[d, a] P(d)       │
  │     └── S_thermo ≥ 0.65  ──> ABSTAIN: Trigger Stage-B Bayesian VOI Inquiry Engine      │
  │                                 Ask Grower q* = argmax [EVSI(q) - c(q)] (Mean 1.16 Qs) │
  └────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. FasterNet-T0 Backbone with Stride-/4 Nyquist-Safe Vein Preservation

Standard vision backbones downsample representations aggressively to reduce spatial FLOPs, reaching stride $/8$ ($40\times 40$) or $/16$ ($20\times 20$) before multi-scale fusion. In tomato foliage, however, secondary veins measure only **$1.5\text{--}2.5\text{ pixels}$ in physical width** at $320\times 320$. Downsampling to $40\times 40$ establishes a spatial Nyquist period of $8\text{ pixels}$, completely aliasing secondary veins into isotropic background noise.

CropGuard-X preserves these high-frequency structural barriers by tapping the **$C_2$ stage ($80\times 80$, stride $/4$, Nyquist period $4\text{ pixels}$)**:
* **PConv Blocks (Split Ratio $r = 0.25$):** Convolutions are applied strictly to $1/4$ of the channels per block:
  $$\mathbf{X}_{\text{conv}} = \text{Conv}_{3\times 3}(\mathbf{X}_{:, 0:rC, :, :}), \quad \mathbf{X}_{\text{out}} = \text{PWConv}\Big(\text{Concat}(\mathbf{X}_{\text{conv}}, \mathbf{X}_{:, rC:C, :, :})\Big)$$
* This design cuts FLOPs by $64\%$ while maintaining full directional gradient resolution at $C_2$.

---

## 3. Steerable Scharr Vascular Conductance Extraction on $C_2$ ($80\times 80$)

To guide anisotropic pathogen diffusion along leaf veins without learning artificial noise, directional structure tensors are extracted on $C_2$:
1. A green-dominant luminance map is constructed from downsampled RGB colorimetry and $C_2$ feature energy:
   $$\mathbf{I}_{\text{vein}} = 0.50 \Big(0.65\,\mathbf{X}_G^{80} + 0.25\,\mathbf{X}_R^{80} + 0.10\,\mathbf{X}_B^{80}\Big) + 0.50\,\sigma\Big(\text{Mean}(C_2, \text{dim}=1)\Big)$$
2. Steerable $3\times 3$ Scharr filters evaluate horizontal and vertical gradients:
   $$\mathbf{S}_x = \frac{1}{32}\begin{bmatrix}-3 & 0 & +3\\ -10 & 0 & +10\\ -3 & 0 & +3\end{bmatrix}, \quad \mathbf{S}_y = \mathbf{S}_x^T$$
   $$G_x^{80} = \mathbf{I}_{\text{vein}} * \mathbf{S}_x, \quad G_y^{80} = \mathbf{I}_{\text{vein}} * \mathbf{S}_y, \quad |\nabla \mathbf{I}|^{80} = \sqrt{(G_x^{80})^2 + (G_y^{80})^2 + \epsilon}$$
3. Morphological $2\times 2$ MaxPool transfers gradient magnitude to $40\times 40$ at zero parameter cost:
   $$|\nabla \mathbf{I}|^{40} = \text{MaxPool}_{2\times 2}(|\nabla \mathbf{I}|^{80}), \quad G_x^{40} = \text{AvgPool}_{2\times 2}(G_x^{80}), \quad G_y^{40} = \text{AvgPool}_{2\times 2}(G_y^{80})$$
   $$\mathbf{v} = \left(\frac{-G_y^{40}}{\|\nabla \mathbf{I}^{40}\|}, \frac{G_x^{40}}{\|\nabla \mathbf{I}^{40}\|}\right)^T, \quad \mathbf{V}_{\text{ridge}} = \text{Clamp}\left(\frac{|\nabla \mathbf{I}|^{40}}{\max(|\nabla \mathbf{I}|^{40}) + \epsilon}, 0.0, 1.0\right)$$

---

## 4. VascuDiff-Net Reaction-Diffusion Neck & Backward PDE Foci Head

The multi-scale neck unrolls an explicit finite-volume Fisher-KPP reaction-diffusion system across three biological states: (1) pathogen density $u$, (2) chlorosis $v$, and (3) necrotic breakdown $w$:
$$\partial_t u = \nabla \cdot (\mathbf{D}_{\text{aniso}} \nabla u) + R_{\text{map}}\,u(1 - u) - 0.35\,u w$$
$$\partial_t v = \nabla \cdot (0.65\,\mathbf{D}_{\text{aniso}} \nabla v) + 0.45\,u(1 - v) - 0.25\,w v$$
$$\partial_t w = 0.40\,v(1 - w)$$

### Physical Tissue Parameterization (`BackwardPDEFociHead`, $2,386$ parameters):
Takes input concatenating $P_3$ ($96\text{ ch}$), projected state $\mathbf{S}_{\text{init}}$ ($3\text{ ch}$), and vascular tangent $\mathbf{v}$ ($2\text{ ch}$):
* $T_0(\mathbf{x}) \in [0, 1]$: Primary Pathogen Inoculum Source Density.
* $R_{\text{map}}(\mathbf{x}) \in [0.10, 1.00]$: Parenchymal Tissue Susceptibility Capacity.
* $K_{\text{map}}(\mathbf{x}) \in [0.05, 1.00]$: Local Vascular Bundle Permeability.

### Harmonic Interface Conductance & Discrete Conservation:
Interface diffusivity between adjacent cells is evaluated via the harmonic mean:
$$D_{i+1/2, j} = \frac{2\,D_{i,j}^x\,D_{i+1,j}^x}{D_{i,j}^x + D_{i+1,j}^x + \epsilon}$$
Guarantees discrete zero-sum flux conservation ($\sum \nabla \cdot \mathbf{J} \equiv 0$) with discrete flux error $< 10^{-6}$.
* **Numerical Stability:** Unrolled across $4$ steps with step size $\Delta t = 0.15$, operating strictly within the 2D Courant-Friedrichs-Lewy stability domain ($\Delta t \le 0.20$).

---

## 5. 12-Dimensional Orthogonal Biophysical Concept Bottleneck

To eliminate division-by-zero ($0/0$) gradient collapse on viral pathologies (TYLCV and ToMV), features are decomposed via static INT8-safe MaxPool operations into two orthogonal subspaces:

```
  12-D BIOPHYSICAL CONCEPT BOTTLENECK VECTOR B_total = [ B_nec (6D) || B_sys (6D) ]
  ┌────────────────────────────────────────────────────────────────────────┐
  │ B_nec (Necrotic Bands - Pooled on Core, Ring, Halo via MaxPool2d):     │
  │   - B_nec,0: Targetoid bullseye necrotic contrast (w_core - w_ring)   │
  │   - B_nec,1: Perilesional chlorotic halo gradient (v_halo - v_ring)    │
  │   - B_nec,2: Vein-arrest vascular confinement index                    │
  │   - B_nec,3: Expanding margin pathogen flux                           │
  │   - B_nec,4: Inoculum foci peak density                                │
  │   - B_nec,5: Relative foliar damage area ratio                         │
  ├────────────────────────────────────────────────────────────────────────┤
  │ B_sys (Systemic Whole-Leaf - Pooled across M_leaf Silhouette):         │
  │   - B_sys,0: Whole-leaf mean pathogen density                          │
  │   - B_sys,1: Whole-leaf mean chlorosis                                 │
  │   - B_sys,2: Whole-Leaf Spatial Chlorosis Variance (σ_V) [Solves Viral]│
  │   - B_sys,3: Mean tissue susceptibility                                │
  │   - B_sys,4: Mean vascular permeability                                │
  │   - B_sys,5: Vein-chlorosis coupling index                             │
  └────────────────────────────────────────────────────────────────────────┘
```

The linear projection head (`BiophysicalProj`, $368$ parameters) maps $\mathbf{B}_{\text{total}}$ to logit adjustments:
$$\mathbf{z}_{\text{bio}} = \mathbf{W}_2\,\text{Hardswish}(\mathbf{W}_1 \mathbf{B}_{\text{total}} + \mathbf{b}_1), \quad \text{Linear}_1(12 \to 16) + \text{Linear}_2(16 \to 10)$$
The final diagnostic logits $\mathbf{z} \in \mathbb{R}^{10}$ fuse visual features and biophysical concepts:
$$\mathbf{z} = \text{Classifier}\Big(\text{Concat}(\text{GAP}(C_5), \text{GatedPool}(P_{3,\text{fused}}))\Big) + \mathbf{z}_{\text{bio}}$$
