# Master Reference: All Agronomic & Mathematical Matrices

This document serves as the master quantitative repository of all matrices, conditional probability tables (CPTs), loss matrices, and discrete convolutional kernels implemented in **CropGuard-X**.

---

## 1. The 10x10 Asymmetric Agronomic Loss Matrix $\mathbf{L}[d, a]$

The loss matrix $\mathbf{L} \in \mathbb{R}^{10 \times 10}$ formalizes the economic cost (in **$\text{USD} / \text{ha}$**) incurred when the true pathology is $d \in \{d_0, \dots, d_9\}$ and the chosen agronomic action is $a \in \{a_0, \dots, a_9\}$. Calibrated according to USDA Economic Research Service and ICAR tomato crop budget guidelines.

### Table 1: Complete $10\times 10$ Agronomic Loss Matrix $\mathbf{L}[d, a]$ ($\$ / \text{ha}$)
| True Disease ($d$) $\downarrow$ \ Action ($a$) $\rightarrow$ | $a_0$: Monitor | $a_1$: Copper | $a_2$: Azoxy | $a_3$: Mandi | $a_4$: Vent | $a_5$: Manco | $a_6$: Mite | $a_7$: Boscal | $a_8$: Whitefly | $a_9$: Rogue |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$d_0$: Healthy** | **$0.0$** | $\$14.0$ | $\$16.0$ | $\$22.0$ | $\$15.0$ | $\$14.0$ | $\$18.0$ | $\$17.0$ | $\$20.0$ | $\$35.0$ |
| **$d_1$: Bacterial Spot** | $\$68.0$ | **$0.0$** | $\$54.0$ | $\$52.0$ | $\$55.0$ | $\$42.0$ | $\$62.0$ | $\$56.0$ | $\$65.0$ | $\$48.0$ |
| **$d_2$: Early Blight** | $\$58.0$ | $\$26.0$ | **$0.0$** | $\$24.0$ | $\$28.0$ | $\$22.0$ | $\$55.0$ | $\$18.0$ | $\$60.0$ | $\$50.0$ |
| **$d_3$: Late Blight** | **$\$95.0$** | $\$48.0$ | $\$42.0$ | **$0.0$** | $\$46.0$ | $\$40.0$ | $\$88.0$ | $\$38.0$ | $\$90.0$ | $\$65.0$ |
| **$d_4$: Leaf Mold** | $\$48.0$ | $\$30.0$ | $\$22.0$ | $\$25.0$ | **$0.0$** | $\$24.0$ | $\$50.0$ | $\$20.0$ | $\$54.0$ | $\$45.0$ |
| **$d_5$: Septoria Spot** | $\$52.0$ | $\$24.0$ | $\$20.0$ | $\$26.0$ | $\$24.0$ | **$0.0$** | $\$54.0$ | $\$22.0$ | $\$58.0$ | $\$46.0$ |
| **$d_6$: Spider Mites** | $\$60.0$ | $\$58.0$ | $\$60.0$ | $\$62.0$ | $\$58.0$ | $\$58.0$ | **$0.0$** | $\$60.0$ | $\$45.0$ | $\$52.0$ |
| **$d_7$: Target Spot** | $\$56.0$ | $\$28.0$ | $\$16.0$ | $\$24.0$ | $\$22.0$ | $\$22.0$ | $\$56.0$ | **$0.0$** | $\$58.0$ | $\$48.0$ |
| **$d_8$: TYLCV** | $\$82.0$ | $\$74.0$ | $\$76.0$ | $\$78.0$ | $\$75.0$ | $\$74.0$ | $\$64.0$ | $\$76.0$ | **$0.0$** | $\$38.0$ |
| **$d_9$: Mosaic Virus** | $\$85.0$ | $\$78.0$ | $\$80.0$ | $\$82.0$ | $\$78.0$ | $\$76.0$ | $\$78.0$ | $\$80.0$ | $\$44.0$ | **$0.0$** |

### Phytopathological Justification for Key Asymmetries:
* **Late Blight Miss Penalty ($\mathbf{L}[d_3, a_0] = \$95.00/\text{ha}$):** An untreated *Phytophthora* outbreak causes complete defoliation within 7–10 days, precipitating total harvest loss.
* **Over-Spraying Healthy Leaves ($\mathbf{L}[d_0, a_1] = \$14.00/\text{ha}$):** Applying protective copper bactericide on healthy plants incurs only the direct cost of chemical inputs and tractor fuel without biological harm.
* **Fungicide Inefficacy on Bacterial Spot ($\mathbf{L}[d_1, a_2] = \$54.00/\text{ha}$):** Applying azoxystrobin (an anti-fungal strobilurin) on *Xanthomonas* (a bacterium) has zero therapeutic effect, leading to unchecked bacterial proliferation.

---

## 2. Policy Conditional Probability Table $P_M(q_j = 1 \mid d)$

The internal likelihood model used by the Bayesian VOI engine to evaluate the Expected Value of Sample Information (EVSI) across all 12 diagnostic questions:

### Table 2: Policy Likelihood Matrix $P_M \in \mathbb{R}^{10 \times 12}$
| Pathology ($d$) | $q_1$ (Rings) | $q_2$ (Halo) | $q_3$ (Margin) | $q_4$ (Vein) | $q_5$ (Mosaic) | $q_6$ (Mites) | $q_7$ (RH88) | $q_8$ (Whitefly) | $q_9$ (Lower) | $q_{10}$ (Prune) | $q_{11}$ (HotDry) | $q_{12}$ (Canker) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$d_0$: Healthy** | $0.03$ | $0.04$ | $0.02$ | $0.03$ | $0.02$ | $0.03$ | $0.20$ | $0.08$ | $0.10$ | $0.10$ | $0.25$ | $0.02$ |
| **$d_1$: Bacterial Spot** | $0.08$ | $0.84$ | $0.72$ | **$0.88$** | $0.05$ | $0.04$ | $0.78$ | $0.10$ | $0.55$ | $0.30$ | $0.12$ | $0.68$ |
| **$d_2$: Early Blight** | **$0.88$** | $0.76$ | $0.12$ | $0.25$ | $0.04$ | $0.05$ | $0.62$ | $0.10$ | $0.86$ | $0.20$ | $0.22$ | $0.74$ |
| **$d_3$: Late Blight** | $0.14$ | $0.22$ | **$0.92$** | $0.10$ | $0.04$ | $0.03$ | **$0.92$** | $0.08$ | $0.45$ | $0.18$ | $0.05$ | $0.88$ |
| **$d_4$: Leaf Mold** | $0.10$ | $0.68$ | $0.18$ | $0.32$ | $0.12$ | $0.06$ | $0.88$ | $0.12$ | $0.72$ | $0.22$ | $0.08$ | $0.15$ |
| **$d_5$: Septoria Spot** | $0.22$ | $0.74$ | $0.15$ | $0.58$ | $0.05$ | $0.05$ | $0.76$ | $0.10$ | **$0.84$** | $0.25$ | $0.14$ | $0.42$ |
| **$d_6$: Spider Mites** | $0.04$ | $0.18$ | $0.03$ | $0.08$ | $0.15$ | **$0.90$** | $0.12$ | $0.22$ | $0.40$ | $0.15$ | **$0.88$** | $0.04$ |
| **$d_7$: Target Spot** | $0.82$ | $0.52$ | $0.20$ | $0.30$ | $0.05$ | $0.06$ | $0.74$ | $0.12$ | $0.64$ | $0.20$ | $0.18$ | $0.58$ |
| **$d_8$: TYLCV** | $0.03$ | $0.35$ | $0.02$ | $0.06$ | $0.78$ | $0.12$ | $0.25$ | **$0.88$** | $0.15$ | $0.18$ | $0.68$ | $0.05$ |
| **$d_9$: Mosaic Virus** | $0.04$ | $0.28$ | $0.03$ | $0.08$ | **$0.92$** | $0.08$ | $0.28$ | $0.18$ | $0.22$ | **$0.86$** | $0.35$ | $0.08$ |

*(Note: Questions $q_1 \dots q_6$ are Stage-A visual questions pruned at $\$0$ cost because they are resolved in-lattice by the 12-D biophysical concept bottleneck).*

---

## 3. De-Circularized Base Generator Table $P_G(q_j = 1 \mid d)$

The mismatched external responder model representing field farmer responses under natural noise:

### Table 3: Generator Likelihood Matrix $P_G \in \mathbb{R}^{10 \times 12}$ ($P_G \ne P_M$)
| Pathology ($d$) | $q_1$ | $q_2$ | $q_3$ | $q_4$ | $q_5$ | $q_6$ | $q_7$ | $q_8$ | $q_9$ | $q_{10}$ | $q_{11}$ | $q_{12}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$d_0$: Healthy** | $0.06$ | $0.08$ | $0.05$ | $0.07$ | $0.05$ | $0.06$ | $0.18$ | $0.12$ | $0.16$ | $0.14$ | $0.30$ | $0.05$ |
| **$d_1$: Bacterial Spot** | $0.15$ | $0.74$ | $0.63$ | $0.79$ | $0.09$ | $0.07$ | $0.66$ | $0.15$ | $0.48$ | $0.35$ | $0.18$ | $0.58$ |
| **$d_2$: Early Blight** | $0.79$ | $0.68$ | $0.18$ | $0.31$ | $0.08$ | $0.09$ | $0.54$ | $0.14$ | $0.77$ | $0.25$ | $0.26$ | $0.65$ |
| **$d_3$: Late Blight** | $0.20$ | $0.29$ | $0.83$ | $0.16$ | $0.08$ | $0.06$ | $0.81$ | $0.12$ | $0.42$ | $0.22$ | $0.10$ | $0.79$ |
| **$d_4$: Leaf Mold** | $0.16$ | $0.60$ | $0.24$ | $0.38$ | $0.18$ | $0.10$ | $0.77$ | $0.16$ | $0.65$ | $0.26$ | $0.14$ | $0.22$ |
| **$d_5$: Septoria Spot** | $0.29$ | $0.66$ | $0.21$ | $0.51$ | $0.09$ | $0.08$ | $0.65$ | $0.14$ | $0.75$ | $0.30$ | $0.19$ | $0.39$ |
| **$d_6$: Spider Mites** | $0.08$ | $0.24$ | $0.07$ | $0.13$ | $0.21$ | $0.81$ | $0.16$ | $0.28$ | $0.38$ | $0.20$ | $0.79$ | $0.08$ |
| **$d_7$: Target Spot** | $0.73$ | $0.46$ | $0.26$ | $0.36$ | $0.09$ | $0.10$ | $0.63$ | $0.16$ | $0.57$ | $0.25$ | $0.22$ | $0.51$ |
| **$d_8$: TYLCV** | $0.07$ | $0.39$ | $0.06$ | $0.11$ | $0.70$ | $0.18$ | $0.24$ | $0.79$ | $0.20$ | $0.24$ | $0.60$ | $0.09$ |
| **$d_9$: Mosaic Virus** | $0.08$ | $0.33$ | $0.07$ | $0.14$ | $0.83$ | $0.13$ | $0.26$ | $0.24$ | $0.26$ | $0.77$ | $0.38$ | $0.13$ |

---

## 4. Latent Environmental Confounder Shift Vector $\mathbf{\Delta}_{\text{humid}}$

When greenhouse relative humidity exceeds threshold limits ($Z_{\text{humid}} = 1 \sim \text{Bernoulli}(0.45)$), the generator probabilities shift according to:
$$P_G(q_j = 1 \mid d, Z_{\text{humid}}) = \text{Clamp}\Big(P_{G, \text{base}}(q_j=1|d) + Z_{\text{humid}} \cdot \mathbf{\Delta}_{\text{humid}}[j], 0.01, 0.99\Big)$$

### Table 4: Confounder Shift Vector
| Question ID | $q_1$ | $q_2$ | $q_3$ | $q_4$ | $q_5$ | $q_6$ | $q_7$ | $q_8$ | $q_9$ | $q_{10}$ | $q_{11}$ | $q_{12}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$\mathbf{\Delta}_{\text{humid}}$ Shift** | $+0.02$ | $+0.03$ | $+0.14$ | $+0.01$ | $0.00$ | $-0.02$ | **$+0.22$** | $-0.03$ | $+0.12$ | $+0.02$ | **$-0.15$** | $+0.11$ |

---

## 5. Steerable Scharr Gradient Kernels

Normalized $3\times 3$ steerable convolution kernels for horizontal and vertical directional gradient extraction:
$$\mathbf{S}_x = \frac{1}{32}\begin{bmatrix}-3 & 0 & +3\\ -10 & 0 & +10\\ -3 & 0 & +3\end{bmatrix}, \quad \mathbf{S}_y = \mathbf{S}_x^T = \frac{1}{32}\begin{bmatrix}-3 & -10 & -3\\ 0 & 0 & 0\\ +3 & +10 & +3\end{bmatrix}$$
$$\sum |\mathbf{S}_x| = \frac{3 + 10 + 3 + 3 + 10 + 3}{32} = \frac{32}{32} = 1.0 \quad (\text{Normalized Amplitude})$$
