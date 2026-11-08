# Related Work & Literature Review

Automated foliar disease diagnosis lies at the confluence of five foundational disciplines in machine intelligence and agricultural science: (1) deep learning in foliar plant pathology, (2) physics-informed neural networks and biological reaction-diffusion partial differential equations, (3) concept bottleneck models and explainable artificial intelligence (XAI), (4) selective classification and conformal prediction under domain shift, and (5) cost-sensitive decision theory and Bayesian Value of Information.

---

## 1. Deep Learning in Automated Foliar Plant Pathology

Automated plant disease diagnosis via computer vision has advanced rapidly since the public release of the PlantVillage benchmark by Hughes and Salathé (2015), which compiled over $54{,}000$ laboratory-curated leaf photographs spanning 38 crop-disease pairs. Early breakthrough studies established that deep convolutional neural networks (CNNs), such as AlexNet, VGG, and ResNet, could achieve classification accuracies exceeding $98\%$ under uniform studio backgrounds (Mohanty et al., 2016; Ferentinos, 2018). Subsequent investigations transitioned toward lightweight edge backbones, including MobileNetV2/V3 (Howard et al., 2019), ShuffleNetV2 (Ma et al., 2018), and EfficientNet (Tan and Le, 2019), along with Vision Transformers (ViTs) that leverage global self-attention (Dosovitskiy et al., 2020; Wang et al., 2021).

However, as highlighted by Barbedo (2019) and rigorously demonstrated by Singh et al. (2020) through the PlantDoc benchmark, models trained exclusively on laboratory imagery suffer catastrophic performance degradation ($>30\text{--}50\%$ drop in accuracy) when deployed in open agricultural fields. Real-world foliar imagery introduces complex domain shifts, including:
* Variable diurnal solar illumination and specular reflection;
* Soil splash and pesticide chemical residues on foliar surfaces;
* Complex background canopies with overlapping leaves; and
* Co-occurring nutritional deficiencies (e.g., nitrogen or iron chlorosis) that mimic pathogen symptoms.

To improve localization and explainability, multi-task architectures combining disease classification with semantic lesion segmentation have emerged (Chen et al., 2020; Longadge and Nandeshwar, 2024). Nevertheless, existing multi-task frameworks rely on standard empirical feature pyramids (such as FPN or BiFPN) that downsample features isotropically, washing out the delicate structural barriers formed by leaf venation and causing severe spatial aliasing on fine lesion boundaries.

---

## 2. Physics-Informed Neural Networks and Reaction-Diffusion PDEs

Physics-Informed Neural Networks (PINNs), pioneered by Raissi, Perdikaris, and Karniadakis (2019), integrate partial differential equations directly into deep learning formulations, enforcing known physical conservation laws (such as mass, momentum, and energy) during optimization. PINNs have achieved widespread success across computational fluid dynamics, material mechanics, and thermodynamic heat transfer (Karniadakis et al., 2021).

In biological systems, the spatiotemporal evolution of morphogens and biological pathogens is classically modeled by non-linear **reaction-diffusion systems**, originating from Turing's foundational morphogenesis theory (Turing, 1952) and Fisher-KPP wave propagation equations (Fisher, 1937; Kolmogorov et al., 1937):
$$\partial_t \mathbf{U} = \nabla \cdot (\mathbf{D} \nabla \mathbf{U}) + R(\mathbf{U})$$
where $\mathbf{U}(\mathbf{x}, t)$ represents pathogen or chemical concentration, $\mathbf{D}$ is the spatial diffusivity tensor, and $R(\mathbf{U})$ represents non-linear growth and interaction kinetics.

In macro-scale agricultural epidemiology, reaction-diffusion equations have been widely deployed to model regional airborne spore dispersal across geographic landscapes (Skelsey et al., 2005). However, at the micro-scale of individual plant leaves, existing PINN formulations rely almost exclusively on global mesh-free Multilayer Perceptrons (MLPs) optimized via automatic differentiation. These global MLP solvers are computationally intractable for real-time edge computer vision (requiring hundreds of milliseconds to seconds per inference) and cannot process raw 2D pixel grids directly. 

**CropGuard-X bridges this divide** by embedding an explicit, discrete finite-volume reaction-diffusion PDE solver directly within the convolutional multi-scale neck, executing numerical updates on a $40\times 40$ feature lattice in full IEEE FP32 arithmetic while satisfying Courant-Friedrichs-Lewy (CFL) numerical stability.

---

## 3. Concept Bottleneck Models & Zero-Overhead XAI

Deep learning models in high-stakes agricultural and medical domains are frequently criticized as uninterpretable "black boxes" (Rudin, 2019). Post-hoc gradient-based saliency methods, including Grad-CAM (Selvaraju et al., 2017), Grad-CAM++ (Chattopadhay et al., 2018), and LayerCAM (Jiang et al., 2021), are widely utilized in foliar diagnostics to generate visual heatmaps. However, as established by Adebayo et al. (2018), post-hoc saliency methods often fail basic sanity checks, producing visual artifacts that highlight background soil, veins, or arbitrary high-contrast boundaries rather than true pathogen infection fronts. Furthermore, computing backward gradients during inference introduces substantial computational overhead ($+18\text{--}25\text{ ms}$ per image), violating mobile edge latency budgets.

To achieve intrinsic interpretability, Concept Bottleneck Models (CBMs) were formulated by Koh et al. (2020). CBMs first project intermediate representations into human-understandable biophysical concepts ($\mathbf{c} \in \mathbb{R}^k$) before predicting the final class ($\hat{y} = g(\mathbf{c})$). In medical imaging, CBMs have been applied to parameterize tumor margins, vascular invasion, and cellular zonation. 

**CropGuard-X designs the first agricultural Concept Bottleneck Model**, extracting an explicit 12-dimensional biophysical vector ($\mathbf{B}_{\text{total}}$) parameterizing concentric necrotic zonation ($M_{\text{core}}, M_{\text{ring}}, M_{\text{halo}}$) and systemic spatial chlorosis variance ($\sigma_V$) directly from intermediate PDE states. Crucially, by utilizing hardware-native MaxPool operators, CropGuard-X extracts biophysical explanations with **$0.00\text{ ms}$** additional runtime overhead.

---

## 4. Selective Classification and Conformal Prediction in Agriculture

In autonomous agricultural scouting, an incorrect prediction can lead to severe crop loss or wasteful chemical expenditure. Selective classification (or classification with a reject option) enables models to abstain from predicting when uncertainty is high (Geifman and El-Yaniv, 2017, 2019). Conformal prediction frameworks (Vovk et al., 2005; Angelopoulos and Bates, 2021) extend this by producing prediction sets with guaranteed marginal coverage under exchangeability.

However, existing selective classification algorithms operate primarily on:
1. **Softmax Maximum Probability (MSP):** Known to be poorly calibrated and overconfident under out-of-distribution shifts (Hendrycks and Gimpel, 2017; Guo et al., 2017);
2. **Logit Energy Thresholding:** Distinguishes in-distribution from out-of-distribution samples (Liu et al., 2020), but fails to capture structured physical anomalies.

In real-world agricultural scouting under direct solar irradiance, foliar waxy cuticles act as partial specular reflectors. Standard uncertainty metrics misinterpret this optical glare as a high-entropy anomaly, triggering false abstention rates exceeding $20\%$ on healthy leaves. CropGuard-X resolves this dilemma via `ThermoPDEAbstainGate`, which couples predictive Shannon entropy with thermodynamic Helmholtz free-energy divergence ($E_{\text{PDE}}$), filtering specular sunlight artifacts without sacrificing out-of-distribution detection.

---

## 5. Cost-Sensitive Decision Theory & Bayesian Value of Information

Classical statistical decision theory (Berger, 1985; Parmigiani, 2002) dictates that optimal rational actions must minimize expected loss over a domain-specific loss matrix:
$$a^* = \arg\min_{a \in \mathcal{A}} \mathbb{E}_{d \sim P(d|\mathbf{x})}[L(d, a)]$$
In agricultural expert systems, decision theory has historically been applied through rule-based lookup tables (Batchelor et al., 1989). Howard's Value of Information (VOI) theory (Howard, 1966) formalizes the economic threshold for acquiring additional diagnostic data: an observation should be gathered if and only if the Expected Value of Sample Information (EVSI) exceeds the cost of acquisition $c(q)$.

In active medical symptom-checkers and conversational diagnostics (Krause and Guestrin, 2007; Ling et al., 2004), query selection policies are routinely evaluated using synthetic patient populations generated from the model's own Bayesian network ($P_{\text{Generator}} \equiv P_{\text{Model}}$). As proved in our work, this circular evaluation introduces severe **circular optimism bias** ($>26\%$), dramatically underestimating realized agronomic risk under real-world microclimate shifts. CropGuard-X introduces the first **de-circularized evaluation protocol**, testing active inquiry against an external holdout generator ($P_G \ne P_M$) coupled with a shared environmental latent confounder ($Z_{\text{humid}} \sim \text{Bernoulli}(0.45)$).
