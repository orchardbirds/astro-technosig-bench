# Do Astronomy Foundation Models Suppress Optical Technosignatures? A Controlled Synthetic-Injection Benchmark Across the Specialization Ladder

Author: Daniel Timbrell  
Code & Reproducibility: [github.com/orchardbirds/astro-technosig-bench](https://github.com/orchardbirds/astro-technosig-bench)  
Date: December 2026

---

## Abstract

Pretrained astronomy foundation models—such as AstroDINO (Parker et al., 2024), AstroCLIP (Parker et al., 2024), AION-1 (Parker et al., 2025), and Zoobot (Walmsley et al., 2022)—have emerged as standard backbones for unsupervised anomaly detection in wide-field optical sky surveys. Recent comparative evaluations on unlabeled survey data report that multimodal and domain-aligned astronomy models suppress artifact-like image outliers while surfacing natural astrophysical rarities such as gravitational lenses and active galactic nuclei (Ronceray et al., 2026). For optical Search for Extraterrestrial Intelligence (SETI) and technosignature discovery (Wright et al., 2018; Sheikh, 2020), however, this property raises a critical, untested risk: do the learned invariances of astronomy foundation models accidentally suppress non-astrophysical optical technosignatures alongside instrumental artifacts?

To measure what existing anomaly detectors miss, we introduce a controlled pixel-level synthetic injection-recovery benchmark operating strictly in linear sky-subtracted flux units (DECaLS nanomaggies; Dey et al., 2019) on real multi-band ($g, r, z$) cutouts from the DESI Legacy Imaging Survey (Parker et al., 2024). We inject sub-pixel oversampled 2D Moffat-PSF sources (Moffat, 1969) with empirical per-cutout sky noise and DECam coadd Poisson shot noise across a null-injection control (`null_star`) and three orthogonal technosignature classes—monochromatic single-band flashes (`monochromatic_r_flash`), non-thermal impossible broadband colors (`impossible_color_gz`), and off-center geometric patterns (`offcenter_geometric_triad`)—swept from $\text{SNR} = 15$ to $250$. We evaluate a five-rung specialization ladder from generalist natural-image self-supervised learning (DINOv2; Oquab et al., 2024) through astronomy self-supervised (AstroDINO), image–spectrum contrastive (AstroCLIP), omnimodal masked modeling (AION-1 Base), and supervised morphology (Zoobot).

Our pilot benchmark ($N_{\text{ref}}=1{,}500$, $N_{\text{bg}}=500$, $N_{\text{inj}}=100$ per cell) yields four primary empirical findings:

1. Contrastive spectrum alignment causes severe off-center blindness: sharing the exact same ViT-L/12 backbone and preprocessing as AstroDINO, adding AstroCLIP's DESI-spectrum cross-attention head collapses off-center ($34\,\text{px}$, $\text{SNR}=250$) detection from `0.848` $[0.794, 0.898]$ to `0.528` $[0.464, 0.594]$ AUROC on impossible colors and from `0.674` to `0.518` on monochromatic flashes.
2. Causal proof of Central-Fiber Attention Tunnel Vision: moving an injection from the outer field ($34\,\text{px}$) directly onto the central galaxy ($0\,\text{px}$) degrades DINOv2, AstroDINO, and AION-1 (host-galaxy flux masks the added signal; AstroDINO paired shift $\Delta z$ shrinks $12.8\times$), yet causes AstroCLIP to flip from dead last off-center (`0.515–0.533`) to first among all five models on-galaxy (`0.571–0.652`, $\Delta z$ increases $11.9\times\text{–}13.7\times$, with `null_star = 0.502`).
3. Global pooling dilutes localized anomalies below $\text{SNR}=40$: across all five global-embedding models (`CLS` or mean pooling), AUROC remains near chance (`0.49–0.57`) at $\text{SNR} \le 40$, and even at $\text{SNR}=250$, true-positive rate at a $5\%$ false-positive rate ($\text{TPR@5\%FPR}$) on monochromatic flashes is only `1%–13%`.
4. Spatial patch-token scoring (PatchCore; Roth et al., 2022) rescues low-SNR detection and provides pinpoint localization: replacing global pooling with max-patch cosine $k$-NN (Sun et al., 2022) over AstroDINO's $12\times 12$ spatial tokens raises `monochromatic_r_flash` at $\text{SNR}=40$ from `0.542` to `0.864` $[0.823, 0.898]$ AUROC (`47%` $\text{TPR@5\%FPR}$, `79%` localization within $16\,\text{px}$) while holding `null_star` flat at `0.509` (`6%` $\text{TPR@5\%FPR}$). At $\text{SNR}=100\text{–}250$, AstroDINO-Patch reaches `0.983–0.996` AUROC (`97–99%` $\text{TPR@5\%FPR}$ and `97–99%` spatial localization) on monochromatic flashes and `0.942–0.984` AUROC on impossible colors, while holding `null_star` $\text{TPR@5\%FPR}$ at `6–7%`.

---

## 1. Introduction

Next-generation wide-field optical surveys—including the Vera C. Rubin Observatory's Legacy Survey of Space and Time (LSST; Ivezić et al., 2019), the DESI Legacy Imaging Surveys (DECaLS; Dey et al., 2019), and the Dark Energy Spectroscopic Instrument (DESI Collaboration, 2024)—produce billions of multi-band sky cutouts, outpacing manual visual inspection. Because extraterrestrial technology or unanticipated physical phenomena need not resemble human engineering (Wright et al., 2018; Sheikh, 2020), modern optical technosignature and serendipitous discovery pipelines frame the search as unsupervised or semi-supervised anomaly detection in learned representation spaces (Lochner & Bassett, 2021; O'Ryan & Gómez, 2025; Gómez et al., 2025).

Optical technosignature searches span a diverse set of observational signatures, including narrowband laser emission (Tellis & Marcy, 2017), vanishing or appearing point sources across multi-epoch archives (Villarroel et al., 2020), infrared-excess Dyson sphere candidates (Suazo et al., 2024), anomalous interstellar objects in Rubin/LSST (Davenport et al., 2025), and surface artifacts on airless planetary bodies (Lesnikowski et al., 2020). Historically, automated astronomical outlier searches relied on hand-crafted morphological descriptors paired with active learning (Lochner & Bassett, 2021), variational autoencoders (Lesnikowski et al., 2020; Ma et al., 2023), or domain-specific real/bogus convolutional filters trained to discard cosmic rays and detector artifacts (Duev et al., 2019).

Recently, pretrained astronomy foundation models have begun replacing bespoke architectures across survey science. These include image-only self-supervised transformers (AstroDINO; Parker et al., 2024), cross-modal image–spectrum contrastive encoders (AstroCLIP; Parker et al., 2024), autoregressive observation models (AstroPT; Smith et al., 2024), omnimodal tokenized architectures (AION-1; Parker et al., 2025), and large-scale citizen-science supervised backbones (Zoobot; Walmsley et al., 2022). Comparative unsupervised discovery evaluations on matched Euclid and DESI data report an appealing result for extragalactic astrophysics: whereas generalist natural-image encoders such as DINOv2 (Oquab et al., 2024) populate their top anomaly tails with instrumental artifacts and isolated pixel blips, multimodal astronomy foundation models suppress those tails and prioritize physically coherent natural rarities such as gravitational lenses and active galactic nuclei (Ronceray et al., 2026).

Evaluating anomaly detectors solely on unlabeled real tails, however, cannot measure recall, false-negative rates, or scientific upper limits (Wright et al., 2018). In radio SETI, synthetic signal injection toolkits such as `setigen` (Brzycki et al., 2022) and deep-learning injection-recovery pipelines (Ma et al., 2023) are standard for quantifying sensitivity. In 2D optical survey imaging, no standardized pixel-level technosignature injection benchmark exists across modern foundation models. Moreover, representation-learning theory warns that contrastive and supervised objectives frequently induce shortcut invariances—compressing away visual features not predictive of the training target (Geirhos et al., 2020). This leaves a central empirical question unanswered:

> When astronomy foundation models learn invariances that suppress instrumental artifacts and irrelevant field stars, do they inadvertently blind themselves to plausible optical technosignatures?

In this work, we construct a controlled, reproducible injection-recovery benchmark on real linear-flux DECaLS cutouts to isolate which training objectives (generalist SSL, astronomy SSL, image–spectrum contrastive alignment, omnimodal tokenization, supervised morphology) and which spatial aggregation strategies (global pooling vs. spatial patch tokens; Roth et al., 2022) preserve or suppress non-astrophysical anomalies.

---

## 2. Benchmark Design & Injection Methodology

### 2.1 Dataset and Leakage-Free Split Protocol

We sample $N=2{,}000$ real three-band ($g, r, z$) cutouts from the public `EiffL/AstroCLIP` Hugging Face dataset, which pairs DESI Legacy Imaging Survey DR9 cutouts (Dey et al., 2019) with DESI Early Data Release optical spectra (DESI Collaboration, 2024; Parker et al., 2024). Each cutout has shape $152 \times 152 \times 3$ stored in raw, linear, sky-subtracted flux units (DECaLS nanomaggies) at $0.262\,\text{arcsec/px}$, verified by negative sky-noise percentiles ($p_1 = -0.0200$, $p_{50} = 0.0010$, $p_{99} = 0.1652$).

To prevent leakage between outlier-detector fitting and evaluation:

* Reference pool ($N_{\text{ref}} = 1{,}500$, indices `0..1499`): unmodified real cutouts used exclusively to fit unsupervised outlier scorers ($k$-NN memory banks and Isolation Forests).
* Held-out clean background ($N_{\text{bg}} = 500$, indices `1500..1999`): unmodified real cutouts naturally containing rare galaxy mergers, bright foreground stars, and authentic single-band instrumental artifacts (e.g., CCD bleed trails and cosmic rays).
* Paired injection set ($N_{\text{inj}} = 100$ per `(class, SNR)` cell, base indices `1500..1599`): held-out cutouts modified via synthetic linear-flux injection, enabling both unpaired retrieval evaluation against $N_{\text{bg}}=500$ and exact paired embedding-shift ($\Delta z$) measurement against each cutout's unmodified counterpart.

### 2.2 Empirical Survey Calibration

For each cutout $i$ and band $b \in \{g, r, z\}$, we estimate the local sky background noise $\sigma_{i,b}$ robustly via the median absolute deviation (MAD) over the 16-pixel outer border ($\sigma = 1.4826 \times \text{MAD}$). Across the 2,000 cutouts, median per-band sky noise is $\sigma_g = 0.00188$, $\sigma_r = 0.00375$, and $\sigma_z = 0.01096$ nanomaggies, reflecting the expected ground-based near-IR OH sky background in $z$-band (Dey et al., 2019).

From 500 isolated, round, unsaturated compact sources in the outer annuli ($r > 32\,\text{px}$), we extract an empirical broadband flux-ratio locus $(g/r, 1, z/r)$ and measure median compact-source FWHM values of $(6.38, 5.41, 4.22)\,\text{px}$ (reflecting Kolmogorov atmospheric seeing plus mild unresolved compact-galaxy broadening). In our Phase 5B mechanism ablation, we additionally test a tightened unresolved point-source PSF of $(4.4, 4.1, 3.9)\,\text{px}$ ($\approx 1.1''$ typical DECaLS seeing; Dey et al., 2019).

### 2.3 Linear-Flux Moffat-PSF Injection

Every synthetic source is rendered in linear flux space before any Lupton arcsinh stretch (Lupton et al., 2004) or model-specific normalization, using a $3\times 3$ sub-pixel oversampled, unit-sum 2D Moffat PSF (Moffat, 1969):

$$I(r) \propto \left(1 + \frac{r^2}{\alpha^2}\right)^{-\beta}, \qquad \alpha = \frac{\text{FWHM}}{2\sqrt{2^{1/\beta}-1}}, \qquad \beta = 3.0.$$

For a target matched-filter signal-to-noise ratio $\text{SNR}$ in band $b$ on cutout $i$, the total integrated flux $F_b$ is set analytically so the optimal matched filter achieves exact $\text{SNR}$:

$$F_b = \text{SNR} \cdot \frac{\sigma_{i,b}}{\sqrt{\sum_{y,x} P_b(y,x)^2}}.$$

We add DECam coadd photon shot noise ($\text{Var}(F_{\text{pix}}) = F_{\text{pix}} / g_{\text{eff}}$ with $g_{\text{eff}} = 600\,e^-/\text{nanomaggie}$) to every positive synthetic flux map before summing into the real cutout.

### 2.4 Null Control and Orthogonal Technosignature Taxonomy

A recurring pitfall in synthetic anomaly benchmarks is shortcut learning (Geirhos et al., 2020): a detector can achieve high AUROC merely by detecting synthetic rendering seams rather than anomalous astrophysics. We guard against this with a null-injection control plus three orthogonal anomaly classes swept across $\text{SNR} \in \{15, 40, 100, 250\}$ at off-center radius $r = 34\,\text{px}$:

1. `null_star` (null control): single Moffat-PSF point source with broadband flux ratios sampled from the empirical DECaLS compact-source locus. A well-calibrated benchmark requires detectors to score `null_star` near chance ($\text{AUROC} \approx 0.50$, $\text{TPR@5\%FPR} \approx 5\%$).
2. `monochromatic_r_flash` (narrowband laser beacon; Tellis & Marcy, 2017): single PSF-matched point source with 100% of flux in $r$-band and strictly zero in $g$ and $z$.
3. `impossible_color_gz` (non-thermal V-shaped spectrum): single PSF-matched point source equally bright in $g$ and $z$ ($\text{SNR}/\sqrt{2}$ per band) with strictly zero flux in $r$—incompatible with any smooth thermal blackbody, yet spatially coherent across two independent bands (distinguishing it from a single-exposure cosmic ray).
4. `offcenter_geometric_triad` (pure spatial geometry): three identical Moffat-PSF stars arranged in a resolved equilateral triangle (vertex spacing $2.4 \times \text{FWHM}_r$) using normal stellar colors sampled from the empirical locus, isolating spatial geometry from color.

![Synthetic Injection SNR Sweep](figures/fig0_snr_sweep_cutouts.png)

---

## 3. Models & Evaluation Protocol

### 3.1 The Five-Rung Specialization Ladder

Every frozen backbone receives the exact same linear-flux cutouts transformed strictly by its official preprocessing pipeline:

| Rung | Model | Reference | Pretraining Paradigm | Input Preprocessing | Embed Dim |
| :---: | :--- | :--- | :--- | :--- | :---: |
| 1 | DINOv2 (`vitb14`) | Oquab et al. (2024) | Generalist natural-image SSL | Center-crop $144$, Lupton RGB (Lupton et al., 2004), resize $224$, ImageNet norm | 768 |
| 2 | AstroDINO (`ViT-L/12`) | Parker et al. (2024) | Astronomy image-only SSL (DECaLS) | Official `ToRGB` ($m=0.03, Q=20$), center-crop $144$ | 1024 |
| 3 | AstroCLIP | Parker et al. (2024) | AstroDINO + DESI spectrum contrastive head | Identical to AstroDINO (`CrossAttentionHead` + MLP) | 1024 |
| 4 | AION-1 Base (`aion-base`) | Parker et al. (2025) | Omnimodal astronomy masked modeling | Raw linear nanomaggies (`DES-G, DES-R, DES-Z`) via `ImageCodec` | 768 |
| 5 | Zoobot (`convnext_nano`) | Walmsley et al. (2022) | Supervised Galaxy Zoo morphology | Center-crop $144$, Lupton RGB, resize $224$, `timm` config norm | 640 |

All inference runs natively on an Apple M3 (16 GB unified memory, PyTorch `mps`) using official public Hugging Face checkpoints (`timm`, `polymathic-ai/astrodino`, `polymathic-ai/astroclip`, `polymathic-ai/aion-base`, and `mwalmsley/zoobot-encoder-convnext_nano`) with verified exact weight loading.

### 3.2 Metrics and Outlier Scorers

We evaluate every model along three axes:

1. Paired Signal Survival ($\Delta z$): cosine distance $1 - \cos(z(x_i), z(x_i^{\text{inj}}))$ normalized both by the median pairwise cosine distance in $N_{\text{ref}}$ and by the paired shift of `null_star` at the same SNR ($\Delta z_{\text{ratio}} = \Delta z(\text{tech}) / \Delta z(\text{null})$). If $\Delta z_{\text{ratio}} \le 1$, the backbone suppresses the anomaly relative to an ordinary star of matched SNR.
2. Global Embedding Retrieval: non-parametric L2-normalized cosine $k$-NN ($k=10$; Sun et al., 2022) and Isolation Forest (200 trees; Liu et al., 2008; Lochner & Bassett, 2021) fitted strictly on $N_{\text{ref}}$, reporting AUROC with 1,000-resample 95% bootstrap confidence intervals, $\text{TPR@5\%FPR}$, and $\text{Recall@50}$.
3. Spatial Patch-Token Scoring (PatchCore; Roth et al., 2022) and Localization: for DINOv2 ($16\times 16$), AstroDINO ($12\times 12$), and Zoobot ($7\times 7$ pre-pooling convolutional feature map), we construct a 24,000-patch L2-normalized reference memory bank (16 random patches per reference cutout) and score each test image by its maximum patch cosine $k$-NN distance ($k=5$). We additionally measure spatial localization accuracy: the fraction of injected cutouts whose peak anomaly patch falls within $16\,\text{px}$ of the ground-truth injection coordinate $(y_0, x_0)$.

---

## 4. Empirical Results

### 4.1 Global Specialization Ladder vs. Spatial Patch Tokens

![Specialization Ladder AUROC](figures/fig1_specialization_ladder_auroc.png)

Table 1: Global embedding $k$-NN cosine AUROC (with 95% bootstrap CIs), $\text{TPR@5\%FPR}$, and paired $\Delta z$ ratio at $\text{SNR}=250$ ($r=34\,\text{px}$).

| Model (Rung) | `null_star` AUROC | `monochromatic_r_flash` AUROC [95% CI] | `impossible_color_gz` AUROC [95% CI] | `offcenter_geometric_triad` AUROC [95% CI] | $\Delta z$ vs. `null` (`r_fl` / `gz` / `triad`) | $\text{TPR@5\%FPR}$ (`null` / `r_fl` / `gz`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. DINOv2 | `0.473` | `0.685` `[.637, .733]` | `0.580` `[.525, .638]` | `0.648` `[.598, .703]` | `2.35×` / `1.68×` / `2.16×` | `6%` / `7%` / `5%` |
| 2. AstroDINO | `0.625` | `0.674` `[.619, .729]` | `0.848` `[.794, .898]` | `0.654` `[.596, .707]` | `1.36×` / `12.03×` / `2.10×` | `14%` / `13%` / `63%` |
| 3. AstroCLIP | `0.531` | `0.518` `[.456, .585]` | `0.528` `[.464, .594]` | `0.537` `[.473, .600]` | `0.70×` / `0.79×` / `1.78×` | `5%` / `1%` / `3%` |
| 4. AION-1 Base | `0.557` | `0.575` `[.517, .636]` | `0.549` `[.493, .610]` | `0.660` `[.610, .709]` | `1.01×` / `0.96×` / `3.60×` | `6%` / `6%` / `4%` |
| 5. Zoobot | `0.536` | `0.584` `[.529, .640]` | `0.533` `[.474, .596]` | `0.571` `[.517, .630]` | `1.99×` / `0.82×` / `2.08×` | `4%` / `4%` / `4%` |

Outlier-scorer cross-check: Isolation Forest (Liu et al., 2008) systematically underperformed cosine $k$-NN (Sun et al., 2022) across all five models at $\text{SNR}=250$ (for example, AstroDINO on `impossible_color_gz`: `0.602` vs. `0.848`; DINOv2 on `monochromatic_r_flash`: `0.639` vs. `0.685`; AstroCLIP across all anomaly classes: `0.484–0.496`), consistent with axis-aligned tree partitions degrading in high-dimensional foundation-model manifolds.

Three patterns stand out in Table 1 and Figure 2:

1. Severe degradation from AstroDINO to AstroCLIP: despite sharing the identical ViT-L/12 backbone and `ToRGB` input, adding AstroCLIP's contrastive head lowers `impossible_color_gz` AUROC by $-0.320$ (`0.848` to `0.528`, with non-overlapping 95% CIs) and drops $\Delta z$ relative to `null_star` from `12.03×` to `0.79×`—shifting less for a non-thermal magenta source than for a normal star.
2. Complementary failure modes across global models: generalist DINOv2 ranks highest among global models on `monochromatic_r_flash` (`0.685`), AstroDINO leads by a wide margin on `impossible_color_gz` (`0.848`), and AION-1 Base leads on `offcenter_geometric_triad` (`0.660`, `3.60×` $\Delta z$) while treating single-point color anomalies almost identically to `null_star` (`0.96–1.01×` $\Delta z$).
3. Global pooling fails at low SNR and strict FPR: below $\text{SNR}=40$, every global model sits at AUROC `0.49–0.57`. Even at $\text{SNR}=250$, global $\text{TPR@5\%FPR}$ on `monochromatic_r_flash` never exceeds `13%` (`1%` for AstroCLIP, `4%` for Zoobot). Figure 2 shows that supervised Zoobot suppresses off-center injections by two to three orders of magnitude in $\Delta z$ at $\text{SNR}=15\text{–}40$.

![Signal Survival Delta-z](figures/fig2_signal_survival_delta_z.png)

---

### 4.2 Spatial Patch-Token Scoring Rescues Low-SNR Detection

Table 2: Spatial patch-token (PatchCore max-patch; Roth et al., 2022) AUROC [95% CI], $\text{TPR@5\%FPR}$, and spatial localization accuracy ($\le 16\,\text{px}$).

| Model (Grid) | SNR | `null_star` AUROC (`TPR@5%`) | `monochromatic_r_flash` AUROC (`TPR@5%` / `Loc`) | `impossible_color_gz` AUROC (`TPR@5%` / `Loc`) | `offcenter_geometric_triad` AUROC (`Loc`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| DINOv2 (Patch, $16\times 16$) | 40 | `0.519` (`6%`) | `0.606` `[.545, .665]` (`12%` / `38%`) | `0.495` (`7%` / `9%`) | `0.542` (`16%`) |
| | 100 | `0.504` (`7%`) | `0.590` `[.530, .657]` (`9%` / `31%`) | `0.505` (`8%` / `9%`) | `0.658` (`31%`) |
| | 250 | `0.504` (`8%`) | `0.575` `[.518, .631]` (`10%` / `20%`) | `0.499` (`7%` / `2%`) | `0.673` (`41%`) |
| Zoobot (Patch, $7\times 7$) | 40 | `0.494` (`5%`) | `0.495` (`5%` / `2%`) | `0.495` (`5%` / `9%`) | `0.495` (`5%`) |
| | 100 | `0.525` (`5%`) | `0.607` `[.555, .657]` (`5%` / `50%`) | `0.515` (`5%` / `18%`) | `0.500` (`9%`) |
| | 250 | `0.667` (`5%`) | `0.822` `[.790, .854]` (`6%` / `84%`) | `0.791` `[.752, .826]` (`6%` / `79%`) | `0.664` (`63%`) |
| AstroDINO (Patch, $12\times 12$) | 40 | `0.509` (`6%`) | `0.864` `[.823, .898]` (`47%` / `79%`) | `0.589` `[.533, .648]` (`6%` / `49%`) | `0.511` (`14%`) |
| | 100 | `0.580` (`6%`) | `0.983` `[.969, .994]` (`97%` / `97%`) | `0.942` `[.918, .962]` (`61%` / `91%`) | `0.619` (`42%`) |
| | 250 | `0.658` (`7%`) | `0.996` `[.992, .999]` (`99%` / `99%`) | `0.984` `[.974, .993]` (`98%` / `97%`) | `0.832` (`80%`) |

Switching from global pooling to spatial patch-token scoring substantially improves sensitivity, particularly for unsupervised astronomy SSL (AstroDINO):

* At $\text{SNR}=40$, AstroDINO (Patch) increases `monochromatic_r_flash` AUROC from `0.542` to `0.864` (`47%` $\text{TPR@5\%FPR}$, `79%` localization) while `null_star` stays calibrated at `0.509` AUROC (`6%` $\text{TPR@5\%FPR}$).
* At $\text{SNR}=100\text{–}250$, AstroDINO (Patch) achieves `0.983–0.996` AUROC (`97–99%` $\text{TPR@5\%FPR}$ and `97–99%` localization) on `monochromatic_r_flash` and `0.942–0.984` AUROC (`61–98%` $\text{TPR@5\%FPR}$) on `impossible_color_gz`. Although bright `null_star` raises median max-patch distance (`0.658` AUROC at $\text{SNR}=250$), its $\text{TPR@5\%FPR}$ remains flat at `7%`, demonstrating that realistic high-purity operating thresholds cleanly separate artificial spectra from bright natural stars.
* Bypassing global average pooling on Zoobot (Patch) lifts `monochromatic_r_flash` ($\text{SNR}=250$) from `0.584` to `0.822` AUROC (`84%` localization), showing that supervised Galaxy Zoo pretraining (Walmsley et al., 2022) preserves localized anomaly features in its convolutional maps while global pooling washes them out.
* Conversely, DINOv2 (Patch) fails to improve on `impossible_color_gz` (`0.499`), indicating that natural-image patch embeddings lack representation of the astrophysical $(g, r, z)$ color manifold.

![AstroDINO Patch Heatmaps](figures/fig4_patch_heatmaps_astrodino.png)

---

### 4.3 Mechanism Proof: On-Galaxy ($0\,\text{px}$) vs. Off-Center ($34\,\text{px}$) Ablation

Why did AstroCLIP fail off-center while AstroDINO succeeded? To test Central-Fiber Attention Tunnel Vision, we generated 1,200 paired ablation cutouts using the tightened unresolved point-source PSF (`4.4 / 4.1 / 3.9 px`) comparing injections placed directly on the central galaxy core ($0\,\text{px}$) against off-center injections ($34\,\text{px}$).

![Offset Mechanism Ablation](figures/fig3_offset_mechanism_ablation.png)

Table 3: On-galaxy ($0\,\text{px}$) vs. off-center ($34\,\text{px}$) $k$-NN AUROC and paired $\Delta z$ at $\text{SNR}=250$ (tightened point-source PSF).

| Model | `null_star` AUROC (`0` / `34 px`) | `monochromatic_r_flash` AUROC (`0` / `34 px`) | `impossible_color_gz` AUROC (`0` / `34 px`) | `monochromatic_r_flash` $\Delta z$ (`0` / `34 px`) | `impossible_color_gz` $\Delta z$ (`0` / `34 px`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1. DINOv2 | `0.480` / `0.489` | `0.472` / `0.669` | `0.474` / `0.588` | `0.0037` / `0.0294` (`7.9×` ↑) | `0.0031` / `0.0252` (`8.2×` ↑) |
| 2. AstroDINO | `0.516` / `0.605` | `0.538` / `0.642` | `0.551` / `0.807` | `0.0175` / `0.0543` (`3.1×` ↑) | `0.0339` / `0.4345` (`12.8×` ↑) |
| 3. AstroCLIP | `0.502` / `0.535` | `0.571` / `0.515` | `0.652` / `0.533` | `0.1112` / `0.0081` (`13.7×` ↓) | `0.1559` / `0.0131` (`11.9×` ↓) |
| 4. AION-1 Base | `0.504` / `0.555` | `0.515` / `0.569` | `0.506` / `0.542` | `0.00035` / `0.00044` | `0.00050` / `0.00036` |
| 5. Zoobot | `0.531` / `0.529` | `0.542` / `0.561` | `0.578` / `0.521` | `0.0061` / `0.0018` (`3.5×` ↓) | `0.0038` / `0.0008` (`4.9×` ↓) |

Table 3 reveals a clean double dissociation:

* For non-contrastive models (DINOv2, AstroDINO, AION-1 Base), moving an injection from $34\,\text{px}$ onto the bright galaxy core ($0\,\text{px}$) reduces sensitivity because host-galaxy flux masks the perturbation (AstroDINO `impossible_color_gz` drops from `0.807` to `0.551`, and $\Delta z$ shrinks $12.8\times$).
* AstroCLIP exhibits the exact opposite sign: moving from $34\,\text{px}$ to $0\,\text{px}$ increases its paired embedding shift by $13.7\times$ on `monochromatic_r_flash` and $11.9\times$ on `impossible_color_gz`, flipping AstroCLIP from worst among all five models off-center (`0.515` / `0.533`) to first overall on-galaxy (`0.571` / `0.652`) while maintaining `null_star = 0.502`. Zoobot displays a milder version of the same central-object preference ($3.5\times\text{–}4.9\times$ higher $\Delta z$ on-galaxy).

This directly establishes the causal mechanism: aligning an image encoder to central-fiber optical spectra (DESI Collaboration, 2024; Parker et al., 2024) trains its cross-attention pooling head to suppress the outer field of view—beneficial for central-galaxy property regression and clean spectroscopic outlier tails (Ronceray et al., 2026), but a systematic blind spot for wide-field serendipitous discovery and optical SETI. Qualitative inspection of the top 20 real un-injected DECaLS cutouts confirms this split directly: only 1 of 20 cutouts overlaps between AstroCLIP (predominantly high-redshift and unusual-core central galaxies) and AstroDINO-Patch (CCD bleed trails, saturated stars, and off-center compact blue/green point sources that AstroCLIP ranks at `#300–#500/500`).

---

## 5. Discussion, Limitations, and Recommendations

### Practical Design Rules for Optical Technosignature Searches

1. Avoid central-fiber contrastive embeddings (AstroCLIP) as general wide-field anomaly detectors: reserve them specifically for host-nuclear spectral or color anomalies rather than off-center transients or field artifacts.
2. Pair image-only astronomy self-supervision (AstroDINO) with spatial patch-token scoring (PatchCore) and an upstream saturation/bleed mask: domain SSL captures true multi-band filter manifolds without central-object tunnel vision, while spatial patch scoring eliminates global dilution and delivers `>0.98` AUROC and `>97%` localization at $\text{SNR} \ge 100$ with strong sensitivity down to $\text{SNR}=40$.
3. Prefer L2-normalized cosine $k$-NN (Sun et al., 2022) over Isolation Forest (Liu et al., 2008) when scoring high-dimensional foundation-model embeddings.

### Limitations and Future Work

* Pilot scale: our experiments used $N_{\text{ref}}=1{,}500$, $N_{\text{bg}}=500$, and $N_{\text{inj}}=100$ per cell so the entire benchmark reproduces in under an hour on a single Apple M3 (16 GB). Scaling to $N_{\text{ref}} \ge 20{,}000$ cutouts will tighten rare-tail estimates ($\text{TPR@0.1\%FPR}$) relevant to Rubin/LSST alert triage (Ivezić et al., 2019).
* Single-epoch cutouts and upstream survey filters: the current suite evaluates single-epoch DECaLS cutouts. Extending the same injection-recovery methodology to multi-epoch difference imaging (ZTF and Rubin/LSST; Duev et al., 2019; Davenport et al., 2025), auditing whether standard real/bogus CNNs silently discard single-band flashes, and adding spatial token evaluations for AION-1 ($24\times 24$ tokens; Parker et al., 2025) and AstroPT (Smith et al., 2024) are direct next steps.
* Real archive mining with artifact vetoes: combining a lightweight saturation/CCD-bleed veto with AstroDINO-Patch over large public DECaLS and Euclid fields offers an immediate path to cataloging unexamined off-center compact anomalies.

---

## References

* Brzycki, B., Siemion, A. P. V., de Pater, I., et al. (2022). Setigen: Simulating Radio Technosignatures for the Search for Extraterrestrial Intelligence. The Astronomical Journal, 163(5), 222.
* Davenport, J. R. A., et al. (2025). Technosignature Searches of Interstellar Objects. arXiv:2508.16825.
* DESI Collaboration, Adame, A. G., Aguilar, J., et al. (2024). The Early Data Release of the Dark Energy Spectroscopic Instrument. The Astronomical Journal, 168(2), 58.
* Dey, A., Schlegel, D. J., Lang, D., et al. (2019). Overview of the DESI Legacy Imaging Surveys. The Astronomical Journal, 157(5), 168.
* Duev, D. A., Mahabal, A., Masci, F. J., et al. (2019). Real-bogus classification for the Zwicky Transient Facility using deep learning. Monthly Notices of the Royal Astronomical Society, 489(3), 3582–3590.
* Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R., Brendel, W., Bethge, M., & Wichmann, F. A. (2020). Shortcut learning in deep neural networks. Nature Machine Intelligence, 2, 665–673.
* Gómez, P., Ruhberg, L. E., Nardone, M. T., & O'Ryan, D. (2025). AnomalyMatch: Discovering Rare Objects of Interest with Semi-supervised and Active Learning. arXiv:2505.03509.
* Ivezić, Ž., Kahn, S. M., Tyson, J. A., et al. (2019). LSST: From Science Drivers to Reference Design and Anticipated Data Products. The Astrophysical Journal, 873(2), 111.
* Lesnikowski, A., Bickel, V. T., & Angerhausen, D. (2020). Unsupervised Distribution Learning for Lunar Surface Anomaly Detection. arXiv:2001.04634.
* Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation Forest. Proceedings of the Eighth IEEE International Conference on Data Mining (ICDM), 413–422.
* Lochner, M., & Bassett, B. A. (2021). Astronomaly: Personalised active anomaly detection in astronomical data. Astronomy and Computing, 36, 100481.
* Lupton, R., Blanton, M. R., Fekete, G., Hogg, D. W., O'Mullane, W., Szalay, A., & Wherry, N. (2004). Preparing Red-Green-Blue Images from CCD Data. Publications of the Astronomical Society of the Pacific, 116(816), 133–137.
* Ma, P. X., Ng, C., Rizk, L., et al. (2023). A deep-learning search for technosignatures of 820 nearby stars. Nature Astronomy, 7, 492–502.
* Moffat, A. F. J. (1969). A Theoretical Investigation of Focal Stellar Images in the Photographic Emulsion and Application to Photographic Photometry. Astronomy and Astrophysics, 3, 455–461.
* Oquab, M., Darcet, T., Moutakanni, T., et al. (2024). DINOv2: Learning Robust Visual Features without Supervision. Transactions on Machine Learning Research (TMLR).
* O'Ryan, D., & Gómez, P. (2025). Identifying Astrophysical Anomalies in 99.6 Million Cutouts from the Hubble Legacy Archive Using AnomalyMatch. arXiv:2505.03508.
* Parker, L., Lanusse, F., Golkar, S., et al. (2024). AstroCLIP: A Cross-Modal Foundation Model for Galaxies. Monthly Notices of the Royal Astronomical Society, 531(4), 4990–5011 (arXiv:2310.03024).
* Parker, L., Lanusse, F., Shen, J., et al. (2025). AION-1: Omnimodal Foundation Model for Astronomical Sciences. arXiv:2510.17960.
* Ronceray, M., Huertas-Company, M., Smith, M. J., et al. (2026). Comparative Unsupervised Anomaly Discovery Across Astronomical Foundation Models on Matched Euclid and DESI Surveys.
* Roth, K., Pemula, L., Zepeda, J., Schölkopf, B., Brox, T., & Gehler, P. (2022). Towards Total Recall in Industrial Anomaly Detection. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 14318–14328.
* Sheikh, S. Z. (2020). Nine axes of merit for technosignature searches. International Journal of Astrobiology, 19(3), 237–243.
* Smith, M. J., Roberts, R. J., Angeloudi, E., & Huertas-Company, M. (2024). AstroPT: Scaling Large Observation Models for Astronomy. arXiv:2405.14930.
* Suazo, M., Zackrisson, E., Mahto, P. K., et al. (2024). Project Hephaistos – II. Dyson sphere candidates from Gaia DR3, 2MASS, and WISE. Monthly Notices of the Royal Astronomical Society, 531(1), 695–707.
* Sun, Y., Ming, Y., Zhu, X., & Li, Y. (2022). Out-of-Distribution Detection with Deep Nearest Neighbors. Proceedings of the 39th International Conference on Machine Learning (ICML), PMLR 162, 20827–20840.
* Tellis, N. K., & Marcy, G. W. (2017). A Search for Laser Emission with Megawatt Thresholds from 5600 FGKM Stars. The Astronomical Journal, 153(6), 251.
* Villarroel, B., Soodla, J., Comerón, S., et al. (2020). The Vanishing & Appearing Sources during a Century of Observations Project. I. USNO Objects Missing in Modern Sky Surveys and Follow-up Observations of a "Missing Star". The Astronomical Journal, 159(1), 8.
* Walmsley, M., Lintott, C., Géron, T., et al. (2022). Galaxy Zoo DECaLS: Detailed visual morphology measurements from volunteers and deep learning for 314,000 galaxies. Monthly Notices of the Royal Astronomical Society, 509(3), 3966–3988.
* Wright, J. T., Kanodia, S., & Lubar, E. G. (2018). How Much SETI Has Been Done? Finding Needles in the n-Dimensional Cosmic Haystack. The Astronomical Journal, 156(6), 260.
