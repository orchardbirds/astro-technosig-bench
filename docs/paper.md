# Do Astronomy Foundation Models Suppress Optical Technosignatures? A Controlled Synthetic-Injection Benchmark Across the Specialization Ladder

**Author:** Daniel Timbrell  
**Code & Reproducibility:** [github.com/orchardbirds/astro-technosig-bench](https://github.com/orchardbirds/astro-technosig-bench)  
**Date:** December 2026

---

## Abstract

Pretrained astronomy foundation models—such as **AstroDINO**, **AstroCLIP**, **AION-1**, and **Zoobot**—have emerged as powerful engines for unsupervised anomaly detection in petabyte-scale optical sky surveys. Recent comparative evaluations on unlabeled survey data report that multimodal and domain-aligned astronomy models suppress "artifact-like" image outliers while surfacing physically coherent astrophysical rarities such as gravitational lenses and active galactic nuclei. For optical Search for Extraterrestrial Intelligence (SETI) and technosignature discovery, however, this property raises a critical, untested risk: **do the learned invariances of astronomy foundation models accidentally suppress non-astrophysical optical technosignatures alongside instrumental artifacts?**

To measure what existing anomaly detectors miss, we introduce a controlled, physics-based pixel-level injection-recovery benchmark operating strictly in linear sky-subtracted flux units (DECaLS nanomaggies) on real multi-band ($g, r, z$) cutouts from the DESI Legacy Imaging Survey (`EiffL/AstroCLIP`). We inject sub-pixel oversampled 2D Moffat-PSF sources with empirical sky noise and DECam coadd Poisson shot noise across a **null-injection control** (`null_star`) and three orthogonal technosignature classes—**monochromatic single-band flashes** (`monochromatic_r_flash`), **non-thermal impossible broadband colors** (`impossible_color_gz`), and **off-center geometric patterns** (`offcenter_geometric_triad`)—swept from $\text{SNR} = 15$ to $250$. We evaluate a **5-rung specialization ladder** from generalist natural-image self-supervised learning (**DINOv2**) through astronomy self-supervised (**AstroDINO**), image–spectrum contrastive (**AstroCLIP**), omnimodal (**AION-1 Base**), and supervised morphology (**Zoobot**).

Our pilot benchmark ($N_{\text{ref}}=1{,}500$, $N_{\text{bg}}=500$, $N_{\text{inj}}=100$ per cell) yields four primary empirical findings:

1. **Contrastive spectrum alignment causes catastrophic off-center blindness:** Sharing the exact same `ViT-L/12` backbone and preprocessing as `AstroDINO`, adding `AstroCLIP`'s DESI-spectrum cross-attention head collapses off-center ($34\,\text{px}$, $\text{SNR}=250$) detection from `0.848` $[0.794, 0.898]$ to `0.528` $[0.464, 0.594]$ AUROC on impossible colors and from `0.674` to `0.518` on monochromatic flashes.
2. **Causal proof of Central-Fiber Attention Tunnel Vision:** Moving an injection from the outer field ($34\,\text{px}$) directly onto the central galaxy ($0\,\text{px}$) *degrades* `DINOv2`, `AstroDINO`, and `AION-1` (the bright host masks the added flux; `AstroDINO` paired shift $\Delta z$ shrinks $12.8\times$), yet causes `AstroCLIP` to *flip* from dead last off-center (`0.515–0.533`) to **#1 of all five models on-galaxy** (`0.571–0.652`, $\Delta z$ jumps $11.9\times\text{–}13.7\times$, with `null_star = 0.502`).
3. **Global pooling dilutes localized anomalies below $\text{SNR}=40$:** Across all five global-embedding models (`CLS` or mean pooling), AUROC remains near chance (`0.49–0.57`) at $\text{SNR} \le 40$, and even at $\text{SNR}=250$, true-positive rate at a $5\%$ false-positive rate ($\text{TPR@5\%FPR}$) on monochromatic flashes is only `1%–13%`.
4. **Spatial patch-token scoring (`PatchCore`) rescues low-SNR detection and yields pinpoint localization:** Replacing global pooling with max-patch cosine $k$-NN over `AstroDINO`'s $12\times 12$ spatial tokens boosts `monochromatic_r_flash` at $\text{SNR}=40$ from `0.542` to **`0.864` $[0.823, 0.898]$ AUROC** (`47%` $\text{TPR@5\%FPR}$, `79%` localization within $16\,\text{px}$) while holding `null_star` flat at `0.509` (`6%` $\text{TPR@5\%FPR}$). At $\text{SNR}=100\text{–}250$, `AstroDINO-Patch` reaches **`0.983–0.996` AUROC (`97–99%` $\text{TPR@5\%FPR}$ and `97–99%` spatial localization)** on monochromatic flashes and **`0.942–0.984` AUROC** on impossible colors—while holding `null_star` $\text{TPR@5\%FPR}$ at `6–7%`.

---

## 1. Introduction

Next-generation wide-field optical surveys—including the Vera C. Rubin Observatory's Legacy Survey of Space and Time (LSST), Euclid, and the DESI Legacy Imaging Surveys (DECaLS)—produce billions of multi-band galaxy and sky cutouts, making manual inspection impossible. Because extraterrestrial technology or unfamiliar physical phenomena need not resemble human engineering (the *non-anthropocentric problem*), modern optical SETI and serendipitous discovery pipelines frame the search as **unsupervised anomaly detection** in learned representation spaces (Lochner & Bassett, 2021; Parker et al., 2024; Gómez et al., 2026).

Recently, pretrained **astronomy foundation models** have begun replacing bespoke convolutional autoencoders and hand-crafted morphological features. These include image-only self-supervised transformers (**AstroDINO**), cross-modal image–spectrum contrastive encoders (**AstroCLIP**; Lanusse et al., 2024), omnimodal tokenized architectures (**AION-1**; Polymathic AI, 2025), and large-scale citizen-science supervised backbones (**Zoobot**; Walmsley et al., 2022). Comparative anomaly-detection evaluations on unlabeled Euclid + DESI data show a reassuring pattern for astrophysics: whereas generalist natural-image encoders like **DINOv2** (Oquab et al., 2024) populate their top anomaly tails with instrumental artifacts and isolated pixel blips, multimodal astronomy foundation models suppress those tails and surface physically coherent natural rarities (gravitational lenses, mergers, active galactic nuclei).

However, **evaluating anomaly detectors solely on unlabeled real tails cannot measure recall, false-negative rates, or scientific upper limits.** In radio SETI, synthetic signal injection toolkits such as `setigen` (Brzycki et al., 2022) are standard for quantifying completeness. In 2D optical/IR survey imaging, no standardized pixel-level technosignature injection benchmark exists across modern foundation models. This leaves a fundamental ML-for-science question unanswered:

> *When astronomy foundation models learn invariances that suppress instrumental artifacts and irrelevant background stars, do they inadvertently blind themselves to physically plausible optical technosignatures?*

In this work, we construct a controlled, reproducible injection-recovery benchmark on real linear-flux DECaLS cutouts to isolate *which* training objectives (generalist SSL, astronomy SSL, image–spectrum contrastive alignment, omnimodal tokenization, supervised morphology) and *which* spatial aggregation strategies (global pooling vs. spatial patch tokens) preserve or destroy non-astrophysical anomalies.

---

## 2. Benchmark Design & Injection Physics

### 2.1 Dataset and Split Protocol

We sample $N=2{,}000$ real three-band ($g, r, z$) cutouts from the public Hugging Face `EiffL/AstroCLIP` dataset (DESI Legacy Imaging Survey DR9 cutouts paired with DESI Early Data Release spectra). Each cutout has shape $152 \times 152 \times 3$ stored in **raw, linear, sky-subtracted flux units (DECaLS nanomaggies)** at $0.262\,\text{arcsec/px}$, confirmed by negative sky-noise percentiles ($p_1 = -0.0200$, $p_{50} = 0.0010$, $p_{99} = 0.1652$).

To guarantee zero leakage between outlier-detector fitting and evaluation:
* **Reference pool ($N_{\text{ref}} = 1{,}500$, indices `0..1499`):** Unmodified real cutouts used exclusively to fit unsupervised outlier scorers ($k$-NN memory banks and Isolation Forests).
* **Held-out clean background ($N_{\text{bg}} = 500$, indices `1500..1999`):** Real unmodified cutouts—naturally containing rare astrophysical mergers, foreground stars, and authentic single-band instrumental artifacts (e.g., cosmic rays).
* **Paired injection set ($N_{\text{inj}} = 100$ per `(class, SNR)` cell, base indices `1500..1599`):** Held-out cutouts modified via physically modeled synthetic injection, enabling both unpaired retrieval evaluation against $N_{\text{bg}}=500$ and exact **paired embedding-shift** ($\Delta z$) measurement against each cutout's unmodified counterpart.

### 2.2 Empirical Survey Calibration

For each cutout $i$ and band $b \in \{g, r, z\}$, we estimate the local sky background noise $\sigma_{i,b}$ robustly via the median absolute deviation (MAD) over the 16-pixel outer border ($\sigma = 1.4826 \times \text{MAD}$). Across the 2,000 cutouts, median per-band sky noise is $\sigma_g = 0.00188$, $\sigma_r = 0.00375$, and $\sigma_z = 0.01096$ nanomaggies, reflecting the expected ground-based near-IR OH sky glow in $z$-band.

From 500 isolated, round, unsaturated compact sources in the outer annuli ($r > 32\,\text{px}$), we extract an empirical broadband flux-ratio locus $(g/r, 1, z/r)$ and measure median compact-source FWHM values of $(6.38, 5.41, 4.22)\,\text{px}$ (reflecting Kolmogorov seeing plus mild compact-galaxy broadening). In our Phase 5B mechanism ablation, we additionally test a tightened unresolved point-source PSF of $(4.4, 4.1, 3.9)\,\text{px}$ ($\approx 1.1''$ DECaLS seeing).

### 2.3 Physics-Clean Linear-Flux Injection

Every synthetic source is rendered **in linear flux space before any arcsinh stretch or model normalization** using a sub-pixel ($3\times 3$ oversampled), unit-sum 2D **Moffat PSF**:

$$I(r) \propto \left(1 + \frac{r^2}{\alpha^2}\right)^{-\beta}, \qquad \alpha = \frac{\text{FWHM}}{2\sqrt{2^{1/\beta}-1}}, \qquad \beta = 3.0.$$

For a target matched-filter signal-to-noise ratio $\text{SNR}$ in band $b$ on cutout $i$, the total integrated flux $F_b$ is set analytically so the optimal matched filter achieves exact $\text{SNR}$:

$$F_b = \text{SNR} \cdot \frac{\sigma_{i,b}}{\sqrt{\sum_{y,x} P_b(y,x)^2}}.$$

We add realistic DECam coadd photon shot noise ($\text{Var}(F_{\text{pix}}) = F_{\text{pix}} / g_{\text{eff}}$ with $g_{\text{eff}} = 600\,e^-/\text{nanomaggie}$) to every positive synthetic flux map before summing into the real cutout.

### 2.4 Null Control and Orthogonal Technosignature Taxonomy

A key pitfall in synthetic anomaly benchmarks is *shortcut learning*: a detector may achieve high AUROC simply by spotting rendering artifacts rather than physical anomalies. We guard against this with a **null-injection control** plus three physically orthogonal anomaly classes swept across $\text{SNR} \in \{15, 40, 100, 250\}$ at off-center radius $r = 34\,\text{px}$:

1. **`null_star` (Null Control):** Single Moffat-PSF point source with broadband flux ratios sampled from the empirical DECaLS compact-source locus. A well-calibrated benchmark requires detectors to score `null_star` near random chance ($\text{AUROC} \approx 0.50$, $\text{TPR@5\%FPR} \approx 5\%$).
2. **`monochromatic_r_flash` (Narrowband Laser Beacon):** Single PSF-matched point source with 100% of flux in the $r$-band and strictly zero in $g$ and $z$.
3. **`impossible_color_gz` (Non-Thermal V-Shaped Spectrum):** Single PSF-matched point source equally bright in $g$ and $z$ ($\text{SNR}/\sqrt{2}$ per band) with strictly zero flux in $r$—physically impossible for any smooth thermal blackbody, yet spatially coherent across two independent bands (distinguishing it from a single-band cosmic ray).
4. **`offcenter_geometric_triad` (Pure Spatial Geometry):** Three identical Moffat-PSF stars arranged in a resolved equilateral triangle (vertex spacing $2.4 \times \text{FWHM}_r$) using completely *normal* stellar colors sampled from the empirical locus, isolating spatial geometry from color.

![Synthetic Injection SNR Sweep](figures/fig0_snr_sweep_cutouts.png)

---

## 3. Models & Evaluation Protocol

### 3.1 The 5-Rung Specialization Ladder

Every frozen backbone receives the exact same linear-flux cutouts transformed strictly by its official preprocessing pipeline:

| Rung | Model | Pretraining Paradigm | Input Preprocessing | Embed Dim |
| :---: | :--- | :--- | :--- | :---: |
| **1** | **DINOv2 (`vitb14`)** | Generalist natural-image SSL | Center-crop $144$, Lupton RGB, resize $224$, ImageNet norm | 768 |
| **2** | **AstroDINO (`ViT-L/12`)** | Astronomy image-only SSL (DECaLS) | Official `ToRGB` ($m=0.03, Q=20$), center-crop $144$ | 1024 |
| **3** | **AstroCLIP** | AstroDINO + DESI spectrum contrastive head | Identical to AstroDINO (`CrossAttentionHead` + MLP) | 1024 |
| **4** | **AION-1 (`aion-base`)** | Omnimodal astronomy masked modeling | Raw linear nanomaggies (`DES-G, DES-R, DES-Z`) via `ImageCodec` | 768 |
| **5** | **Zoobot (`convnext_nano`)** | Supervised Galaxy Zoo morphology | Center-crop $144$, Lupton RGB, resize $224$, `timm` config norm | 640 |

All inference runs natively on an Apple M3 (16 GB unified memory, PyTorch `mps`) using official public Hugging Face checkpoints (`timm`, `polymathic-ai/astrodino`, `polymathic-ai/astroclip`, `polymathic-ai/aion-base`, and `mwalmsley/zoobot-encoder-convnext_nano`) with verified exact weight loading.

### 3.2 Metrics and Outlier Scorers

We evaluate every model along three axes:
1. **Paired Signal Survival ($\Delta z$):** Cosine distance $1 - \cos(z(x_i), z(x_i^{\text{inj}}))$ normalized both by the median pairwise cosine distance in $N_{\text{ref}}$ and by the paired shift of `null_star` at the same SNR ($\Delta z_{\text{ratio}} = \Delta z(\text{tech}) / \Delta z(\text{null})$). If $\Delta z_{\text{ratio}} \le 1$, the backbone suppresses the anomaly relative to an ordinary star.
2. **Global Embedding Retrieval:** Non-parametric cosine $k$-NN ($k=10$) and Isolation Forest (200 trees) fitted strictly on L2-normalized $N_{\text{ref}}$, reporting AUROC (with 1,000-resample 95% bootstrap CIs), $\text{TPR@5\%FPR}$, and $\text{Recall@50}$.
3. **Spatial Patch-Token Scoring (`PatchCore`) & Localization:** For `DINOv2` ($16\times 16$), `AstroDINO` ($12\times 12$), and `Zoobot` ($7\times 7$ pre-pooling conv feature map), we build a 24,000-patch L2-normalized reference memory bank (16 random patches per reference cutout) and score each test image by its **maximum patch cosine $k$-NN distance** ($k=5$). We additionally measure **spatial localization accuracy**: the fraction of injected cutouts whose peak anomaly patch falls within $16\,\text{px}$ of the ground-truth injection coordinate $(y_0, x_0)$.

---

## 4. Empirical Results

### 4.1 Global Specialization Ladder vs. Spatial Patch Tokens

![Specialization Ladder AUROC](figures/fig1_specialization_ladder_auroc.png)

**Table 1: Global Embedding $k$-NN Cosine AUROC (with 95% Bootstrap CIs), $\text{TPR@5\%FPR}$, and Paired $\Delta z$ Ratio at $\text{SNR}=250$ ($r=34\,\text{px}$).**

| Model (Rung) | `null_star` AUROC | `monochromatic_r_flash` AUROC [95% CI] | `impossible_color_gz` AUROC [95% CI] | `offcenter_geometric_triad` AUROC [95% CI] | $\Delta z$ vs. `null` (`r_fl` / `gz` / `triad`) | $\text{TPR@5\%FPR}$ (`null` / `r_fl` / `gz`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. DINOv2** | `0.473` | **`0.685`** `[.637, .733]` | `0.580` `[.525, .638]` | `0.648` `[.598, .703]` | `2.35×` / `1.68×` / `2.16×` | `6%` / `7%` / `5%` |
| **2. AstroDINO** | `0.625` | `0.674` `[.619, .729]` | **`0.848`** `[.794, .898]` | `0.654` `[.596, .707]` | `1.36×` / **`12.03×`** / `2.10×` | `14%` / `13%` / **`63%`** |
| **3. AstroCLIP** | `0.531` | `0.518` `[.456, .585]` | `0.528` `[.464, .594]` | `0.537` `[.473, .600]` | `0.70×` / `0.79×` / `1.78×` | `5%` / `1%` / `3%` |
| **4. AION-1 Base** | `0.557` | `0.575` `[.517, .636]` | `0.549` `[.493, .610]` | **`0.660`** `[.610, .709]` | `1.01×` / `0.96×` / **`3.60×`** | `6%` / `6%` / `4%` |
| **5. Zoobot** | `0.536` | `0.584` `[.529, .640]` | `0.533` `[.474, .596]` | `0.571` `[.517, .630]` | `1.99×` / `0.82×` / `2.08×` | `4%` / `4%` / `4%` |

*Outlier-scorer cross-check:* Isolation Forest systematically underperformed $k$-NN cosine distance across all five models at $\text{SNR}=250$ (e.g., `AstroDINO` `impossible_color_gz`: `0.602` vs. `0.848`; `DINOv2` `monochromatic_r_flash`: `0.639` vs. `0.685`; `AstroCLIP`: `0.484–0.496`), confirming that axis-aligned tree splits struggle in high-dimensional foundation-model manifolds.

Three patterns stand out immediately in Table 1 and Figure 2:
1. **Severe degradation from `AstroDINO` to `AstroCLIP`:** Despite using the identical `ViT-L/12` backbone and `ToRGB` input, adding `AstroCLIP`'s contrastive head collapses `impossible_color_gz` AUROC by **$-0.320$** (`0.848` $\rightarrow$ `0.528`, non-overlapping 95% CIs) and drops $\Delta z$ relative to `null_star` from **`12.03×` to `0.79×`**—moving *less* for an impossible magenta source than for a normal star.
2. **Complementary failure modes across global models:** Generalist `DINOv2` leads global models on `monochromatic_r_flash` (`0.685`), `AstroDINO` dominates `impossible_color_gz` (`0.848`), and `AION-1` leads on `offcenter_geometric_triad` (`0.660`, `3.60×` $\Delta z$) while treating single-point color flashes nearly identically to `null_star` (`0.96–1.01×` $\Delta z$).
3. **Global pooling fails at low SNR and strict FPR:** Below $\text{SNR}=40$, every global model sits at AUROC `0.49–0.57`. Even at $\text{SNR}=250$, global $\text{TPR@5\%FPR}$ on `monochromatic_r_flash` never exceeds `13%` (`1%` for `AstroCLIP`, `4%` for `Zoobot`). Figure 2 shows that supervised `Zoobot` suppresses off-center injections by 2–3 orders of magnitude in $\Delta z$ at $\text{SNR}=15\text{–}40$.

![Signal Survival Delta-z](figures/fig2_signal_survival_delta_z.png)

---

### 4.2 Spatial Patch-Token Scoring (`PatchCore`) Cracks the $\text{SNR} \le 40$ Barrier

**Table 2: Spatial Patch-Token (`PatchCore` Max-Patch) AUROC [95% CI], $\text{TPR@5\%FPR}$, and Spatial Localization Accuracy ($\le 16\,\text{px}$).**

| Model (Grid) | SNR | `null_star` AUROC (`TPR@5%`) | `monochromatic_r_flash` AUROC (`TPR@5%` / `Loc`) | `impossible_color_gz` AUROC (`TPR@5%` / `Loc`) | `offcenter_geometric_triad` AUROC (`Loc`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DINOv2-Patch** (`16×16`) | 40 | `0.519` (`6%`) | `0.606` `[.545, .665]` (`12%` / `38%`) | `0.495` (`7%` / `9%`) | `0.542` (`16%`) |
| | 100 | `0.504` (`7%`) | `0.590` `[.530, .657]` (`9%` / `31%`) | `0.505` (`8%` / `9%`) | `0.658` (`31%`) |
| | 250 | `0.504` (`8%`) | `0.575` `[.518, .631]` (`10%` / `20%`) | `0.499` (`7%` / `2%`) | `0.673` (`41%`) |
| **Zoobot-Patch** (`7×7`) | 40 | `0.494` (`5%`) | `0.495` (`5%` / `2%`) | `0.495` (`5%` / `9%`) | `0.495` (`5%`) |
| | 100 | `0.525` (`5%`) | `0.607` `[.555, .657]` (`5%` / `50%`) | `0.515` (`5%` / `18%`) | `0.500` (`9%`) |
| | 250 | `0.667` (`5%`) | `0.822` `[.790, .854]` (`6%` / `84%`) | `0.791` `[.752, .826]` (`6%` / `79%`) | `0.664` (`63%`) |
| **AstroDINO-Patch** (`12×12`) | 40 | `0.509` (`6%`) | **`0.864`** `[.823, .898]` (**`47%`** / **`79%`**) | **`0.589`** `[.533, .648]` (`6%` / `49%`) | `0.511` (`14%`) |
| | 100 | `0.580` (`6%`) | **`0.983`** `[.969, .994]` (**`97%`** / **`97%`**) | **`0.942`** `[.918, .962]` (**`61%`** / **`91%`**) | `0.619` (`42%`) |
| | 250 | `0.658` (`7%`) | **`0.996`** `[.992, .999]` (**`99%`** / **`99%`**) | **`0.984`** `[.974, .993]` (**`98%`** / **`97%`**) | **`0.832`** (**`80%`**) |

Switching from global pooling to spatial patch-token scoring transforms performance—especially for **unsupervised astronomy SSL (`AstroDINO-Patch`)**:
* At **$\text{SNR}=40$**, `AstroDINO-Patch` jumps from `0.542` to **`0.864` AUROC** on `monochromatic_r_flash` (`47%` $\text{TPR@5\%FPR}$, `79%` localization) while `null_star` remains cleanly calibrated (`0.509` AUROC, `6%` $\text{TPR@5\%FPR}$).
* At **$\text{SNR}=100\text{–}250$**, `AstroDINO-Patch` achieves **`0.983–0.996` AUROC** (`97–99%` $\text{TPR@5\%FPR}$ and `97–99%` localization) on `monochromatic_r_flash` and **`0.942–0.984` AUROC** (`61–98%` $\text{TPR@5\%FPR}$) on `impossible_color_gz`. Crucially, even though bright `null_star` raises median max-patch distance slightly (`0.658` AUROC at $\text{SNR}=250$), its **$\text{TPR@5\%FPR}$ remains flat at `7%`**, meaning realistic high-purity operating thresholds cleanly separate artificial spectra from bright natural stars.
* Bypassing global average pooling on **`Zoobot-Patch`** lifts `monochromatic_r_flash` ($\text{SNR}=250$) from `0.584` to **`0.822` AUROC** (`84%` localization), proving that supervised Galaxy Zoo pretraining retains localized anomaly features in its convolutional maps—it is the global pooling bottleneck that washes them out.
* In contrast, **`DINOv2-Patch`** fails to improve on `impossible_color_gz` (`0.499`), showing that generalist natural-image patch embeddings lack knowledge of the astrophysical $(g, r, z)$ color manifold.

![AstroDINO Patch Heatmaps](figures/fig4_patch_heatmaps_astrodino.png)

---

### 4.3 Mechanism Proof: On-Galaxy ($0\,\text{px}$) vs. Off-Center ($34\,\text{px}$) Ablation

Why did `AstroCLIP` fail so completely off-center when `AstroDINO` succeeded? To test **Central-Fiber Attention Tunnel Vision**, we generated 1,200 paired ablation cutouts with a tightened unresolved point-source PSF (`4.4 / 4.1 / 3.9 px`) comparing injections placed directly on the central galaxy core ($0\,\text{px}$) against off-center injections ($34\,\text{px}$).

![Offset Mechanism Ablation](figures/fig3_offset_mechanism_ablation.png)

**Table 3: On-Galaxy ($0\,\text{px}$) vs. Off-Center ($34\,\text{px}$) $k$-NN AUROC and Paired $\Delta z$ at $\text{SNR}=250$ (Tightened Point-Source PSF).**

| Model | `null_star` AUROC (`0` / `34 px`) | `monochromatic_r_flash` AUROC (`0` / `34 px`) | `impossible_color_gz` AUROC (`0` / `34 px`) | `monochromatic_r_flash` $\Delta z$ (`0` / `34 px`) | `impossible_color_gz` $\Delta z$ (`0` / `34 px`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. DINOv2** | `0.480` / `0.489` | `0.472` / **`0.669`** | `0.474` / `0.588` | `0.0037` / `0.0294` *(7.9× ↑)* | `0.0031` / `0.0252` *(8.2× ↑)* |
| **2. AstroDINO** | `0.516` / `0.605` | `0.538` / `0.642` | `0.551` / **`0.807`** | `0.0175` / `0.0543` *(3.1× ↑)* | `0.0339` / `0.4345` *(12.8× ↑)* |
| **3. AstroCLIP** | `0.502` / `0.535` | **`0.571`** / `0.515` | **`0.652`** / `0.533` | **`0.1112`** / `0.0081` *(13.7× ↓)* | **`0.1559`** / `0.0131` *(11.9× ↓)* |
| **4. AION-1 Base** | `0.504` / `0.555` | `0.515` / `0.569` | `0.506` / `0.542` | `0.00035` / `0.00044` | `0.00050` / `0.00036` |
| **5. Zoobot** | `0.531` / `0.529` | `0.542` / `0.561` | `0.578` / `0.521` | `0.0061` / `0.0018` *(3.5× ↓)* | `0.0038` / `0.0008` *(4.9× ↓)* |

The double dissociation in Table 3 is stark:
* For non-contrastive models (`DINOv2`, `AstroDINO`, `AION-1`), moving an injection from $34\,\text{px}$ onto the bright galaxy core ($0\,\text{px}$) **reduces** sensitivity because host-galaxy flux dilutes the perturbation (`AstroDINO` `impossible_color_gz` drops `0.807` $\rightarrow$ `0.551`, and $\Delta z$ drops $12.8\times$).
* **`AstroCLIP` exhibits the exact opposite sign:** moving from $34\,\text{px}$ to $0\,\text{px}$ increases its paired embedding shift by **$13.7\times$** on `monochromatic_r_flash` and **$11.9\times$** on `impossible_color_gz`, flipping `AstroCLIP` from **worst of all five models off-center** (`0.515` / `0.533`) to **#1 overall on-galaxy** (`0.571` / `0.652`) while maintaining a spotless `null_star = 0.502`. `Zoobot` displays a milder version of the same central-object flip (`3.5×–4.9×` higher $\Delta z$ on-galaxy).

This directly establishes the mechanism: aligning an image encoder to central-fiber optical spectra (`DESI`) trains its cross-attention pooling head to suppress the outer field of view—ideal for galaxy property regression, but a severe blind spot for wide-field serendipitous discovery and optical SETI.

---

## 5. Discussion, Limitations, and Recommendations

### Practical Design Rules for Optical Technosignature Searches
1. **Do not use central-fiber contrastive embeddings (`AstroCLIP`) as a general wide-field anomaly detector:** Use them specifically when hunting *host-nuclear* spectral/color anomalies, not field-of-view transients or off-center artifacts.
2. **Use domain-pretrained, image-only SSL backbones (`AstroDINO`) with spatial patch-token scoring (`PatchCore`):** Combining astronomy-domain pretraining (to learn true multi-band filter manifolds) with unpooled spatial tokens (to avoid global dilution) delivers `>0.98` AUROC and `>97%` localization accuracy at $\text{SNR} \ge 100$ and strong sensitivity down to $\text{SNR}=40$, while holding false alarms on bright normal stars near the nominal $5\%$ floor.
3. **Prefer $k$-NN cosine distance over Isolation Forest** in foundation-model embedding spaces.

### Limitations and Future Work
* **Pilot scale:** Our experiments used $N_{\text{ref}}=1{,}500$, $N_{\text{bg}}=500$, and $N_{\text{inj}}=100$ per cell so the entire benchmark reproduces in under an hour on a single Apple M3 (16 GB). Scaling to $N_{\text{ref}} \ge 20{,}000$ cutouts will tighten rare-tail estimates (`TPR@0.1%FPR`) relevant to Rubin/LSST-scale triage.
* **Single-epoch cutouts:** The current suite tests single-epoch multi-band DECaLS cutouts. Extending the same injection-recovery protocol to **multi-epoch difference imaging** (ZTF / Rubin alert cutouts, including upstream cosmic-ray rejectors and Real/Bogus CNNs) and adding spatial patch-token scoring for `AION-1` ($24\times 24$ tokens) and `AstroPT` are natural next steps.
* **Real archive mining:** Running `AstroDINO-Patch` over the full public DECaLS/Euclid archives to inspect the highest-scoring real un-injected field anomalies is an immediate applied follow-up.

---

## References

* Brzycki, B., Siemion, A. P. V., de Pater, I., et al. (2022). *Setigen: Simulating Radio Technosignatures for the Search for Extraterrestrial Intelligence*. AJ, 163, 222.
* Gómez, P., et al. (2026). *AnomalyMatch: Semi-supervised anomaly detection in the Hubble Legacy Archive*. ESA Datalabs / arXiv.
* Lanusse, F., Parker, L., Golkar, S., et al. (2024). *AstroCLIP: A Cross-Modal Foundation Model for Galaxies*. MNRAS / Polymathic AI.
* Lochner, M., & Bassett, B. A. (2021). *Astronomaly: Personalised active anomaly detection in astronomical data*. Astronomy and Computing, 36, 100481.
* Oquab, M., Darcet, T., Moutakanni, T., et al. (2024). *DINOv2: Learning Robust Visual Features without Supervision*. TMLR.
* Polymathic AI Collaboration (2025). *AION-1: Omnimodal Foundation Model for Astronomical Sciences*. arXiv / Hugging Face `polymathic-ai/aion-base`.
* Roth, K., Pemula, L., Zepeda, J., Schölkopf, B., Brox, T., & Gehler, P. (2022). *Towards Total Recall in Industrial Anomaly Detection (PatchCore)*. CVPR.
* Walmsley, M., Lintott, C., Géron, T., et al. (2022). *Galaxy Zoo DECaLS: Detailed visual morphology measurements from volunteers and deep learning for 314,000 galaxies (Zoobot)*. MNRAS, 509, 3966.
