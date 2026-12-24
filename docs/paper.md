# Do Astronomy Foundation Models Suppress Optical Technosignatures? A Controlled Synthetic-Injection Benchmark Across the Specialization Ladder

Author: Daniel Timbrell  
Affiliation: Independent Researcher (dantimbrell@gmail.com)  
Code & Reproducibility: [github.com/orchardbirds/astro-technosig-bench](https://github.com/orchardbirds/astro-technosig-bench)  
Date: December 2026

---

## Abstract

Pretrained astronomy foundation models—including AstroDINO (Parker et al., 2024), AstroCLIP (Parker et al., 2024), AION-1 (Parker et al., 2025), and Zoobot (Walmsley et al., 2022)—have rapidly become standard backbones for unsupervised anomaly detection in wide-field optical surveys. Recent evaluations on unlabeled survey data report that multimodal astronomy models suppress artifact-heavy image tails seen in generalist encoders such as DINOv2 (Oquab et al., 2024) while elevating natural rarities such as gravitational lenses and active galactic nuclei (Ronceray et al., 2026). For optical technosignature discovery (Wright et al., 2018; Sheikh, 2020), however, this raises an untested question: do the learned invariances of astronomy foundation models inadvertently suppress non-astrophysical optical technosignatures alongside instrumental artifacts?

We introduce a controlled, linear-flux synthetic injection-recovery benchmark on $N = 10{,}000$ real multi-band ($g, r, z$) cutouts from the DESI Legacy Imaging Surveys (Dey et al., 2019) with strictly disjoint reference ($N_{\text{ref}} = 7{,}000$), held-out clean background ($N_{\text{bg}} = 2{,}500$), and paired injection ($N_{\text{inj}} = 500$ per cell) splits. Operating strictly in sky-subtracted nanomaggies prior to any arcsinh stretch or model preprocessing, we inject sub-pixel oversampled 2D Moffat-PSF sources (Moffat, 1969) calibrated to typical DECaLS seeing ($(4.4, 4.1, 3.9)\,\text{px}$) with empirical sky noise and DECam coadd Poisson shot noise across a null-injection stellar control (`null_star`), narrowband monochromatic flashes ($g$, $r$, and $z$), non-thermal impossible broadband colors (`impossible_color_gz`), pure-geometry stellar triads (`offcenter_geometric_triad`), and single-pixel detector cosmic rays (`cosmic_ray_r_hit`) from $\text{SNR} = 15$ to $250$. Across a five-rung specialization ladder, an unsupervised classical photometric color-simplex baseline ($137{,}690$ reference peaks), and a parameter- and stretch-matched DINOv2-Large (`ToRGB`) control, we isolate four architectural mechanisms and one high-sensitivity remedy.

First, contrastive image–spectrum alignment induces Central-Fiber Attention Tunnel Vision: sharing the exact same frozen ViT-L/12 backbone and `ToRGB` stretch as AstroDINO, adding AstroCLIP's DESI-aligned cross-attention head collapses off-center ($34\,\text{px}$, $\text{SNR}=250$) AUROC from `0.775` $[0.749, 0.798]$ to `0.499` $[0.471, 0.527]$ (`0%` $\text{TPR@1\%FPR}$) on impossible colors. A continuous radial sweep from $0$ to $56\,\text{px}$ confirms a clean double dissociation: AstroCLIP peaks on the central galaxy core (`0.624` at $0\,\text{px}$, $\Delta z$ drops $11.9\times\text{–}13.6\times$ by $34\,\text{px}$) whereas AstroDINO grows $11.2\times$ in $\Delta z$ off-center. Second, auditing AION-1's discrete `ImageCodec` reveals selective Codebook Signal Erasure: while `100%` of $34\,\text{px}$ sources fall within its $96\times 96$ crop, its discrete quantizer erases `100%` of single-pixel cosmic rays, `73%–79%` of pure-$g$ flashes, and `79%–85%` of pure-$r$ flashes (preserving only $z$-band dropouts naturally common in DECaLS), and unpooled $24\times 24$ AION-1 tokens remain spectrally insensitive even on codec-surviving impossible colors (`0.676` vs. `0.734` for `null_star`) while excelling on multi-source geometry (`triad` $= 0.900$, `15%` $\text{TPR@1\%FPR}$). Third, global pooling dilutes localized anomalies below $\text{SNR}=40$ (`0.47–0.54` AUROC). Fourth, scoring AstroDINO's $12\times 12$ spatial tokens via PatchCore cosine $k$-NN (Roth et al., 2022; Sun et al., 2022) raises `monochromatic_r_flash` to `0.864` $[0.845, 0.882]$ at $\text{SNR}=40$ and `0.980–0.993` (`85%–96%` $\text{TPR@1\%FPR}$, `97%–99%` localization within $16\,\text{px}$) at $\text{SNR}=100\text{–}250$, rising to `0.986–0.996` (`89%–97%` $\text{TPR@1\%FPR}$ and `82%–94%` $\text{TPR@0.2\%FPR}$) with a $1{,}500\sigma$ saturation veto, while remaining invariant across $k \in \{1, 5, 10, 20\}$ ($<0.0012$ AUROC range) and three random memory-bank seeds ($\pm 0.0003\text{–}0.0039$). Crucially, AstroDINO (Patch) automatically rejects single-pixel cosmic rays (`0.501` AUROC at $\text{SNR}=250$) while detecting seeing-matched narrowband flashes across $g, r, z$ (`0.967, 0.995, 0.825`), separating PSF-matched optical flashes from SNR-matched cosmic rays at `0.995` AUROC—the exact inverse of generalist DINOv2 (Patch), which flags cosmic rays (`0.749`) more strongly than optical flashes (`0.602`, separation `0.341`).

---

## 1. Introduction

Wide-field optical sky surveys—including the DESI Legacy Imaging Surveys (DECaLS; Dey et al., 2019), the Dark Energy Spectroscopic Instrument (DESI; DESI Collaboration, 2024), and the Vera C. Rubin Observatory's Legacy Survey of Space and Time (LSST; Ivezić et al., 2019)—generate billions of multi-band imaging cutouts, rendering exhaustive manual inspection impossible. Because non-astrophysical technosignatures or unanticipated physical phenomena need not conform to known morphological templates (Wright et al., 2018; Sheikh, 2020), contemporary optical Search for Extraterrestrial Intelligence (SETI) and serendipitous discovery pipelines formulate anomaly search as unsupervised or semi-supervised outlier detection in learned representation spaces (Lochner & Bassett, 2021; O'Ryan & Gómez, 2025; Gómez et al., 2025).

Optical technosignature surveys span narrowband laser emission (Tellis & Marcy, 2017), vanishing or appearing point sources across century-scale archives (Villarroel et al., 2020), infrared-excess Dyson sphere candidates (Suazo et al., 2024), anomalous interstellar objects in Rubin/LSST (Davenport et al., 2025), and surface anomalies on airless planetary bodies (Lesnikowski et al., 2020). Earlier automated outlier pipelines relied on engineered morphological descriptors with active learning (Lochner & Bassett, 2021), variational autoencoders (Lesnikowski et al., 2020; Ma et al., 2023), or supervised real/bogus convolutional classifiers trained to discard cosmic rays and detector defects (Duev et al., 2019).

Recently, pretrained astronomy foundation models have begun supplanting bespoke encoders across survey science. Notable families include image-only self-supervised vision transformers (AstroDINO; Parker et al., 2024), cross-modal image–spectrum contrastive models (AstroCLIP; Parker et al., 2024), autoregressive observation models (AstroPT; Smith et al., 2024), omnimodal tokenized transformers (AION-1; Parker et al., 2025), and citizen-science supervised morphology networks (Zoobot; Walmsley et al., 2022). Comparative discovery benchmarks on unlabeled Euclid and DESI imagery report a result well suited to extragalactic astrophysics: whereas generalist natural-image encoders such as DINOv2 (Oquab et al., 2024) populate their extreme anomaly tails with detector glitches and isolated pixel artifacts, multimodal astronomy foundation models suppress those tails and prioritize physically coherent natural rarities such as gravitational lenses and active galactic nuclei (Ronceray et al., 2026).

Evaluating outlier detectors exclusively on unlabeled survey tails, however, cannot measure recall, false-negative rates, or quantitative upper limits (Wright et al., 2018). In radio SETI, synthetic signal injection frameworks such as `setigen` (Brzycki et al., 2022) and deep injection-recovery pipelines (Ma et al., 2023) are standard practice for measuring detector completeness. In 2D optical survey imaging, no controlled pixel-level synthetic injection benchmark exists across modern astronomy foundation models. Moreover, representation-learning theory cautions that contrastive, quantized, and supervised objectives frequently induce shortcut invariances that discard visual attributes uninformative for the pretraining task (Geirhos et al., 2020).

In this paper, we construct a strictly disjoint, linear-flux injection-recovery benchmark on $N = 10{,}000$ real DECaLS cutouts to answer how training objective, discrete image tokenization, spatial pooling, radial offset, and PSF morphology govern sensitivity to optical technosignatures and detector artifacts.

---

## 2. Benchmark Design and Injection Methodology

### 2.1 Dataset and Strictly Disjoint Split Protocol

We sample $N = 10{,}000$ real three-band ($g, r, z$) imaging cutouts from the public `EiffL/AstroCLIP` release, which pairs DECaLS DR9 optical cutouts (Dey et al., 2019) with DESI Early Data Release spectra (DESI Collaboration, 2024; Parker et al., 2024). Each cutout has shape $152 \times 152 \times 3$ pixels at $0.262\,\text{arcsec/px}$ stored in linear, sky-subtracted flux units (nanomaggies), confirmed by negative sky-noise percentiles ($p_1 = -0.0200$, $p_{50} = 0.0010$, $p_{99} = 0.1652$).

To guarantee zero leakage and zero host-galaxy overlap between reference fitting, clean background scoring, and synthetic injection evaluation, we partition the $10{,}000$ cutouts into three strictly disjoint subsets. Indices `0..6999` ($N_{\text{ref}} = 7{,}000$) form the unmodified reference pool used exclusively to fit unsupervised outlier detectors ($k$-NN reference banks, Isolation Forests, PatchCore memory banks, and the classical photometric color-simplex bank). Indices `7000..9499` ($N_{\text{bg}} = 2{,}500$) form the held-out clean sky background containing natural galaxy mergers, bright foreground stars, and authentic instrumental defects (including $188$ cutouts, or `7.5%`, containing saturated pixels or CCD bleed trails exceeding $1{,}500\sigma$). Indices `9500..9999` ($N_{\text{inj}} = 500$) serve as unmodified base cutouts for paired synthetic injection. This split enables exact paired embedding-shift ($\Delta z$) measurement against each cutout's unmodified counterpart while evaluating anomaly retrieval against $N_{\text{bg}} = 2{,}500$ completely independent real cutouts down to strict low-FPR operating points ($\text{TPR@5\%FPR}$, $\text{TPR@1\%FPR}$, and $\text{TPR@0.2\%FPR}$). All $8{,}000$ main-benchmark injected cutouts ($4\text{ classes} \times 4\text{ SNRs} \times 500$) are generated deterministically on-the-fly from fixed per-cell random seeds so every model receives bit-for-bit identical linear-flux inputs.

### 2.2 Empirical Survey Calibration and Linear-Flux Injection

For each cutout $i$ and band $b \in \{g, r, z\}$, we estimate the local sky background noise $\sigma_{i,b}$ via the robust median absolute deviation over the $16\,\text{px}$ outer border ($\sigma_{i,b} = 1.4826 \times \text{MAD}$). Across the $10{,}000$ cutouts, median sky noise is $\sigma_g = 0.00187$, $\sigma_r = 0.00375$, and $\sigma_z = 0.01101$ nanomaggies, matching the stronger near-infrared OH sky emission in $z$-band (Dey et al., 2019). From $1{,}000$ isolated, round ($e \le 0.20$), unsaturated outer compact sources ($r > 32\,\text{px}$), we extract an empirical broadband flux-ratio locus $(g/r, 1, z/r)$ (retaining $500$ representative sources). Because outer compact objects include mildly resolved background galaxies (median FWHM $5.86, 5.17, 4.07\,\text{px}$), we render unresolved synthetic point sources using typical DECaLS DR9 seeing FWHM of $(4.4, 4.1, 3.9)\,\text{px}$ ($\approx 1.15'', 1.07'', 1.02''$; Dey et al., 2019).

Every synthetic source is injected in linear flux units before any Lupton arcsinh stretch (Lupton et al., 2004) or model-specific normalization using a $3\times 3$ sub-pixel oversampled, unit-sum 2D Moffat point-spread function (Moffat, 1969):

$$I(r) \propto \left(1 + \frac{r^2}{\alpha^2}\right)^{-\beta}, \qquad \alpha = \frac{\text{FWHM}}{2\sqrt{2^{1/\beta}-1}}, \qquad \beta = 3.0.$$

For target matched-filter signal-to-noise ratio $\text{SNR}$ in band $b$ on cutout $i$, the integrated flux $F_b$ is set analytically so the optimal matched filter achieves exact $\text{SNR}$:

$$F_b = \text{SNR} \cdot \frac{\sigma_{i,b}}{\sqrt{\sum_{y,x} P_b(y,x)^2}}.$$

We add DECam coadd Poisson photon shot noise ($\text{Var}(F_{\text{pix}}) = F_{\text{pix}}/g_{\text{eff}}$ with $g_{\text{eff}} = 600\,e^-/\text{nanomaggie}$) to every positive synthetic signal map before summing into the real cutout.

### 2.3 Null Control, Technosignature Taxonomy, and Artifact Test

To guard against synthetic-rendering shortcut learning (Geirhos et al., 2020), our main benchmark sweeps $\text{SNR} \in \{15, 40, 100, 250\}$ at off-center radius $r = 34\,\text{px}$ across four primary classes (Figure 1), supplemented by three targeted ablation classes.

![Synthetic Injection SNR Sweep](figures/fig0_snr_sweep_cutouts.png)

The null control (`null_star`) injects a single Moffat-PSF star with flux ratios sampled from the empirical DECaLS compact-source locus and total multi-band SNR equal to the target SNR; a calibrated anomaly detector should score `null_star` near chance at low FPR. The narrowband optical laser class (`monochromatic_r_flash`; Tellis & Marcy, 2017) injects a single PSF-matched source with 100% of flux in $r$-band and zero in $g$ and $z$; in Section 4.4 we extend this to pure-$g$ (`monochromatic_g_flash`) and pure-$z$ (`monochromatic_z_flash`) flashes. The non-thermal broadband class (`impossible_color_gz`) injects a PSF-matched source equally bright in $g$ and $z$ ($\text{SNR}/\sqrt{2}$ per band) with zero $r$-band flux, creating a V-shaped spectrum incompatible with smooth thermal blackbodies yet spatially coherent across two independent bands. The pure spatial-geometry class (`offcenter_geometric_triad`) injects three identical stars with normal empirical colors arranged in a resolved equilateral triangle (vertex spacing $2.4 \times \text{FWHM}_r$), isolating artificial spatial structure from color. Finally, to test whether models separate true optical point sources from detector glitches, `cosmic_ray_r_hit` injects a single-pixel $r$-band delta hit scaled to the exact same matched-filter SNR ($F_r = \text{SNR} \cdot \sigma_{i,r}$).

---

## 3. Models and Evaluation Protocol

### 3.1 The Specialization Ladder and Controls

Every frozen backbone receives the exact same linear-flux cutouts transformed strictly by its official preprocessing pipeline, alongside two non-astronomy or non-neural controls. Rung 0 is an unsupervised classical photometric color-simplex baseline: we convolve each cutout's linear $(g, r, z)$ bands with unit-norm Moffat PSFs, detect all local peaks with $\text{SNR} \ge 5$ (up to 20 per cutout), map each peak to its brightness-invariant normalized flux-fraction vector $c = [F_g, F_r, F_z]/(|F_g|+|F_r|+|F_z|)$, fit a Euclidean $k$-NN ($k=10$) bank over all $137{,}690$ real peaks in $N_{\text{ref}} = 7{,}000$, and score each test cutout by its maximum peak color distance. Rung 1 is generalist natural-image self-supervised DINOv2 (`vit_base_patch14_dinov2`, 86M parameters, 768-d, Lupton RGB resized to $224\times 224$, $16\times 16$ patches; Oquab et al., 2024). Rung 1b is a confound-free generalist control, DINOv2-Large (`vit_large_patch14_dinov2`, 304M parameters, 1024-d, $11\times 11$ patches at $154\times 154$), fed the exact official AstroCLIP `ToRGB` arcsinh transform ($m=0.03, Q=20$) so model scale and stretch match AstroDINO identically.

Rung 2 is AstroDINO (ViT-L/12, 304M parameters, 1024-d, $12\times 12$ patches on $144\times 144$ `ToRGB`), trained via image-only self-supervised learning on DECaLS cutouts (Parker et al., 2024). Rung 3 is AstroCLIP (Parker et al., 2024), which takes the exact same ViT-L/12 backbone and `ToRGB` input and adds a cross-attention pooling head and MLP trained contrastively against central-fiber DESI optical spectra (DESI Collaboration, 2024). Rung 4 is AION-1 Base (`polymathic-ai/aion-base`, 300M parameters, 768-d; Parker et al., 2025), which ingests raw linear nanomaggies (`DES-G, DES-R, DES-Z`) through a discrete `ImageCodec` quantizer (center-cropping to $96\times 96\,\text{px}$) into $24\times 24 = 576$ spatial encoder tokens. Rung 5 is Zoobot (`convnext_nano`, 15M parameters, 640-d, $7\times 7$ final convolutional grid; Walmsley et al., 2022), trained with supervised Galaxy Zoo morphology labels. All inference runs natively on an Apple M3 (16 GB unified memory, PyTorch MPS) using official public checkpoints with verified exact weight loading.

### 3.2 Scoring Metrics and Stability Protocol

We evaluate every model along four axes. First, paired signal survival ($\Delta z = 1 - \cos(z(x_i), z(x_i^{\text{inj}}))$) measures embedding perturbation normalized both by the median pairwise cosine distance in $N_{\text{ref}}$ and relative to `null_star` at matched SNR ($\Delta z_{\text{ratio}} = \Delta z(\text{tech}) / \Delta z(\text{null})$). Second, global retrieval fits L2-normalized cosine $k$-NN ($k=10$; Sun et al., 2022) and Isolation Forest (200 trees; Liu et al., 2008) strictly on $N_{\text{ref}} = 7{,}000$, reporting AUROC with 1,000-resample 95% bootstrap confidence intervals, $\text{TPR@5\%FPR}$, $\text{TPR@1\%FPR}$, $\text{TPR@0.2\%FPR}$, and matched-SNR `tech vs. null_star` AUROC. Third, spatial patch-token scoring (PatchCore; Roth et al., 2022) builds a 42,000-patch L2-normalized reference memory bank (6 random patches per reference cutout) for all five patch-capable models and scores each cutout by its maximum patch cosine $k$-NN distance ($k=5$, while simultaneously logging $k \in \{1, 5, 10, 20\}$ for hyperparameter stability and three independent random memory-bank seeds `{42, 137, 2026}` for AstroDINO). We also report spatial localization accuracy: the fraction of injected cutouts whose peak anomaly patch falls within $16\,\text{px}$ of the ground-truth injection coordinate $(y_0, x_0)$. Fourth, we evaluate a lightweight real-sky saturation/bleed veto rejecting background cutouts with peak single-pixel $\text{SNR} \ge 1{,}500$ ($188/2{,}500 = 7.5\%$).

---

## 4. Empirical Results

### 4.1 Global Specialization Ladder vs. Spatial Patch Tokens

Figure 2 and Table 1 summarize global embedding retrieval across the full $N = 10{,}000$ strictly disjoint split at $\text{SNR} = 250$ ($r = 34\,\text{px}$). Three overarching behaviors emerge. First, moving from AstroDINO to AstroCLIP—while holding the ViT-L/12 backbone and `ToRGB` preprocessing identical—collapses off-center `impossible_color_gz` AUROC by $-0.276$, from `0.775` $[0.749, 0.798]$ (`30%` $\text{TPR@1\%FPR}$, `15%` $\text{TPR@0.2\%FPR}$) to `0.499` $[0.471, 0.527]$ (`0%` $\text{TPR@1\%FPR}$), and drops `monochromatic_r_flash` from `0.621` to `0.471` while shrinking $\Delta z_{\text{ratio}}$ on impossible colors from `4.23×` to `0.89×`. Second, Isolation Forest (Liu et al., 2008) systematically underperforms cosine $k$-NN (Sun et al., 2022) across every model (for example, AstroDINO `impossible_color_gz`: `0.610` vs. `0.775`; DINOv2 `monochromatic_r_flash`: `0.598` vs. `0.671`; AstroCLIP across all anomaly classes: `0.468–0.494`), consistent with axis-aligned tree splits degrading in high-dimensional embedding manifolds. Third, global pooling fails badly at low SNR and strict FPR: at $\text{SNR} \le 40$, every global model remains near chance (`0.47–0.54` AUROC), and even at $\text{SNR} = 250$, no global model exceeds `2%` $\text{TPR@1\%FPR}$ on `monochromatic_r_flash` (Figure 3).

![Specialization Ladder AUROC](figures/fig1_specialization_ladder_auroc.png)

Table 1: Global embedding $k$-NN cosine AUROC [95% bootstrap CI], paired shift ratio $\Delta z / \Delta z_{\text{null}}$, and low-FPR recall at $\text{SNR} = 250$ ($r = 34\,\text{px}$, strictly disjoint $N_{\text{bg}} = 2{,}500$ vs. $N_{\text{inj}} = 500$).

| Model (Rung) | `null_star` | `r_flash` [95% CI] | `impossible_gz` [95% CI] | `triad` [95% CI] | $\Delta z_{\text{ratio}}$ (`r` / `gz` / `triad`) | $\text{TPR@5\%}$ / $\text{1\%}$ (`r`, `gz`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 0. Classical (Simplex) | `0.474` | `0.484` `[.457, .514]` | `0.790` `[.769, .809]` | `0.427` `[.400, .458]` | n/a | `4%, 7%` / `0%, 0%` |
| 1. DINOv2 (`vitb14`) | `0.486` | `0.671` `[.647, .694]` | `0.591` `[.567, .616]` | `0.683` `[.662, .704]` | `1.96×` / `1.68×` / `2.03×` | `6%, 5%` / `1%, 1%` |
| 1b. DINOv2-L (`ToRGB`) | `0.416` | `0.616` `[.592, .641]` | `0.580` `[.555, .607]` | `0.611` `[.586, .636]` | `2.72×` / `1.96×` / `2.44×` | `7%, 7%` / `1%, 1%` |
| 2. AstroDINO | `0.572` | `0.621` `[.593, .646]` | `0.775` `[.749, .798]` | `0.636` `[.609, .662]` | `0.49×` / `4.23×` / `1.08×` | `12%, 48%` / `2%, 30%` |
| 3. AstroCLIP | `0.498` | `0.471` `[.444, .499]` | `0.499` `[.471, .527]` | `0.530` `[.503, .558]` | `0.59×` / `0.89×` / `2.06×` | `7%, 8%` / `1%, 0%` |
| 4. AION-1 Base | `0.558` | `0.570` `[.543, .599]` | `0.541` `[.514, .569]` | `0.659` `[.635, .683]` | `1.01×` / `0.83×` / `3.08×` | `6%, 6%` / `2%, 2%` |
| 5. Zoobot | `0.547` | `0.584` `[.557, .609]` | `0.533` `[.505, .560]` | `0.615` `[.589, .638]` | `1.69×` / `0.72×` / `2.50×` | `5%, 5%` / `1%, 1%` |

![Signal Survival Delta-z](figures/fig2_signal_survival_delta_z.png)

Meanwhile, the unsupervised classical color-simplex baseline reaches `0.790` $[0.769, 0.809]$ AUROC on `impossible_color_gz` at $\text{SNR} = 250$ (exceeding every global foundation model, including AstroDINO at `0.775`), confirming that simple broadband photometry readily exposes V-shaped non-thermal spectra at the median rank level, though its 1% FPR tail remains at `0%` due to background outlier contamination. On `monochromatic_r_flash`, however, the classical color simplex collapses to `0.484` because real DECaLS cutouts already contain single-band $r$-only cosmic rays and glitches that populate the `[0, 1, 0]` simplex corner; without 2D spatial PSF context, point photometry cannot distinguish a detector hit from a seeing-matched laser beacon.

### 4.2 Spatial Patch-Token Scoring, Low-FPR Recall, and Stability

Replacing global pooling with spatial patch-token PatchCore scoring (Table 2 and Figure 4) dramatically transforms sensitivity for continuous image-only astronomy SSL (AstroDINO). At $\text{SNR} = 40$, AstroDINO (Patch) raises `monochromatic_r_flash` from `0.513` (global) to `0.864` $[0.845, 0.882]$ AUROC (`46%` $\text{TPR@5\%FPR}$, `10%` $\text{TPR@1\%FPR}$, `82%` localization within $16\,\text{px}$) while keeping `null_star` calibrated at `0.517` (`5%` $\text{TPR@5\%FPR}$, `1%` $\text{TPR@1\%FPR}$). At $\text{SNR} = 100$ and $250$, AstroDINO (Patch) attains `0.980` $[0.974, 0.987]$ and `0.993` $[0.989, 0.997]$ AUROC on `monochromatic_r_flash` (`85%` and `96%` $\text{TPR@1\%FPR}$; `97%` and `99%` localization) and `0.940` and `0.989` on `impossible_color_gz` (`95%` and `99%` localization), while holding `null_star` $\text{TPR@1\%FPR}$ strictly flat at `1%` across all SNRs. On pure spatial geometry (`offcenter_geometric_triad`), AstroDINO (Patch) rises to `0.902` $[0.890, 0.913]$ AUROC (`88%` localization) at $\text{SNR} = 250$.

Applying the $1{,}500\sigma$ saturation/bleed veto (`7.5%` of real cutouts) further lifts AstroDINO (Patch) across every operating threshold: at $\text{SNR} = 40$, `monochromatic_r_flash` reaches `0.887` AUROC with `59%` $\text{TPR@5\%FPR}$ and `30%` $\text{TPR@1\%FPR}$ (vs. `3%` for `null_star`); at $\text{SNR} = 100$, it reaches `0.986` AUROC with `89%` $\text{TPR@1\%FPR}$ and `82%` $\text{TPR@0.2\%FPR}$; and at $\text{SNR} = 250$, it reaches `0.996` AUROC on both `r_flash` (`97%` $\text{TPR@1\%FPR}$, `94%` $\text{TPR@0.2\%FPR}$) and `impossible_color_gz` (`94%` $\text{TPR@1\%FPR}$, `51%` $\text{TPR@0.2\%FPR}$), and `0.927` AUROC on `triad`. Comparing technosignatures directly against matched-SNR `null_star` injections confirms that detection is not driven by bright-star presence: at $\text{SNR} = 250$, AstroDINO (Patch) achieves `0.992` (`r_flash`), `0.987` (`gz`), and `0.819` (`triad`) against `null_star`.

Table 2: Spatial patch-token (PatchCore max-patch, 42,000-patch bank, $k=5$) AUROC, $\text{TPR@5\%/1\%FPR}$, saturation-vetoed $\text{TPR@1\%FPR}$ (`v1%`), and $16\,\text{px}$ localization accuracy (`Loc`) on the $N = 10{,}000$ strictly disjoint split.

| Model (Grid) | SNR | `null_star` (`5%/1%`) | `r_flash` (`5%/1%/v1%/Loc`) | `impossible_gz` (`5%/1%/v1%/Loc`) | `triad` (`5%/1%/Loc`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| DINOv2 ($16\times 16$) | 40 | `0.514` (`7%/2%`) | `0.623` (`9%/2%/3%/44%`) | `0.499` (`6%/2%/3%/9%`) | `0.601` (`7%/2%/32%`) |
| | 100 | `0.520` (`8%/1%`) | `0.611` (`8%/2%/2%/35%`) | `0.508` (`7%/1%/2%/9%`) | `0.732` (`13%/3%/56%`) |
| | 250 | `0.530` (`7%/2%`) | `0.600` (`8%/1%/3%/29%`) | `0.510` (`7%/1%/2%/7%`) | `0.801` (`22%/5%/69%`) |
| DINOv2-L (`ToRGB`, $11\times 11$) | 40 | `0.498` (`5%/0%`) | `0.546` (`6%/1%/1%/33%`) | `0.509` (`4%/1%/1%/9%`) | `0.570` (`6%/1%/25%`) |
| | 100 | `0.475` (`4%/1%`) | `0.507` (`4%/1%/1%/16%`) | `0.500` (`3%/1%/1%/6%`) | `0.555` (`6%/1%/20%`) |
| | 250 | `0.468` (`5%/1%`) | `0.509` (`5%/1%/1%/9%`) | `0.509` (`5%/0%/1%/3%`) | `0.580` (`9%/1%/26%`) |
| AION-1 Base ($24\times 24$) | 40 | `0.554` (`4%/2%`) | `0.512` (`5%/2%/3%/26%`) | `0.525` (`4%/2%/2%/32%`) | `0.542` (`5%/2%/36%`) |
| | 100 | `0.696` (`8%/2%`) | `0.615` (`5%/2%/3%/52%`) | `0.632` (`5%/2%/2%/55%`) | `0.801` (`22%/6%/76%`) |
| | 250 | `0.734` (`10%/2%`) | `0.723` (`7%/2%/3%/67%`) | `0.676` (`5%/2%/3%/66%`) | `0.900` (`50%/15%/91%`) |
| Zoobot ($7\times 7$) | 40 | `0.486` (`4%/1%`) | `0.489` (`4%/1%/2%/8%`) | `0.486` (`4%/1%/1%/5%`) | `0.486` (`4%/1%/5%`) |
| | 100 | `0.507` (`4%/1%`) | `0.583` (`4%/1%/2%/47%`) | `0.500` (`4%/1%/2%/19%`) | `0.494` (`4%/1%/16%`) |
| | 250 | `0.679` (`4%/1%`) | `0.837` (`5%/1%/2%/86%`) | `0.730` (`5%/2%/2%/74%`) | `0.712` (`5%/1%/73%`) |
| AstroDINO ($12\times 12$) | 40 | `0.517` (`5%/1%`) | `0.864` (`46%/10%/30%/82%`) | `0.615` (`6%/1%/3%/52%`) | `0.508` (`5%/2%/16%`) |
| | 100 | `0.609` (`6%/1%`) | `0.980` (`92%/85%/89%/97%`) | `0.940` (`58%/4%/25%/95%`) | `0.678` (`7%/1%/62%`) |
| | 250 | `0.707` (`9%/1%`) | `0.993` (`98%/96%/97%/99%`) | `0.989` (`99%/71%/94%/99%`) | `0.902` (`35%/2%/88%`) |

The remaining four patch models expose sharp architectural trade-offs. Matching AstroDINO's 304M ViT-Large capacity and exact `ToRGB` stretch with DINOv2-Large (Patch) leaves performance at chance on both `r_flash` (`0.509`, `1%` vetoed $\text{TPR@1\%FPR}$) and `impossible_color_gz` (`0.509`, `1%`), proving that AstroDINO (Patch)'s `+0.48` AUROC and `+96` percentage-point $\text{TPR@1\%FPR}$ advantage stems strictly from astronomy-domain self-supervision. Scoring AION-1 Base's unpooled $24\times 24$ tokens reveals a striking split: AION-1 Base (Patch) scores lower on `r_flash` (`0.615 / 0.723`) and `impossible_color_gz` (`0.632 / 0.676`) than on `null_star` (`0.696 / 0.734`; matched-SNR `vs. null` $= 0.393\text{–}0.478$), confirming spectral insensitivity even without global pooling, yet achieves the strongest low-FPR sensitivity on multi-source spatial geometry (`triad`: `0.801` at $\text{SNR}=100$, `0.900` with `50%` $\text{TPR@5\%FPR}$, `15%` $\text{TPR@1\%FPR}$, `22%` vetoed $\text{TPR@1\%FPR}$, and `91%` localization at $\text{SNR}=250$; `vs. null` $= 0.806$). Zoobot (Patch) lifts $\text{SNR}=250$ `r_flash` to `0.837` (`86%` localization) but stalls at `1%–2%` $\text{TPR@1\%FPR}$ because its coarse $7\times 7$ map blurs point sources into background tails.

Finally, AstroDINO (Patch) exhibits tight hyperparameter and random-seed stability on the $N = 10{,}000$ split: sweeping nearest-neighbor count across $k \in \{1, 5, 10, 20\}$ changes `r_flash` $\text{SNR}=100$ AUROC by less than `0.0012` (`0.9792, 0.9803, 0.9800, 0.9791`), and building three independent 42,000-patch memory banks (seeds `42, 137, 2026`) yields standard deviations of only $\pm 0.0039$ ($\text{SNR}=40$), $\pm 0.0003$ ($\text{SNR}=100$), and $\pm 0.0008$ ($\text{SNR}=250$) on `r_flash`, and $\pm 0.0002, \pm 0.0038, \pm 0.0013$ on `impossible_color_gz`.

![AstroDINO Patch Heatmaps](figures/fig6_patch_heatmaps_astrodino.png)

### 4.3 Continuous Radial Sensitivity Profile ($0\text{–}56\,\text{px}$)

To map spatial blind spots continuously rather than at two isolated offsets, we evaluated all five global models plus AstroDINO (Patch) and AION-1 Base (Patch) across seven radial offsets $r \in \{0, 8, 16, 24, 34, 46, 56\}\,\text{px}$ at $\text{SNR} = 250$ ($N_{\text{inj}} = 250$ per radius; Figure 5).

![Radial Sensitivity Profile](figures/fig3_radial_sensitivity_profile.png)

Figure 5 reveals four distinct radial signatures tied directly to model architecture and training objective. First, AstroCLIP exhibits sharp Central-Fiber Attention Tunnel Vision: on `impossible_color_gz`, it peaks directly on the central galaxy core (`0.624` at $0\,\text{px}$, paired $\Delta z = 0.1376$, vs. `0.484` on `null_star`), declines monotonically across $8\text{–}16\,\text{px}$ (`0.598` to `0.549`), and flattens at pure chance (`0.517–0.532`) beyond $24\,\text{px}$ as $\Delta z$ plunges $11.9\times$ (and $13.6\times$ on `r_flash`, from `0.1086` to `0.0080`). Second, AstroDINO (Global) behaves in the exact opposite direction on the identical backbone: bright central host light masks $0\,\text{px}$ perturbations (`0.533`, $\Delta z = 0.0326$), while sensitivity surges off-center (`0.818` at $16\,\text{px}$, $\Delta z = 0.3654$ at $34\,\text{px}$, an $11.2\times$ increase). Third, supervised Zoobot (Global) peaks sharply in the host-galaxy disk annulus at $8\,\text{px}$ (`0.873` on `r_flash`, `0.728` on `gz`) where Galaxy Zoo morphology features concentrate, then decays monotonically to chance (`0.496 / 0.489`) by $56\,\text{px}$. Fourth, AstroDINO (Patch) rises from host-masked core values (`0.487 / 0.485` at $0\,\text{px}$) to a flat plateau of `0.954–0.997` (`r_flash`) and `0.959–0.990` (`gz`) across the entire field from $16$ to $56\,\text{px}$. By contrast, AION-1 Base (Patch) drops precipitously past $48\,\text{px}$ (`0.737` to `0.582` on `r_flash`; `0.787` to `0.594` on `gz`), directly marking the boundary of its $96\times 96$ codec crop.

### 4.4 Multi-Band Narrowband Flashes and Cosmic-Ray vs. Moffat-PSF Discrimination

A central concern for practical optical SETI deployment is whether an anomaly detector generalizes across filter bands and whether it distinguishes genuine seeing-matched astronomical point sources from single-pixel detector cosmic rays. Table 3 and Figure 6 report sensitivity across pure-$g$, pure-$r$, and pure-$z$ Moffat-PSF flashes alongside SNR-matched single-pixel $r$-band cosmic rays (`cosmic_ray_r_hit`) at $\text{SNR} = 40, 100,$ and $250$ ($N_{\text{inj}} = 250$).

![Multi-band Flashes and Cosmic-Ray Discrimination](figures/fig4_multiband_and_cosmic_ray.png)

Table 3: All-band narrowband flash sensitivity ($g, r, z$), single-pixel cosmic-ray response (`CR`), and direct Moffat-PSF flash versus cosmic-ray discrimination AUROC (`r vs. CR`) at $r = 34\,\text{px}$ ($N_{\text{inj}} = 250$).

| Model (SNR = 100 / 250) | $g$-only Flash | $r$-only Flash | $z$-only Flash | 1-px $r$ Cosmic Ray | Direct `r vs. CR` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Classical (Color Simplex) | `0.681 / 0.754` | `0.466 / 0.470` | `0.459 / 0.464` | `0.459 / 0.459` | `0.508 / 0.509` |
| DINOv2 (Patch, $16\times 16$) | `0.609 / 0.586` | `0.621 / 0.602` | `0.547 / 0.570` | `0.692 / 0.749` | `0.437 / 0.341` |
| AION-1 Base (Patch, $24\times 24$) | `0.549 / 0.664` | `0.613 / 0.709` | `0.639 / 0.740` | `0.494 / 0.491` | `0.619 / 0.714` |
| Zoobot (Patch, $7\times 7$) | `0.482 / 0.757` | `0.572 / 0.837` | `0.628 / 0.852` | `0.480 / 0.532` | `0.599 / 0.855` |
| AstroDINO (Patch, $12\times 12$) | `0.933 / 0.967` | `0.981 / 0.995` | `0.745 / 0.825` | `0.509 / 0.501` | `0.979 / 0.995` |

Two findings stand out. First, AstroDINO (Patch) maintains strong sensitivity across all three DECaLS bands: at $\text{SNR} = 100$ and $250$, it achieves `0.933` and `0.967` on pure-$g$ flashes, `0.981` and `0.995` on pure-$r$ flashes, and `0.745` and `0.825` on pure-$z$ flashes (with lower $z$-band AUROC physically expected because DECaLS contains real high-redshift $z$-band dropouts and red M dwarfs). Second, and most strikingly, AstroDINO (Patch) achieves near-perfect automatic cosmic-ray rejection without any explicit real/bogus classifier: single-pixel $r$-band cosmic rays score strictly at chance (`0.500, 0.509, 0.501` across $\text{SNR} = 40, 100, 250$), yielding a direct Moffat-PSF flash versus cosmic-ray discrimination AUROC of `0.861` ($\text{SNR}=40$), `0.979` ($\text{SNR}=100$), and `0.995` ($\text{SNR}=250$). Generalist DINOv2 (Patch) exhibits the exact opposite behavior: it flags single-pixel cosmic rays (`0.658, 0.692, 0.749`) more strongly than seeing-matched optical flashes (`0.610, 0.621, 0.602`), yielding inverted discrimination AUROCs of `0.472, 0.437,` and `0.341`. Because AstroDINO was self-supervised directly on real DECaLS cutouts containing authentic single-pixel cosmic rays, its patch manifold absorbs 1-pixel spikes as in-distribution background noise while isolating spatially coherent, seeing-matched monochromatic point sources.

### 4.5 Discrete Image Codec Signal Erasure in AION-1

To diagnose AION-1's weak performance on narrowband flashes across bands, we encoded and decoded 50 paired cutouts per class at $\text{SNR} = 40, 100,$ and $250$ through AION-1's discrete `ImageCodec` (Figure 7) and measured projected aperture flux survival and 3-band color cosine fidelity within a $6\,\text{px}$ radius.

![AION-1 Discrete ImageCodec Signal Erasure](figures/fig5_aion_codec_erasure.png)

Every $r = 34\,\text{px}$ injection falls `100%` inside AION-1's $96\times 96$ crop, ruling out FOV clipping. Instead, the discrete codebook acts as a band-selective astrophysical denoiser. Single-pixel cosmic rays are completely annihilated (`flux_survival = 0.00` across all SNRs), which is advantageous for artifact suppression. However, the exact same quantization bottleneck erases `73%–79%` of pure-$g$ Moffat-PSF flashes (`flux_survival = 0.27, 0.26, 0.21` at $\text{SNR} = 40, 100, 250$) and `79%–85%` of pure-$r$ flashes (`flux_survival = 0.15, 0.21, 0.20`; spectral cosine fidelity collapses to `0.324, 0.493, 0.571`, vs. `0.996` on `null_star`) before the transformer processes a single token. By contrast, pure-$z$ flashes survive cleanly (`flux_survival = 1.01, 0.86, 0.70`; $\cos = 1.000$) because red high-redshift $z$-only dropouts are abundant in DECaLS training imagery. Equally importantly, `impossible_color_gz` survives the codec intact (`flux_survival = 0.89, 0.98, 0.93`; $\cos = 0.998$), yet AION-1 Base (Patch) still scores it below `null_star` (`0.676` vs. `0.734`, Table 2), demonstrating that AION-1's spectral blind spot stems from both discrete codebook erasure (for $g$ and $r$ flashes) and brightness- and geometry-dominated encoder tokens (for `impossible_color_gz`).

---

## 5. Discussion, Limitations, and Recommendations

Our controlled $N = 10{,}000$ benchmark demonstrates that domain-specific astronomy pretraining neither universally helps nor universally hurts optical technosignature discovery; rather, sensitivity is governed by the specific coupling between training objective, tokenization, and spatial pooling. Our findings refine earlier unlabeled survey evaluations (Ronceray et al., 2026): suppressing artifact-heavy tails via central-fiber contrastive alignment (AstroCLIP) or discrete tokenization (AION-1) carries measurable blind spots for non-astrophysical optical signals, whereas continuous image-only astronomy self-supervision (AstroDINO) paired with spatial patch-token scoring (PatchCore) simultaneously achieves `0.995` automatic rejection of single-pixel cosmic rays and `0.986–0.996` AUROC (`89%–97%` $\text{TPR@1\%FPR}$) on seeing-matched monochromatic and non-thermal optical anomalies.

For practical survey deployment, three design principles follow directly from these measurements. First, align model specialization to spatial scope: central-fiber contrastive embeddings such as AstroCLIP should be reserved for host-nuclear anomalies within the spectroscopic aperture ($r \lesssim 8\,\text{px}$), not wide-field searches. Second, audit discrete image tokenizers before deploying omnimodal foundation models for SETI: codecs trained on natural sky distributions can silently erase narrowband optical beacons in $g$ and $r$ prior to attention, while AION-1 Base (Patch) remains a strong complementary detector specifically for multi-source spatial geometry (`triad` $= 0.900$, `91%` localization). Third, pair continuous image-only astronomy SSL (AstroDINO) with PatchCore cosine $k$-NN and a lightweight saturation/bleed veto: this pipeline requires zero retraining, runs efficiently on consumer hardware, localizes anomalies to within $16\,\text{px}$ in `97%–99%` of detections at $\text{SNR} \ge 100$, and delivers `82%–94%` recall even at `0.2%` FPR.

Several limitations motivate future extensions. First, we evaluated AstroCLIP's image encoder unimodally to reflect wide-field imaging surveys where optical spectra exist for fewer than `1%` of imaged objects. When a paired DESI spectrum is available for the central target, cross-modal image–spectrum misalignment ($1 - \cos(z_{\text{img}}, z_{\text{spec}})$) may provide additional sensitivity to on-galaxy ($0\,\text{px}$) nuclear anomalies; however, because AstroCLIP's image embedding shifts $11.9\times\text{–}13.6\times$ less off-center than at $0\,\text{px}$, cross-modal scoring cannot overcome Central-Fiber Attention Tunnel Vision in the outer field. Second, because DECaLS $g, r,$ and $z$ exposures are often acquired on separate nights (Dey et al., 2019), moving Solar System asteroids produce single-band point sources in coadded images that visually mimic monochromatic flashes; operational optical SETI pipelines must pair AstroDINO (Patch) triage with single-exposure verification and Minor Planet Center ephemeris cross-matching. Third, extending this linear-flux injection benchmark to six-band ($ugrizy$) Rubin/LSST coadds and multi-epoch difference cutouts (Ivezić et al., 2019; Davenport et al., 2025)—directly auditing upstream real/bogus CNNs (Duev et al., 2019) and autoregressive backbones such as AstroPT (Smith et al., 2024)—is a natural next step toward quantitative upper limits in next-generation optical technosignature surveys.

---

## Acknowledgments

This work uses imaging and spectroscopic data products from the DESI Legacy Imaging Surveys and the Dark Energy Spectroscopic Instrument (DESI), distributed via the public `EiffL/AstroCLIP` benchmark dataset (Parker et al., 2024). The Legacy Surveys consist of three individual and complementary projects: the Dark Energy Camera Legacy Survey (DECaLS; Proposal ID #2014B-0404; PIs: David Schlegel and Arjun Dey), the Beijing-Arizona Sky Survey (BASS; NOAO Prop. ID #2015A-0801; PIs: Zhou Xu and Xiaohui Fan), and the Mayall $z$-band Legacy Survey (MzLS; Prop. ID #2016A-0453; PI: Arjun Dey). DECaLS, BASS, and MzLS together include data obtained, respectively, at the Blanco telescope, Cerro Tololo Inter-American Observatory, NSF's NOIRLab; the Bok telescope, Steward Observatory, University of Arizona; and the Mayall telescope, Kitt Peak National Observatory, NOIRLab. The Legacy Surveys project is honored to be permitted to conduct astronomical research on Iolkam Du'ag (Kitt Peak), a mountain with particular significance to the Tohono O'odham Nation. DESI is supported by the U.S. Department of Energy, Office of Science, Office of High-Energy Physics, under Contract No. DE-AC02-05CH11231, and by the National Energy Research Scientific Computing Center, a DOE Office of Science User Facility under the same contract.

## Software and Data Availability

This research made use of NumPy (Harris et al., 2020), SciPy (Virtanen et al., 2020), scikit-learn (Pedregosa et al., 2011), PyTorch (Paszke et al., 2019), timm (Wightman, 2019), and Matplotlib (Hunter, 2007). All benchmark code, deterministic injection seeds, evaluation scripts, and plotting scripts are publicly available under an open-source license at https://github.com/orchardbirds/astro-technosig-bench. All pretrained model checkpoints and DECaLS cutouts are publicly hosted on Hugging Face (`EiffL/AstroCLIP`, `polymathic-ai/astrodino`, `polymathic-ai/astroclip`, `polymathic-ai/aion-base`, and `mwalmsley/zoobot-encoder-convnext_nano`).

---

## References

Brzycki, B., Siemion, A. P. V., de Pater, I., et al. (2022). Setigen: Simulating Radio Technosignatures for the Search for Extraterrestrial Intelligence. *The Astronomical Journal*, 163(5), 222.

Davenport, J. R. A., et al. (2025). Technosignature Searches of Interstellar Objects. *arXiv preprint* arXiv:2508.16825.

DESI Collaboration, Adame, A. G., Aguilar, J., et al. (2024). The Early Data Release of the Dark Energy Spectroscopic Instrument. *The Astronomical Journal*, 168(2), 58.

Dey, A., Schlegel, D. J., Lang, D., et al. (2019). Overview of the DESI Legacy Imaging Surveys. *The Astronomical Journal*, 157(5), 168.

Duev, D. A., Mahabal, A., Masci, F. J., et al. (2019). Real-bogus classification for the Zwicky Transient Facility using deep learning. *Monthly Notices of the Royal Astronomical Society*, 489(3), 3582–3590.

Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R., Brendel, W., Bethge, M., & Wichmann, F. A. (2020). Shortcut learning in deep neural networks. *Nature Machine Intelligence*, 2, 665–673.

Gómez, P., Ruhberg, L. E., Nardone, M. T., & O'Ryan, D. (2025). AnomalyMatch: Discovering Rare Objects of Interest with Semi-supervised and Active Learning. *arXiv preprint* arXiv:2505.03509.

Harris, C. R., Millman, K. J., van der Walt, S. J., et al. (2020). Array programming with NumPy. *Nature*, 585, 357–362.

Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering*, 9(3), 90–95.

Ivezić, Ž., Kahn, S. M., Tyson, J. A., et al. (2019). LSST: From Science Drivers to Reference Design and Anticipated Data Products. *The Astrophysical Journal*, 873(2), 111.

Lesnikowski, A., Bickel, V. T., & Angerhausen, D. (2020). Unsupervised Distribution Learning for Lunar Surface Anomaly Detection. *arXiv preprint* arXiv:2001.04634.

Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation Forest. *Proceedings of the Eighth IEEE International Conference on Data Mining (ICDM)*, 413–422.

Lochner, M., & Bassett, B. A. (2021). Astronomaly: Personalised active anomaly detection in astronomical data. *Astronomy and Computing*, 36, 100481.

Lupton, R., Blanton, M. R., Fekete, G., Hogg, D. W., O'Mullane, W., Szalay, A., & Wherry, N. (2004). Preparing Red-Green-Blue Images from CCD Data. *Publications of the Astronomical Society of the Pacific*, 116(816), 133–137.

Ma, P. X., Ng, C., Rizk, L., et al. (2023). A deep-learning search for technosignatures of 820 nearby stars. *Nature Astronomy*, 7, 492–502.

Moffat, A. F. J. (1969). A Theoretical Investigation of Focal Stellar Images in the Photographic Emulsion and Application to Photographic Photometry. *Astronomy and Astrophysics*, 3, 455–461.

Oquab, M., Darcet, T., Moutakanni, T., et al. (2024). DINOv2: Learning Robust Visual Features without Supervision. *Transactions on Machine Learning Research (TMLR)*.

O'Ryan, D., & Gómez, P. (2025). Identifying Astrophysical Anomalies in 99.6 Million Cutouts from the Hubble Legacy Archive Using AnomalyMatch. *arXiv preprint* arXiv:2505.03508.

Parker, L., Lanusse, F., Golkar, S., et al. (2024). AstroCLIP: A Cross-Modal Foundation Model for Galaxies. *Monthly Notices of the Royal Astronomical Society*, 531(4), 4990–5011.

Parker, L., Lanusse, F., Shen, J., et al. (2025). AION-1: Omnimodal Foundation Model for Astronomical Sciences. *arXiv preprint* arXiv:2510.17960.

Paszke, A., Gross, S., Massa, F., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. *Advances in Neural Information Processing Systems (NeurIPS)*, 32.

Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

Ronceray, M., Huertas-Company, M., Chanson, A., Siudek, M., Preto, A., Smith, M. J., Zoubian, J., & Bonini, C. (2026). Benchmarking Foundation Models for Unsupervised Discovery in Large Multimodal Astrophysical Datasets. *ICLR 2026 Workshop on Foundation Models for Science (FM4Science)*.

Roth, K., Pemula, L., Zepeda, J., Schölkopf, B., Brox, T., & Gehler, P. (2022). Towards Total Recall in Industrial Anomaly Detection. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 14318–14328.

Sheikh, S. Z. (2020). Nine axes of merit for technosignature searches. *International Journal of Astrobiology*, 19(3), 237–243.

Smith, M. J., Roberts, R. J., Angeloudi, E., & Huertas-Company, M. (2024). AstroPT: Scaling Large Observation Models for Astronomy. *arXiv preprint* arXiv:2405.14930.

Suazo, M., Zackrisson, E., Mahto, P. K., et al. (2024). Project Hephaistos – II. Dyson sphere candidates from Gaia DR3, 2MASS, and WISE. *Monthly Notices of the Royal Astronomical Society*, 531(1), 695–707.

Sun, Y., Ming, Y., Zhu, X., & Li, Y. (2022). Out-of-Distribution Detection with Deep Nearest Neighbors. *Proceedings of the 39th International Conference on Machine Learning (ICML)*, PMLR 162, 20827–20840.

Tellis, N. K., & Marcy, G. W. (2017). A Search for Laser Emission with Megawatt Thresholds from 5600 FGKM Stars. *The Astronomical Journal*, 153(6), 251.

Villarroel, B., Soodla, J., Comerón, S., et al. (2020). The Vanishing & Appearing Sources during a Century of Observations Project. I. USNO Objects Missing in Modern Sky Surveys and Follow-up Observations of a "Missing Star". *The Astronomical Journal*, 159(1), 8.

Virtanen, P., Gommers, R., Oliphant, T. E., et al. (2020). SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python. *Nature Methods*, 17, 261–272.

Walmsley, M., Lintott, C., Géron, T., et al. (2022). Galaxy Zoo DECaLS: Detailed visual morphology measurements from volunteers and deep learning for 314,000 galaxies. *Monthly Notices of the Royal Astronomical Society*, 509(3), 3966–3988.

Wightman, R. (2019). PyTorch Image Models (timm). *GitHub repository*, https://github.com/huggingface/pytorch-image-models.

Wright, J. T., Kanodia, S., & Lubar, E. G. (2018). How Much SETI Has Been Done? Finding Needles in the n-Dimensional Cosmic Haystack. *The Astronomical Journal*, 156(6), 260.
