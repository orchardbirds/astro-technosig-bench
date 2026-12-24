# astro-technosig-bench

A controlled, physics-based synthetic injection and sensitivity benchmark for evaluating **optical technosignature & non-astrophysical anomaly detection** across astronomy and generalist vision foundation models.

> **Full $N = 10{,}000$ OJA/arXiv Manuscript:** Download the compiled two-column journal PDF in [**docs/paper.pdf**](docs/paper.pdf), read the Markdown edition in [**docs/paper.md**](docs/paper.md), or inspect the LaTeX/BibTeX source in [**docs/paper.tex**](docs/paper.tex) and [**docs/references.bib**](docs/references.bib).

## Research Question

Recent astronomy foundation models (**AstroDINO**, **AstroCLIP**, **AION-1**, **Zoobot**) excel at finding *natural* astrophysical rarities (gravitational lenses, merging galaxies, active galactic nuclei) while suppressing "artifact-like" outliers in sky survey images.

For optical SETI and technosignature discovery, this raises an open question:

> **Do domain-specific astronomy foundation models outperform generalist vision models (like DINOv2) on non-astrophysical anomalies—or do their learned invariances accidentally suppress optical technosignatures along with instrumental artifacts?**

We answer this empirically across a **5-rung specialization ladder** evaluated on the exact same linear-flux DECaLS multi-band (`g, r, z`) cutouts (`EiffL/AstroCLIP`):

1. **Vanilla DINOv2 (`vitb14`)** — natural-image self-supervised ViT baseline
2. **AstroDINO (`ViT-L/12`)** — DINOv2 self-supervised on DECaLS astronomy images
3. **AstroCLIP** — AstroDINO aligned contrastively to DESI central-fiber optical spectra
4. **AION-1 (`aion-base`)** — omnimodal astronomy foundation model on raw linear flux
5. **Zoobot (`convnext_nano`)** — supervised Galaxy Zoo morphology backbone

---

## Key Empirical Findings (Pilot Benchmark, $N_{\text{ref}}=1500$, $N_{\text{bg}}=500$, $N_{\text{inj}}=100$ per cell)

1. **Contrastive spectrum alignment (`AstroDINO` $\rightarrow$ `AstroCLIP`) causes catastrophic off-center blindness:**
   `AstroDINO` and `AstroCLIP` share the exact same `ViT-L/12` backbone and `ToRGB` preprocessing—differing only by `AstroCLIP`'s spectrum-aligned cross-attention head. Yet on off-center injections (`34 px`, SNR = 250), `AstroCLIP` collapses from **`0.848` $\rightarrow$ `0.528`** on `impossible_color_gz` (paired embedding shift $\Delta z$ vs. `null_star` drops from **`12.03×` $\rightarrow$ `0.79×`**) and from **`0.674` $\rightarrow$ `0.518`** on `monochromatic_r_flash`.
2. **Causal proof of Central-Fiber Attention Tunnel Vision (`0 px` vs. `34 px`):**
   Moving an injection from the dark outer field (`34 px`) directly onto the bright central galaxy (`0 px`) *hurts* `DINOv2`, `AstroDINO`, and `AION-1` (the bright host masks the added flux), yet causes **`AstroCLIP` to flip from dead last off-center (`0.515` / `0.533`) to #1 overall on-galaxy (`0.571` / `0.652`, `null_star = 0.502`)**. Because `AstroCLIP` aligns images to the central DESI optical fiber, its cross-attention head focuses exclusively on the central galaxy core and discards field-of-view anomalies.
3. **Global pooling dilutes localized anomalies below SNR = 40—spatial patch-token scoring (`PatchCore`) rescues detection:**
   Every global-embedding model (`CLS` / mean-pool) sits near random chance (`AUROC = 0.49–0.57`) at SNR $\le 40$. Switching to **max-patch $k$-NN scoring on spatial tokens** (24,000-patch reference bank) rockets **`AstroDINO-Patch` (`12×12`)** from `0.542` $\rightarrow$ **`0.864` AUROC at SNR = 40** (`null_star = 0.509`), **`0.983` AUROC with `97.0%` spatial localization accuracy at SNR = 100**, and **`0.996` / `0.984` / `0.832` AUROC at SNR = 250** across monochromatic flashes, impossible colors, and geometric triads. Skipping global average pooling on **`Zoobot-Patch` (`7×7`)** similarly boosts `monochromatic_r_flash` (SNR 250) from `0.584` $\rightarrow$ **`0.822` AUROC** (`84.0%` localization).
4. **Generalist vs. domain SSL trade-off:**
   In global embeddings, generalist **DINOv2** takes #1 on `monochromatic_r_flash` (`0.685`), beating `AION-1` (`0.575`), `Zoobot` (`0.584`), and `AstroCLIP` (`0.518`). Once switched to spatial patch tokens, **unsupervised astronomy SSL (`AstroDINO-Patch`)** dominates all classes because it learns the true DECaLS multi-band color manifold without a central-object alignment bottleneck.

---

## Results & Figures

### 1. Specialization Ladder: Global Pooling vs. Spatial Patch Tokens
![Specialization Ladder AUROC](docs/figures/fig1_specialization_ladder_auroc.png)

#### Global Embedding $k$-NN Cosine AUROC (Off-Center `34 px`, SNR = 250)

| Model | `null_star` (Control) | `monochromatic_r_flash` | `impossible_color_gz` | `offcenter_geometric_triad` |
| :--- | :---: | :---: | :---: | :---: |
| **1. DINOv2** *(Generalist SSL)* | `0.473` | **`0.685`** *(2.35× $\Delta z$)* | `0.580` *(1.68×)* | `0.648` *(2.16×)* |
| **2. AstroDINO** *(Astro SSL)* | `0.625` | `0.674` *(1.36×)* | **`0.848`** *(**12.03×** $\Delta z$)* | `0.654` *(2.10×)* |
| **3. AstroCLIP** *(Astro Contrastive)* | `0.531` | `0.518` *(0.70×)* | `0.528` *(0.79×)* | `0.537` *(1.78×)* |
| **4. AION-1 Base** *(Astro Omnimodal)* | `0.557` | `0.575` *(1.01×)* | `0.549` *(0.96×)* | **`0.660`** *(**3.60×** $\Delta z$)* |
| **5. Zoobot** *(Astro Supervised)* | `0.536` | `0.584` *(1.99×)* | `0.533` *(0.82×)* | `0.571` *(2.08×)* |

#### Spatial Patch-Token (`PatchCore` Max-Patch) AUROC & Localization

| Model (Patch Grid) | `null_star` (SNR 40 / 250) | `monochromatic_r_flash` (SNR 40 / 100 / 250) | `impossible_color_gz` (SNR 40 / 100 / 250) | `offcenter_geometric_triad` (SNR 100 / 250) | Loc. Acc @16px (`r_flash`, SNR 100) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DINOv2-Patch** (`16×16`) | `0.519` / `0.504` | `0.606` / `0.590` / `0.575` | `0.495` / `0.505` / `0.499` | `0.658` / `0.673` | `31.0%` |
| **Zoobot-Patch** (`7×7`) | `0.494` / `0.667` | `0.495` / `0.607` / `0.822` | `0.495` / `0.515` / `0.791` | `0.500` / `0.664` | `50.0%` |
| **AstroDINO-Patch** (`12×12`) | `0.509` / `0.658` | **`0.864`** / **`0.983`** / **`0.996`** | **`0.589`** / **`0.942`** / **`0.984`** | `0.619` / **`0.832`** | **`97.0%`** |

### 2. Signal Survival (Paired Embedding Shift $\Delta z$)
![Signal Survival Delta-z](docs/figures/fig2_signal_survival_delta_z.png)

### 3. Mechanism Proof: On-Galaxy (`0 px`) vs. Off-Center (`34 px`)
![Offset Mechanism Ablation](docs/figures/fig3_offset_mechanism_ablation.png)

| Model (SNR = 250, Tightened Point-Source PSF) | `null_star` (`0` / `34 px`) | `monochromatic_r_flash` (`0` / `34 px`) | `impossible_color_gz` (`0` / `34 px`) |
| :--- | :---: | :---: | :---: |
| **1. DINOv2** | `0.480` / `0.489` | `0.472` / **`0.669`** | `0.474` / `0.588` |
| **2. AstroDINO** | `0.516` / `0.605` | `0.538` / `0.642` | `0.551` / **`0.807`** |
| **3. AstroCLIP** | `0.502` / `0.535` | **`0.571`** / `0.515` | **`0.652`** / `0.533` |
| **4. AION-1 Base** | `0.504` / `0.555` | `0.515` / `0.569` | `0.506` / `0.542` |
| **5. Zoobot** | `0.531` / `0.529` | `0.542` / `0.561` | `0.578` / `0.521` |

### 4. Spatial Patch-Token Localization Heatmaps (`AstroDINO-Patch`)
![AstroDINO Patch Heatmaps](docs/figures/fig4_patch_heatmaps_astrodino.png)

### 5. Physics-Clean Synthetic Injections Across SNR
All injections operate strictly in **linear sky-subtracted flux units (DECaLS nanomaggies)** using sub-pixel oversampled 2D **Moffat PSFs** ($\beta=3.0$), per-cutout empirical sky noise ($\sigma_{\text{sky}}$ via border MAD), exact matched-filter SNR calibration, and DECam coadd Poisson shot noise before each model's native preprocessing:

![Synthetic Injection SNR Sweep](docs/figures/fig0_snr_sweep_cutouts.png)

---

## Project Layout

```text
astro-technosig-bench/
├── configs/
│   └── default.yaml                   # Dataset, SNR sweep, and model configuration
├── docs/figures/                      # Publication figures embedded in README
├── scripts/
│   ├── 01_inspect_data.py             # Verify MPS/CUDA & stream DECaLS sample
│   ├── 02_cache_pilot_data.py         # Cache 2,000 real DECaLS cutouts & empirical stats
│   ├── 03_verify_injector.py          # Render visual contact sheets & SNR sweeps
│   ├── 04_build_benchmark_set.py      # Build deterministic 1,600-cutout paired test set
│   ├── 05_extract_embeddings.py       # Extract & cache frozen embeddings (MPS/CUDA)
│   ├── 06_evaluate_benchmark.py       # Global k-NN / IsoForest AUROC & Delta-z metrics
│   ├── 07_patch_anomaly_eval.py       # Online PatchCore spatial-token scoring & heatmaps
│   ├── 08_offset_mechanism_ablation.py# On-galaxy (0 px) vs. off-center (34 px) ablation
│   └── 09_make_paper_figures.py       # Generate final summary plots in docs/figures/
├── src/astro_technosig_bench/
│   ├── data.py                        # Streaming EiffL/AstroCLIP loader
│   ├── device.py                      # Unified Apple Silicon MPS / CUDA / CPU helper
│   ├── eval.py                        # Paired Delta-z, k-NN, IsoForest, Recall@K metrics
│   ├── injector.py                    # Moffat-PSF + Poisson-noise synthetic injector
│   ├── models.py                      # Exact frozen loaders for all 5 model rungs
│   └── viz.py                         # Lupton arcsinh DECaLS RGB visualization
└── tests/
    └── test_injector.py               # Unit tests for PSF, SNR math, and injection classes
```

## Reproducing End-to-End (Apple Silicon M3 16 GB or Single NVIDIA GPU)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,models]"
pip install polymathic-aion

# 1. Cache 2,000 real DECaLS cutouts & verify injections
python scripts/02_cache_pilot_data.py --n-samples 2000
python scripts/03_verify_injector.py
python scripts/04_build_benchmark_set.py

# 2. Extract frozen embeddings across all 5 rungs
for m in dinov2_vitb14 astrodino astroclip aion_base zoobot_convnext_nano; do
  python scripts/05_extract_embeddings.py --model "$m"
done

# 3. Evaluate global ladder, spatial patch tokens, and offset mechanism
python scripts/06_evaluate_benchmark.py
python scripts/07_patch_anomaly_eval.py --models dinov2_vitb14 zoobot_convnext_nano astrodino
python scripts/08_offset_mechanism_ablation.py
python scripts/09_make_paper_figures.py
```
