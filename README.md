# astro-technosig-bench

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25708319.svg)](https://doi.org/10.5281/zenodo.25708319)

**Optical Technosignature Blind Spots in Pretrained Astronomy Foundation Models**

A controlled, linear-flux synthetic injection-recovery benchmark ($N = 10{,}000$ real DECaLS cutouts) evaluating optical technosignature and non-astrophysical anomaly detection across pretrained astronomy and generalist vision foundation models.

> **Manuscript & Submission Package:** Download the compiled two-column journal PDF in [**docs/paper.pdf**](docs/paper.pdf), read the Markdown edition in [**docs/paper.md**](docs/paper.md), or inspect the LaTeX/BibTeX source in [**docs/paper.tex**](docs/paper.tex), [**docs/references.bib**](docs/references.bib), and [**docs/arxiv_submission.tar.gz**](docs/arxiv_submission.tar.gz).  
> **Author:** Daniel Timbrell ([ORCID: 0009-0003-6718-7455](https://orcid.org/0009-0003-6718-7455)) · **Archival Release:** [`v1.0.0` (DOI: 10.5281/zenodo.25708319)](https://doi.org/10.5281/zenodo.25708319)

---

## Research Question

Pretrained astronomy foundation models (**AstroDINO**, **AstroCLIP**, **AION-1**, **Zoobot**) excel at surfacing *natural* astrophysical rarities (gravitational lenses, mergers, active galactic nuclei) while suppressing artifact-heavy image tails in wide-field optical surveys. For optical SETI and technosignature discovery, this raises an open empirical question:

> **Do the learned invariances of astronomy foundation models inadvertently suppress non-astrophysical optical technosignatures alongside instrumental artifacts?**

We evaluate a **five-rung specialization ladder** plus two controls on the exact same linear-flux DECaLS multi-band (`g, r, z`) cutouts (`EiffL/AstroCLIP`) using strictly disjoint splits ($N_{\text{ref}} = 7{,}000$, $N_{\text{bg}} = 2{,}500$, $N_{\text{inj}} = 500$ per cell, zero host-galaxy overlap):

0. **Classical (Color Simplex)** — unsupervised PSF-peak flux-fraction $k$-NN ($137{,}690$ reference peaks)
1. **DINOv2 (`vitb14`, 86M)** — generalist natural-image self-supervised ViT
1b. **DINOv2-Large (`vitl14`, 304M, exact `ToRGB`)** — parameter- and stretch-matched generalist control
2. **AstroDINO (`ViT-L/12`, 304M)** — image-only astronomy SSL on DECaLS
3. **AstroCLIP** — identical AstroDINO ViT-L/12 aligned contrastively to DESI central-fiber optical spectra
4. **AION-1 Base (`aion-base`, 300M)** — omnimodal astronomy foundation model on raw linear nanomaggies (`ImageCodec`)
5. **Zoobot (`convnext_nano`, 15M)** — supervised Galaxy Zoo morphology backbone

---

## Key Empirical Findings ($N = 10{,}000$ Strictly Disjoint Benchmark)

1. **Contrastive spectrum alignment induces Central-Fiber Attention Tunnel Vision (`AstroDINO` $\rightarrow$ `AstroCLIP`):**
   Sharing the identical ViT-L/12 backbone and `ToRGB` stretch, adding `AstroCLIP`'s DESI-aligned cross-attention head collapses off-center (`34 px`, `SNR = 250`) AUROC on `impossible_color_gz` from **`0.775` $\rightarrow$ `0.499`** (`0%` `TPR@1%FPR`). A continuous radial sweep (`0` to `56 px`) proves a clean double dissociation: `AstroCLIP` peaks on the central galaxy core (`0.624` at `0 px`, $\Delta z$ plunging `11.9×–13.6×` by `34 px`), whereas `AstroDINO` grows `11.2×` in $\Delta z$ off-center.
2. **Discrete tokenization causes band-selective Codebook Signal Erasure (`AION-1`):**
   Auditing `AION-1`'s `ImageCodec` (`96×96` FOV) shows `100%` erasure of single-pixel cosmic rays, **`73%–79%`** flux loss on pure-$g$ flashes, and **`79%–85%`** flux loss on pure-$r$ flashes (preserving only $z$-band dropouts naturally abundant in DECaLS). Even on unpooled `24×24` tokens, `AION-1 Base (Patch)` remains spectrally insensitive (`impossible_color_gz = 0.676` vs. `null_star = 0.734`) while excelling on multi-source spatial geometry (**`offcenter_geometric_triad = 0.900`**, `15%` `TPR@1%FPR`, `91%` localization).
3. **Spatial patch-token scoring (`PatchCore`) on `AstroDINO` rescues low-SNR & low-FPR detection:**
   Scoring `AstroDINO`'s `12×12` spatial tokens (`42,000`-patch memory bank, cosine $k$-NN) lifts `monochromatic_r_flash` to **`0.864`** at `SNR = 40` and **`0.980–0.993`** at `SNR = 100–250` (`85%–96%` `TPR@1%FPR`, `97%–99%` localization within `16 px`), while holding `null_star` flat at `1%` `TPR@1%FPR`. Adding a simple `1,500σ` saturation veto (`7.5%` of real cutouts) reaches **`0.986–0.996` AUROC** (**`89%–97%` `TPR@1%FPR`**, **`82%–94%` `TPR@0.2%FPR`**)—vs. `0.509` (`1%` `TPR@1%FPR`) for parameter- and stretch-matched `DINOv2-Large (Patch)`. Results are invariant across $k \in \{1, 5, 10, 20\}$ (`< 0.0012` AUROC range) and 3 independent memory-bank seeds (`±0.0003–0.0039`).
4. **Automatic cosmic-ray rejection vs. seeing-matched laser beacons:**
   `AstroDINO (Patch)` ignores 1-pixel $r$-band cosmic rays at pure chance (**`0.501` AUROC** at `SNR = 250`) while detecting seeing-matched Moffat-PSF flashes across all three bands (**`g = 0.967`, `r = 0.995`, `z = 0.825`**), separating real PSF-matched optical flashes from SNR-matched cosmic rays at **`0.995` AUROC**—the exact inverse of generalist `DINOv2 (Patch)`, which flags cosmic rays (`0.749`) more strongly than optical flashes (`0.602`, separation `0.341`).

---

## Results & Figures

### 1. Specialization Ladder: Global Pooling vs. Spatial Patch Tokens ($N = 10{,}000$)
![Specialization Ladder AUROC](docs/figures/fig1_specialization_ladder_auroc.png)

#### Global Embedding $k$-NN Cosine AUROC (`r = 34 px`, `SNR = 250`, Disjoint `N_bg = 2,500` vs. `N_inj = 500`)

| Model (Rung) | `null_star` | `r_flash` [95% CI] | `impossible_gz` [95% CI] | `triad` [95% CI] | `TPR@1%FPR` (`r` / `gz`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 0. Classical (Color Simplex) | `0.474` | `0.484` `[.457, .514]` | **`0.790`** `[.769, .809]` | `0.427` `[.400, .458]` | `0%` / `0%` |
| 1. DINOv2 (`vitb14`) | `0.486` | **`0.671`** `[.647, .694]` | `0.591` `[.567, .616]` | **`0.683`** `[.662, .704]` | `1%` / `1%` |
| 1b. DINOv2-Large (`ToRGB`) | `0.416` | `0.616` `[.592, .641]` | `0.580` `[.555, .607]` | `0.611` `[.586, .636]` | `1%` / `1%` |
| 2. AstroDINO | `0.572` | `0.621` `[.593, .646]` | `0.775` `[.749, .798]` | `0.636` `[.609, .662]` | `2%` / **`30%`** |
| 3. AstroCLIP | `0.498` | `0.471` `[.444, .499]` | `0.499` `[.471, .527]` | `0.530` `[.503, .558]` | `1%` / `0%` |
| 4. AION-1 Base | `0.558` | `0.570` `[.543, .599]` | `0.541` `[.514, .569]` | `0.659` `[.635, .683]` | `2%` / `2%` |
| 5. Zoobot | `0.547` | `0.584` `[.557, .609]` | `0.533` `[.505, .560]` | `0.615` `[.589, .638]` | `1%` / `1%` |

#### Spatial Patch-Token (`PatchCore` Max-Patch, `42,000`-Patch Bank, `k = 5`, `SNR = 250`)

| Model (Grid) | `null_star` (`TPR@1%`) | `r_flash` (`TPR@1%` / Veto `1%` / `Loc`) | `impossible_gz` (`TPR@1%` / Veto `1%` / `Loc`) | `triad` (`TPR@1%` / `Loc`) |
| :--- | :---: | :---: | :---: | :---: |
| DINOv2 (`16×16`) | `0.530` (`2%`) | `0.600` (`1%` / `3%` / `29%`) | `0.510` (`1%` / `2%` / `7%`) | `0.801` (`5%` / `69%`) |
| DINOv2-Large (`ToRGB`, `11×11`) | `0.468` (`1%`) | `0.509` (`1%` / `1%` / `9%`) | `0.509` (`0%` / `1%` / `3%`) | `0.580` (`1%` / `26%`) |
| AION-1 Base (`24×24`) | `0.734` (`2%`) | `0.723` (`2%` / `3%` / `67%`) | `0.676` (`2%` / `3%` / `66%`) | `0.900` (**`15%`** / **`91%`**) |
| Zoobot (`7×7`) | `0.679` (`1%`) | `0.837` (`1%` / `2%` / `86%`) | `0.730` (`2%` / `2%` / `74%`) | `0.712` (`1%` / `73%`) |
| **AstroDINO (`12×12`)** | `0.707` (`1%`) | **`0.993`** (**`96%`** / **`97%`** / **`99%`**) | **`0.989`** (**`71%`** / **`94%`** / **`99%`**) | **`0.902`** (`2%` / `88%`) |

### 2. Continuous Radial Sensitivity Profile (`0` to `56 px`, `SNR = 250`)
![Radial Sensitivity Profile](docs/figures/fig3_radial_sensitivity_profile.png)

### 3. Multi-Band Flashes (`g, r, z`) & Cosmic-Ray vs. Moffat-PSF Discrimination
![Multi-band Flashes and Cosmic-Ray Discrimination](docs/figures/fig4_multiband_and_cosmic_ray.png)

### 4. AION-1 Discrete `ImageCodec` Multi-Band Signal Survival Audit
![AION-1 Discrete ImageCodec Signal Erasure](docs/figures/fig5_aion_codec_erasure.png)

### 5. Spatial Patch-Token Localization Heatmaps (`AstroDINO (Patch)`)
![AstroDINO Patch Heatmaps](docs/figures/fig6_patch_heatmaps_astrodino.png)

---

## Project Layout

```text
astro-technosig-bench/
├── configs/
│   └── default.yaml                      # Dataset, SNR sweep, and model configuration
├── docs/
│   ├── paper.pdf                         # Compiled two-column OJA/arXiv journal PDF
│   ├── paper.tex                         # LaTeX manuscript source (natbib + ADS macros)
│   ├── paper.md                          # Synchronized Markdown manuscript
│   ├── references.bib                    # 34 verified BibTeX citations (incl. software)
│   ├── arxiv_submission.tar.gz           # Ready-to-upload arXiv LaTeX + vector PDF bundle
│   └── figures/                          # Vector PDF and 300-DPI PNG figures (fig0..fig6)
├── scripts/
│   ├── 15_cache_10k_data.py              # Stream & cache 10,000 real DECaLS cutouts
│   ├── 16_run_10k_main_benchmark.py      # Single-pass Global + PatchCore + Classical 10k run
│   ├── 17_run_10k_ablations.py           # Radial curve, g/r/z flashes, cosmic rays, AION codec
│   └── 18_make_oja_figures.py            # Generate vector PDF & 300-DPI PNG figures
├── src/astro_technosig_bench/
│   ├── data.py                           # Streaming EiffL/AstroCLIP loader
│   ├── device.py                         # Unified Apple Silicon MPS / CUDA / CPU helper
│   ├── eval.py                           # Paired Delta-z, k-NN, IsoForest, retrieval metrics
│   ├── injector.py                       # Linear-flux Moffat-PSF + Poisson + cosmic-ray injector
│   ├── models.py                         # Exact frozen loaders for all 5 model rungs
│   └── viz.py                            # Lupton arcsinh DECaLS RGB visualization
└── tests/
    └── test_injector.py                  # Unit tests (12/12 passing) for PSF, SNR, and classes
```

## Reproducing the Full $N = 10{,}000$ Benchmark End-to-End

All experiments reproduce deterministically on an Apple Silicon Mac (16 GB unified memory, PyTorch MPS) or a single NVIDIA GPU:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,models]"
pip install polymathic-aion

# 1. Stream and cache 10,000 real DECaLS cutouts (~2.8 GB)
python scripts/15_cache_10k_data.py --n-samples 10000

# 2. Run the full N=10,000 Global + PatchCore + Classical Color-Simplex benchmark
python scripts/16_run_10k_main_benchmark.py --include-classical

# 3. Run radial (0..56 px), multi-band (g/r/z), cosmic-ray, and AION codec ablations
python scripts/17_run_10k_ablations.py

# 4. Regenerate all vector PDF and 300-DPI PNG publication figures
python scripts/18_make_oja_figures.py
```

## Citation

If you use this benchmark or code in your research, please cite:

```bibtex
@article{timbrell2026blindspots,
  author  = {Timbrell, Daniel},
  title   = {Optical Technosignature Blind Spots in Pretrained Astronomy Foundation Models},
  year    = {2026},
  doi     = {10.5281/zenodo.25708319},
  url     = {https://github.com/orchardbirds/astro-technosig-bench}
}
```
