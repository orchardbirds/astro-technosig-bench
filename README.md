# astro-technosig-bench

A controlled, physics-based synthetic injection and sensitivity benchmark for evaluating **optical technosignature & non-astrophysical anomaly detection** across astronomy and generalist vision foundation models.

## Research Question

Recent astronomy foundation models (**AstroDINO**, **AstroCLIP**, **AION-1**, **Zoobot**) excel at finding *natural* astrophysical rarities (gravitational lenses, merging galaxies, active galactic nuclei) while suppressing "artifact-like" outliers in sky survey images.

For optical SETI and technosignature discovery, this raises an open question:

> **Do domain-specific astronomy foundation models outperform generalist vision models (like DINOv2) on non-astrophysical anomalies—or do their learned invariances accidentally suppress optical technosignatures along with instrumental artifacts?**

We test this across a **5-rung specialization ladder** on the same public DECaLS multi-band (`g, r, z`) cutouts (`EiffL/AstroCLIP`):

1. **Vanilla DINOv2** — natural-image self-supervised ViT baseline
2. **AstroDINO** — DINOv2 self-supervised on DECaLS astronomy images
3. **AstroCLIP** — AstroDINO aligned contrastively to DESI optical spectra
4. **AION-1 (`aion-base`)** — omnimodal astronomy foundation model
5. **Zoobot** — supervised galaxy morphology backbone

## Methodology

1. **Null-Injection Control:** Inject physically realistic *normal* synthetic stars using each tile's empirical PSF and Poisson noise. Any trustworthy benchmark requires detectors to score null-injected controls as normal (preventing "synthetic pixel" shortcut learning).
2. **Synthetic Technosignature Suite** (swept across SNR and radial offset):
   - **Monochromatic flash:** PSF-matched point source in a single band (`r`), absent in `g`/`z`.
   - **Impossible broadband color:** Multi-band flux ratios far outside natural blackbody, stellar, or galactic loci.
   - **Off-center compact anomaly / geometric cluster:** Placed in the outskirts of a normal galaxy to test central-object tunnel vision.
   - **Clean vanishing / dipole residual:** Multi-epoch presence-absence proxy.
3. **Two Primary Metrics:**
   - **Signal Survival ($\Delta z$):** Paired embedding shift between original $x$ and injected $x_{\text{tech}}$ relative to null control $x_{\text{null}}$.
   - **End-to-End Retrieval:** AUROC and `Recall@Top-K` (e.g., Top-50 / Top-100) using standardized outlier scorers ($k$-NN, Isolation Forest, Normalizing Flow) hidden inside real DECaLS cutouts.

## Project Layout

```text
astro-technosig-bench/
├── configs/
│   └── default.yaml          # Dataset, SNR sweep, and model configuration
├── scripts/
│   └── 01_inspect_data.py    # Phase 1: check device (MPS/CUDA) & inspect real DECaLS cutouts
├── src/
│   └── astro_technosig_bench/
│       ├── device.py         # Unified Apple Silicon (MPS) / CUDA / CPU helper
│       └── data.py           # Streaming DECaLS cutout loader (EiffL/AstroCLIP)
└── pyproject.toml
```

## Quickstart (Mac Apple Silicon / Linux GPU)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Phase 1: verify hardware & inspect a small streaming sample of DECaLS cutouts
python scripts/01_inspect_data.py --n-samples 20
```

## Roadmap

- [x] **Phase 0:** Repository scaffold & device abstraction (Apple Silicon M3 MPS + CUDA)
- [ ] **Phase 1:** Inspect real `EiffL/AstroCLIP` DECaLS cutouts (flux units, sky noise, empirical PSF)
- [ ] **Phase 2:** Build PSF + Poisson-noise synthetic injector & verify null-injection controls
- [ ] **Phase 3:** Extract & cache frozen embeddings across the 5-rung model ladder
- [ ] **Phase 4:** Compute $\Delta z$ signal survival & Top-$K$ retrieval sensitivity curves
