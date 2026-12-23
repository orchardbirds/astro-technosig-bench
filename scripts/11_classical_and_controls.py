"""Reviewer #2 Hardening #1 & #3:
1. Classical PSF-matched-filter color-anomaly baseline (no neural network).
2. Matched-SNR `technosignature vs. null_star` AUROC across all global & patch models.
3. Saturation/CCD-bleed veto check on real DECaLS background cutouts.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve
from sklearn.metrics import roc_auc_score

from astro_technosig_bench.eval import compute_retrieval_metrics, score_knn_cosine
from astro_technosig_bench.injector import render_moffat_psf


def classical_color_outlier_score(
    images: np.ndarray,
    sky_sigmas: np.ndarray,
    fwhm_grz: tuple[float, float, float],
    crop_margin: int = 4,
) -> np.ndarray:
    """Classical astronomy matched-filter color-anomaly baseline.

    For each linear-flux cutout (144x144 inner crop):
    1. Convolve each band with its unit-norm matched-filter Moffat PSF to form per-pixel
       matched-filter SNR maps (S_g, S_r, S_z).
    2. Compute a simple non-thermal / single-band color excess score:
       - Single-band r-excess: S_r - max(S_g, S_z)  (catches monochromatic r-flashes)
       - V-shaped g+z excess: min(S_g, S_z) - S_r   (catches impossible_color_gz)
       Take the spatial maximum across the cutout.
    """
    psfs = []
    for b in range(3):
        p = render_moffat_psf((21, 21), 10.0, 10.0, fwhm_grz[b])
        p_norm = p / np.sqrt(np.sum(p**2))
        psfs.append(p_norm)

    scores = np.empty(len(images), dtype=np.float32)
    for i in range(len(images)):
        crop = images[i, crop_margin : 152 - crop_margin, crop_margin : 152 - crop_margin, :]
        sig = sky_sigmas[i]
        snr_maps = []
        for b in range(3):
            conv = fftconvolve(crop[:, :, b], psfs[b], mode="same")
            snr_maps.append(conv / sig[b])
        sg, sr, sz = snr_maps

        # Excesses outside smooth thermal broadband colors
        r_excess = sr - np.maximum(sg, sz)
        v_excess = np.minimum(sg, sz) - sr
        combined = np.maximum(r_excess, v_excess)
        # Exclude 4px border from FFT convolution edge effects
        scores[i] = float(np.max(combined[4:-4, 4:-4]))
    return scores


def is_saturated_or_bleed(images: np.ndarray, sky_sigmas: np.ndarray, snr_thresh: float = 1500.0) -> np.ndarray:
    """Simple astronomy veto flag for CCD bleed trails and heavily saturated stars."""
    flags = np.zeros(len(images), dtype=bool)
    for i in range(len(images)):
        crop = images[i, 4:148, 4:148, :]
        peak_snr = max(float(crop[:, :, b].max() / sky_sigmas[i, b]) for b in range(3))
        if peak_snr >= snr_thresh:
            flags[i] = True
    return flags


def main() -> None:
    root = Path("/Users/dan/Documents/danfun/astro-technosig-bench")
    pilot = np.load(root / "data/pilot_decals_2000.npz")
    real_imgs = pilot["images"]
    sky_sigmas = pilot["sky_sigmas"]

    bench = np.load(root / "data/benchmark_pilot_v1.npz")
    ref_idx = bench["ref_indices"]
    bg_idx = bench["bg_test_indices"]
    inj_imgs = bench["injected_images"]

    meta = json.loads((root / "data/benchmark_pilot_v1_meta.json").read_text())
    stats = json.loads((root / "data/pilot_stats_2000.json").read_text())
    fwhm = (
        float(stats["empirical_psf_fwhm_px"]["g"]),
        float(stats["empirical_psf_fwhm_px"]["r"]),
        float(stats["empirical_psf_fwhm_px"]["z"]),
    )
    records = meta["records"]
    classes = meta["classes"]
    snrs = [15.0, 40.0, 100.0, 250.0]

    # 1. Classical matched-filter baseline
    print("Running classical PSF-matched-filter color-outlier baseline...")
    bg_sigmas = sky_sigmas[bg_idx]
    inj_base_idx = np.array([r["base_index"] for r in records], dtype=int)
    inj_sigmas = sky_sigmas[inj_base_idx]

    bg_classical = classical_color_outlier_score(real_imgs[bg_idx], bg_sigmas, fwhm)
    inj_classical = classical_color_outlier_score(inj_imgs, inj_sigmas, fwhm)

    # Also evaluate with a simple saturation/bleed veto on the real background
    sat_mask = is_saturated_or_bleed(real_imgs[bg_idx], bg_sigmas, snr_thresh=1500.0)
    print(f"Real background saturation/bleed veto flags {sat_mask.sum()}/{len(sat_mask)} cutouts ({sat_mask.mean():.1%})")

    classical_res: dict[str, dict] = {}
    print("\n=== Classical Matched-Filter Color Baseline (AUROC / TPR@5%FPR) ===")
    for snr in snrs:
        skey = str(int(snr))
        classical_res[skey] = {}
        line = []
        for cls in classes:
            rows = np.array([r["inj_row"] for r in records if r["injection_class"] == cls and r["snr"] == snr])
            m = compute_retrieval_metrics(bg_classical, inj_classical[rows])
            m_clean = compute_retrieval_metrics(bg_classical[~sat_mask], inj_classical[rows])
            classical_res[skey][cls] = {"raw_bg": m, "vetoed_bg": m_clean}
            line.append(f"{m['auroc']:.3f} ({m['tpr_at_5pct_fpr']:.0%})")
        print(f"SNR={skey:>3} | " + " | ".join(f"{x:>13}" for x in line))

    # 2. Matched-SNR `tech vs. null_star` AUROC (eliminates "any bright star added" confound!)
    print("\n=== Matched-SNR Technosignature vs. null_star AUROC (SNR = 40 / 100 / 250) ===")
    matched_res: dict[str, dict] = {}

    # Global models
    for model_name in ["dinov2_vitb14", "astrodino", "astroclip", "aion_base", "zoobot_convnext_nano"]:
        d = np.load(root / f"embeddings/{model_name}.npz")
        re, ie = d["real_embeddings"].astype(np.float32), d["injected_embeddings"].astype(np.float32)
        inj_scores = score_knn_cosine(re[ref_idx], ie, k=10)
        matched_res[f"{model_name}_global"] = {}
        for snr in [40.0, 100.0, 250.0]:
            skey = str(int(snr))
            null_rows = np.array([r["inj_row"] for r in records if r["injection_class"] == "null_star" and r["snr"] == snr])
            matched_res[f"{model_name}_global"][skey] = {}
            for cls in ["monochromatic_r_flash", "impossible_color_gz", "offcenter_geometric_triad"]:
                c_rows = np.array([r["inj_row"] for r in records if r["injection_class"] == cls and r["snr"] == snr])
                y = np.concatenate([np.zeros(len(null_rows)), np.ones(len(c_rows))])
                s = np.concatenate([inj_scores[null_rows], inj_scores[c_rows]])
                matched_res[f"{model_name}_global"][skey][cls] = float(roc_auc_score(y, s))

    # PatchCore models + saturation-vetoed real background check for AstroDINO-Patch
    sat_veto_patch: dict[str, dict] = {}
    for model_name in ["dinov2_vitb14", "zoobot_convnext_nano", "astrodino"]:
        d = np.load(root / f"outputs/phase5_patch/patch_scores_{model_name}.npz")
        bg_p, inj_p = d["bg_max"], d["inj_max"]
        matched_res[f"{model_name}_patch"] = {}
        sat_veto_patch[f"{model_name}_patch"] = {}
        for snr in [40.0, 100.0, 250.0]:
            skey = str(int(snr))
            null_rows = np.array([r["inj_row"] for r in records if r["injection_class"] == "null_star" and r["snr"] == snr])
            matched_res[f"{model_name}_patch"][skey] = {}
            sat_veto_patch[f"{model_name}_patch"][skey] = {}
            for cls in ["monochromatic_r_flash", "impossible_color_gz", "offcenter_geometric_triad"]:
                c_rows = np.array([r["inj_row"] for r in records if r["injection_class"] == cls and r["snr"] == snr])
                y = np.concatenate([np.zeros(len(null_rows)), np.ones(len(c_rows))])
                s = np.concatenate([inj_p[null_rows], inj_p[c_rows]])
                matched_res[f"{model_name}_patch"][skey][cls] = float(roc_auc_score(y, s))
                sat_veto_patch[f"{model_name}_patch"][skey][cls] = compute_retrieval_metrics(bg_p[~sat_mask], inj_p[c_rows])

    # Classical baseline matched-SNR tech vs null_star
    matched_res["classical_matched_filter"] = {}
    for snr in [40.0, 100.0, 250.0]:
        skey = str(int(snr))
        null_rows = np.array([r["inj_row"] for r in records if r["injection_class"] == "null_star" and r["snr"] == snr])
        matched_res["classical_matched_filter"][skey] = {}
        for cls in ["monochromatic_r_flash", "impossible_color_gz", "offcenter_geometric_triad"]:
            c_rows = np.array([r["inj_row"] for r in records if r["injection_class"] == cls and r["snr"] == snr])
            y = np.concatenate([np.zeros(len(null_rows)), np.ones(len(c_rows))])
            s = np.concatenate([inj_classical[null_rows], inj_classical[c_rows]])
            matched_res["classical_matched_filter"][skey][cls] = float(roc_auc_score(y, s))

    for mkey, mval in matched_res.items():
        v250 = mval["250"]
        v100 = mval["100"]
        print(
            f"{mkey:<26} | SNR100: r={v100['monochromatic_r_flash']:.3f} gz={v100['impossible_color_gz']:.3f} tri={v100['offcenter_geometric_triad']:.3f} "
            f"| SNR250: r={v250['monochromatic_r_flash']:.3f} gz={v250['impossible_color_gz']:.3f} tri={v250['offcenter_geometric_triad']:.3f}"
        )

    print("\n=== AstroDINO-Patch After Saturation/Bleed Veto on Real Background (N=482 clean real cutouts) ===")
    for snr in ["40", "100", "250"]:
        row = sat_veto_patch["astrodino_patch"][snr]
        print(
            f"SNR={snr:>3} | r_flash: AUROC={row['monochromatic_r_flash']['auroc']:.3f} TPR@5%={row['monochromatic_r_flash']['tpr_at_5pct_fpr']:.0%} "
            f"| gz: AUROC={row['impossible_color_gz']['auroc']:.3f} TPR@5%={row['impossible_color_gz']['tpr_at_5pct_fpr']:.0%} "
            f"| triad: AUROC={row['offcenter_geometric_triad']['auroc']:.3f} TPR@5%={row['offcenter_geometric_triad']['tpr_at_5pct_fpr']:.0%}"
        )

    out_dir = root / "outputs/phase6_hardening"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "classical_and_controls.json").write_text(
        json.dumps(
            {
                "classical_baseline": classical_res,
                "matched_snr_tech_vs_null": matched_res,
                "sat_veto_count": int(sat_mask.sum()),
                "sat_veto_patch": sat_veto_patch,
            },
            indent=2,
        )
    )
    print(f"\nSaved results to {out_dir / 'classical_and_controls.json'}")


if __name__ == "__main__":
    main()
