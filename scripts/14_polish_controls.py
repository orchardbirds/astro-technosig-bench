"""Final Reviewer #2 Polish Controls:
1. Proper Classical Photometric Color-Simplex Baseline (unsupervised PSF-peak flux-ratio k-NN).
2. Strictly disjoint background verification (bg = 1600..1999, zero overlap with base_indices = 1500..1599).
3. Complete DINOv2-Large (ToRGB) table metrics (Delta-z ratios, TPR@5%FPR, 95% bootstrap CIs).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.signal import fftconvolve
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from astro_technosig_bench.eval import compute_retrieval_metrics, score_knn_cosine
from astro_technosig_bench.injector import render_moffat_psf


def extract_peak_color_simplex(
    images: np.ndarray,
    sky_sigmas: np.ndarray,
    psfs_norm: list[np.ndarray],
    snr_thresh: float = 5.0,
    max_peaks_per_img: int = 20,
) -> list[np.ndarray]:
    """Detect all local SNR >= snr_thresh peaks via PSF matched filter and return flux-fraction colors.

    Each detected peak is represented by its normalized broadband flux fraction:
        c = [F_g, F_r, F_z] / (|F_g| + |F_r| + |F_z|)
    which is invariant to source brightness and cleanly separates monochromatic / V-shaped color outliers
    from normal thermal stars and galaxies—without encoding any class-specific formula.
    """
    all_peaks: list[np.ndarray] = []
    for i in range(len(images)):
        crop = images[i, 4:148, 4:148, :]
        sig = sky_sigmas[i]
        flux_maps = []
        snr_maps = []
        for b in range(3):
            conv = fftconvolve(crop[:, :, b], psfs_norm[b], mode="same")
            flux_maps.append(conv)
            snr_maps.append(conv / sig[b])
        f_stack = np.stack(flux_maps, axis=-1)  # (144, 144, 3)
        s_max = np.max(np.stack(snr_maps, axis=-1), axis=-1)

        # Exclude 5px FFT border
        inner = np.zeros_like(s_max, dtype=bool)
        inner[5:-5, 5:-5] = True
        local_max = (ndimage.maximum_filter(s_max, size=7) == s_max) & inner & (s_max >= snr_thresh)
        ys, xs = np.where(local_max)

        if len(ys) == 0:
            all_peaks.append(np.empty((0, 3), dtype=np.float32))
            continue

        # Keep top peaks by SNR
        if len(ys) > max_peaks_per_img:
            top = np.argsort(-s_max[ys, xs])[:max_peaks_per_img]
            ys, xs = ys[top], xs[top]

        # Convert matched-filter peak responses into approximate relative band fluxes (F_b = conv * norm)
        vals = f_stack[ys, xs, :]  # proportional to band flux
        denom = np.sum(np.abs(vals), axis=1, keepdims=True)
        colors = (vals / np.maximum(denom, 1e-8)).astype(np.float32)
        all_peaks.append(colors)
    return all_peaks


def boot_ci(bg: np.ndarray, inj: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    y = np.concatenate([np.zeros(len(bg)), np.ones(len(inj))])
    vals = []
    for _ in range(n_boot):
        b = rng.choice(bg, size=len(bg), replace=True)
        j = rng.choice(inj, size=len(inj), replace=True)
        vals.append(roc_auc_score(y, np.concatenate([b, j])))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    root = Path("/Users/dan/Documents/danfun/astro-technosig-bench")
    pilot = np.load(root / "data/pilot_decals_2000.npz")
    real_imgs = pilot["images"]
    sky_sigmas = pilot["sky_sigmas"]

    bench = np.load(root / "data/benchmark_pilot_v1.npz")
    ref_idx = bench["ref_indices"]  # 0..1499
    bg_idx = bench["bg_test_indices"]  # 1500..1999 (500)
    # Strictly disjoint background: 1600..1999 (400 cutouts, 0 overlap with base_indices=1500..1599)
    disjoint_mask = bg_idx >= 1600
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

    # 1. Unsupervised Classical Photometric Color-Simplex Baseline
    psfs_norm = []
    for b in range(3):
        p = render_moffat_psf((21, 21), 10.0, 10.0, fwhm[b])
        psfs_norm.append(p / np.sqrt(np.sum(p**2)))

    print("Extracting PSF-matched peaks & color simplex for Classical Photometric Baseline...")
    ref_peaks = extract_peak_color_simplex(real_imgs[ref_idx], sky_sigmas[ref_idx], psfs_norm)
    ref_bank = np.concatenate([p for p in ref_peaks if len(p) > 0], axis=0)
    print(f"Reference classical peak color bank: {ref_bank.shape}")

    nn = NearestNeighbors(n_neighbors=10, metric="euclidean").fit(ref_bank)

    def score_peaks(peaks_list: list[np.ndarray]) -> np.ndarray:
        out = np.zeros(len(peaks_list), dtype=np.float32)
        for i, p in enumerate(peaks_list):
            if len(p) == 0:
                out[i] = 0.0
            else:
                dists, _ = nn.kneighbors(p, return_distance=True)
                out[i] = float(np.max(dists.mean(axis=1)))
        return out

    bg_peaks = extract_peak_color_simplex(real_imgs[bg_idx], sky_sigmas[bg_idx], psfs_norm)
    inj_base_idx = np.array([r["base_index"] for r in records], dtype=int)
    inj_peaks = extract_peak_color_simplex(inj_imgs, sky_sigmas[inj_base_idx], psfs_norm)

    bg_cl = score_peaks(bg_peaks)
    inj_cl = score_peaks(inj_peaks)

    classical_simplex: dict[str, dict] = {}
    print("\n=== Unsupervised Classical Photometric Color-Simplex Baseline (AUROC / TPR@5%FPR) ===")
    for snr in snrs:
        skey = str(int(snr))
        classical_simplex[skey] = {}
        parts = []
        for cls in classes:
            rows = np.array([r["inj_row"] for r in records if r["injection_class"] == cls and r["snr"] == snr])
            m = compute_retrieval_metrics(bg_cl, inj_cl[rows])
            m_disj = compute_retrieval_metrics(bg_cl[disjoint_mask], inj_cl[rows])
            lo_cl, hi_cl = boot_ci(bg_cl, inj_cl[rows])
            classical_simplex[skey][cls] = {
                "bg500": m,
                "bg400_disjoint": m_disj,
                "ci95": [lo_cl, hi_cl],
            }
            parts.append(f"{m['auroc']:.3f} ({m['tpr_at_5pct_fpr']:.0%})")
        print(f"SNR={skey:>3} | " + " | ".join(f"{x:>13}" for x in parts))

    # 2. Strictly Disjoint Background Verification (N_bg=400 vs N_bg=500)
    print("\n=== Strictly Disjoint Background Check (bg=400 [1600..1999] vs bg=500 [1500..1999]) ===")
    disjoint_check: dict[str, dict] = {}
    max_diff = 0.0
    for m_name in ["dinov2_vitb14", "dinov2_vitl14_torgb", "astrodino", "astroclip", "aion_base", "zoobot_convnext_nano"]:
        d = np.load(root / f"embeddings/{m_name}.npz")
        re, ie = d["real_embeddings"].astype(np.float32), d["injected_embeddings"].astype(np.float32)
        bg500 = score_knn_cosine(re[ref_idx], re[bg_idx], k=10)
        inj_all = score_knn_cosine(re[ref_idx], ie, k=10)
        bg400 = bg500[disjoint_mask]
        disjoint_check[f"{m_name}_global"] = {}
        for cls in classes:
            rows = np.array([r["inj_row"] for r in records if r["injection_class"] == cls and r["snr"] == 250.0])
            a500 = compute_retrieval_metrics(bg500, inj_all[rows])["auroc"]
            a400 = compute_retrieval_metrics(bg400, inj_all[rows])["auroc"]
            diff = abs(a500 - a400)
            max_diff = max(max_diff, diff)
            disjoint_check[f"{m_name}_global"][cls] = {"bg500": a500, "bg400": a400, "abs_diff": diff}

    for m_name in ["dinov2_vitb14", "zoobot_convnext_nano", "astrodino", "aion_base"]:
        p_path = root / f"outputs/phase5_patch/patch_scores_{m_name}.npz"
        if not p_path.exists():
            continue
        d = np.load(p_path)
        bg500, inj_all = d["bg_max"], d["inj_max"]
        bg400 = bg500[disjoint_mask]
        disjoint_check[f"{m_name}_patch"] = {}
        for cls in classes:
            rows = np.array([r["inj_row"] for r in records if r["injection_class"] == cls and r["snr"] == 250.0])
            a500 = compute_retrieval_metrics(bg500, inj_all[rows])["auroc"]
            a400 = compute_retrieval_metrics(bg400, inj_all[rows])["auroc"]
            diff = abs(a500 - a400)
            max_diff = max(max_diff, diff)
            disjoint_check[f"{m_name}_patch"][cls] = {"bg500": a500, "bg400": a400, "abs_diff": diff}
        # Also print AstroDINO-Patch SNR=40 & 100 disjoint check
        if m_name == "astrodino":
            for snr in [40.0, 100.0, 250.0]:
                rows = np.array([r["inj_row"] for r in records if r["injection_class"] == "monochromatic_r_flash" and r["snr"] == snr])
                a500 = compute_retrieval_metrics(bg500, inj_all[rows])["auroc"]
                a400 = compute_retrieval_metrics(bg400, inj_all[rows])["auroc"]
                print(f"AstroDINO (Patch) r_flash SNR={int(snr):>3}: bg500={a500:.3f} vs bg400_disjoint={a400:.3f} (diff={abs(a500-a400):.4f})")
    print(f"Max |AUROC(bg500) - AUROC(bg400_disjoint)| across all models/classes at SNR=250: {max_diff:.4f}")

    # 3. Complete DINOv2-Large (ToRGB) Global Table Metrics (CIs, Delta-z ratio, TPR@5%FPR)
    dl_res = json.loads((root / "outputs/phase6_hardening/dinov2_vitl14_torgb_results.json").read_text())
    dl_emb = np.load(root / "embeddings/dinov2_vitl14_torgb.npz")
    re_l, ie_l = dl_emb["real_embeddings"].astype(np.float32), dl_emb["injected_embeddings"].astype(np.float32)
    bg_l = score_knn_cosine(re_l[ref_idx], re_l[bg_idx], k=10)
    inj_l = score_knn_cosine(re_l[ref_idx], ie_l, k=10)

    null_dz_250 = dl_res["global"]["null_star"]["250"]["median_delta_z"]
    dl_complete: dict[str, dict] = {"global_250": {}, "patch": {}}
    print("\n=== Complete DINOv2-Large (ToRGB) Global SNR=250 Metrics ===")
    for cls in classes:
        rows = np.array([r["inj_row"] for r in records if r["injection_class"] == cls and r["snr"] == 250.0])
        lo, hi = boot_ci(bg_l, inj_l[rows])
        m = dl_res["global"][cls]["250"]["knn"]
        dz_ratio = dl_res["global"][cls]["250"]["median_delta_z"] / null_dz_250
        dl_complete["global_250"][cls] = {
            "auroc": m["auroc"],
            "ci95": [lo, hi],
            "tpr_at_5pct_fpr": m["tpr_at_5pct_fpr"],
            "delta_z_vs_null": dz_ratio,
        }
        print(f"  {cls:<26}: AUROC={m['auroc']:.3f} [{lo:.3f}, {hi:.3f}] | dz={dz_ratio:.2f}x | TPR@5%={m['tpr_at_5pct_fpr']:.0%}")

    print("\n=== Complete DINOv2-Large (ToRGB) Patch TPR@5%FPR ===")
    for snr in ["40", "100", "250"]:
        dl_complete["patch"][snr] = {}
        parts = []
        for cls in classes:
            m = dl_res["patch"][cls][snr]["max_patch"]
            dl_complete["patch"][snr][cls] = {"auroc": m["auroc"], "tpr_at_5pct_fpr": m["tpr_at_5pct_fpr"]}
            parts.append(f"{m['auroc']:.3f} ({m['tpr_at_5pct_fpr']:.0%})")
        print(f"  SNR={snr:>3} | " + " | ".join(parts))

    out_path = root / "outputs/phase6_hardening/polish_controls.json"
    out_path.write_text(
        json.dumps(
            {
                "classical_color_simplex": classical_simplex,
                "disjoint_bg400_check": disjoint_check,
                "max_disjoint_diff_snr250": max_diff,
                "dinov2_large_complete": dl_complete,
            },
            indent=2,
        )
    )
    print(f"\nSaved polish controls to {out_path}")


if __name__ == "__main__":
    main()
