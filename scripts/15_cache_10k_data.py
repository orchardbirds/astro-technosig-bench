"""Cache 10,000 real DECaLS (g, r, z) cutouts from EiffL/AstroCLIP and compute survey statistics.

Splits (strictly disjoint, zero host-galaxy overlap):
  - Reference pool (N_ref = 7,000): indices 0..6999
  - Held-out clean background (N_bg = 2,500): indices 7000..9499
  - Paired injection base set (N_inj = 500): indices 9500..9999
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import ndimage
from tqdm import tqdm

from astro_technosig_bench.data import stream_astroclip_samples
from astro_technosig_bench.injector import estimate_cutout_sky_sigma


def estimate_stellar_psf_and_colors(
    images: np.ndarray,
    sky_sigmas: np.ndarray,
    min_snr: float = 25.0,
    max_candidates: int = 1000,
) -> dict[str, object]:
    """Measure empirical compact-source PSF FWHM and real (g, r, z) flux ratios."""
    n, h, w, _ = images.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.mgrid[:h, :w]
    dist_center = np.hypot(yy - cy, xx - cx)
    sy, sx = np.mgrid[-8:9, -8:9]
    rad = np.hypot(sy, sx)
    ap5 = rad <= 5.0
    ap6 = rad <= 6.0

    fwhms: list[list[float]] = [[], [], []]
    color_ratios: list[list[float]] = []

    for i in range(n):
        if len(color_ratios) >= max_candidates:
            break
        img = images[i]
        sig = sky_sigmas[i]
        r_band = img[:, :, 1]
        local_max = ndimage.maximum_filter(r_band, size=9) == r_band
        cand_mask = (
            local_max
            & (dist_center > 32)
            & (yy >= 12)
            & (yy < h - 12)
            & (xx >= 12)
            & (xx < w - 12)
            & (r_band > min_snr * sig[1] * 0.4)
        )
        ys, xs = np.where(cand_mask)
        for y0, x0 in zip(ys, xs):
            stamp = img[y0 - 8 : y0 + 9, x0 - 8 : x0 + 9, :]
            if np.any(~np.isfinite(stamp)):
                continue
            core = stamp[7:10, 7:10, :].sum(axis=(0, 1))
            if np.any(core <= 0):
                continue

            r_stamp = stamp[:, :, 1]
            peak = r_stamp[8, 8]
            if peak <= 0 or peak < 8 * sig[1]:
                continue

            w_r = np.clip(r_stamp[ap5], 0.0, None)
            w_sum = w_r.sum()
            if w_sum <= 0:
                continue
            m_yy = np.sum(w_r * sy[ap5] ** 2) / w_sum
            m_xx = np.sum(w_r * sx[ap5] ** 2) / w_sum
            m_xy = np.sum(w_r * sy[ap5] * sx[ap5]) / w_sum
            trace = m_yy + m_xx
            if trace <= 0:
                continue
            e = np.hypot(m_xx - m_yy, 2 * m_xy) / trace
            if e > 0.20:
                continue

            band_fwhm = []
            valid = True
            for b in range(3):
                bs = stamp[:, :, b]
                bp = bs[8, 8]
                if bp < 5 * sig[b]:
                    valid = False
                    break
                above = np.sum(bs[ap6] >= 0.5 * bp)
                fwhm_est = 2.0 * np.sqrt(above / np.pi)
                if not (2.0 <= fwhm_est <= 6.5):
                    valid = False
                    break
                band_fwhm.append(float(fwhm_est))
            if not valid:
                continue

            for b in range(3):
                fwhms[b].append(band_fwhm[b])

            ap_flux = np.array([stamp[:, :, b][ap5].sum() for b in range(3)], dtype=float)
            if ap_flux[1] > 0 and ap_flux[0] > 0 and ap_flux[2] > 0:
                g_over_r = ap_flux[0] / ap_flux[1]
                z_over_r = ap_flux[2] / ap_flux[1]
                if 0.05 <= g_over_r <= 5.0 and 0.1 <= z_over_r <= 10.0:
                    color_ratios.append([float(g_over_r), 1.0, float(z_over_r)])

    median_fwhm = [
        float(np.median(fwhms[b])) if len(fwhms[b]) >= 10 else [4.4, 4.1, 3.9][b]
        for b in range(3)
    ]

    return {
        "n_compact_sources_measured": len(color_ratios),
        "empirical_psf_fwhm_px": {
            "g": round(median_fwhm[0], 3),
            "r": round(median_fwhm[1], 3),
            "z": round(median_fwhm[2], 3),
        },
        "unresolved_seeing_psf_fwhm_px": {"g": 4.4, "r": 4.1, "z": 3.9},
        "compact_source_flux_ratios_grz": color_ratios[:500],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache 10,000 real DECaLS cutouts for OJA benchmark.")
    parser.add_argument("--n-samples", type=int, default=10000)
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = args.out_dir / f"decals_{args.n_samples}.npz"
    stats_path = args.out_dir / f"decals_{args.n_samples}_stats.json"

    t0 = time.perf_counter()
    # Pre-allocate exact float32 array to avoid doubling peak RAM during np.stack!
    images_arr = np.empty((args.n_samples, 152, 152, 3), dtype=np.float32)
    redshifts_arr = np.empty(args.n_samples, dtype=np.float32)
    targetids_arr = np.empty(args.n_samples, dtype=np.int64)

    print(f"Streaming {args.n_samples} DECaLS cutouts from EiffL/AstroCLIP...")
    for idx, sample in enumerate(
        tqdm(stream_astroclip_samples(n_samples=args.n_samples), total=args.n_samples)
    ):
        images_arr[idx] = np.asarray(sample["image"], dtype=np.float32)
        redshifts_arr[idx] = float(sample["redshift"])
        targetids_arr[idx] = int(sample["targetid"])

    print("Measuring per-cutout sky noise (robust border MAD)...")
    sky_sigmas = np.stack([estimate_cutout_sky_sigma(images_arr[i]) for i in range(args.n_samples)], axis=0)

    print("Measuring empirical PSF FWHM and real compact-source color locus...")
    psf_stats = estimate_stellar_psf_and_colors(images_arr, sky_sigmas)

    # Compute percentiles on a strided subsample to avoid copying 2.77 GB in RAM
    sub = images_arr[::4]
    stats = {
        "n_samples": int(args.n_samples),
        "splits": {
            "ref_start": 0,
            "ref_end": 7000,
            "bg_start": 7000,
            "bg_end": 9500,
            "inj_start": 9500,
            "inj_end": 10000,
        },
        "image_shape": list(images_arr.shape[1:]),
        "bands": ["g", "r", "z"],
        "median_sky_sigma": {
            "g": float(np.median(sky_sigmas[:, 0])),
            "r": float(np.median(sky_sigmas[:, 1])),
            "z": float(np.median(sky_sigmas[:, 2])),
        },
        "pixel_percentiles": {
            "p1": float(np.percentile(sub, 1)),
            "p50": float(np.percentile(sub, 50)),
            "p99": float(np.percentile(sub, 99)),
        },
        **psf_stats,
    }

    print(f"Saving {npz_path} ({images_arr.nbytes / 1e9:.2f} GB)...")
    np.savez(
        npz_path,
        images=images_arr,
        sky_sigmas=sky_sigmas,
        redshifts=redshifts_arr,
        targetids=targetids_arr,
    )
    stats_path.write_text(json.dumps(stats, indent=2))
    elapsed = time.perf_counter() - t0
    print(f"Done in {elapsed:.1f}s! Stats saved to {stats_path}")
    print(f"  Median sky sigma (g, r, z): {stats['median_sky_sigma']}")
    print(f"  Empirical compact-source FWHM [px]: {stats['empirical_psf_fwhm_px']}")
    print(f"  Compact sources measured: {stats['n_compact_sources_measured']}")


if __name__ == "__main__":
    main()
