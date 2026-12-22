"""Phase 2a: Cache a local pilot sample of DECaLS cutouts and measure empirical sky/PSF/color stats."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from tqdm import tqdm

from astro_technosig_bench.data import stream_astroclip_samples


def estimate_border_sky_sigma(img: np.ndarray, border: int = 16) -> np.ndarray:
    """Estimate per-band sky background std (robust MAD) from the outer border of a cutout."""
    h, w, c = img.shape
    mask = np.zeros((h, w), dtype=bool)
    mask[:border, :] = True
    mask[-border:, :] = True
    mask[:, :border] = True
    mask[:, -border:] = True

    sigmas = np.empty(c, dtype=np.float32)
    for b in range(c):
        vals = img[:, :, b][mask]
        med = np.median(vals)
        mad = np.median(np.abs(vals - med))
        sigmas[b] = max(1.4826 * mad, 1e-6)
    return sigmas


def estimate_empirical_psf_and_colors(
    images: np.ndarray,
    sky_sigmas: np.ndarray,
    min_snr: float = 25.0,
    max_candidates: int = 500,
) -> dict[str, object]:
    """Find isolated, bright, compact sources in the outer regions to measure PSF FWHM & real colors."""
    n, h, w, _ = images.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.mgrid[:h, :w]
    dist_center = np.hypot(yy - cy, xx - cx)

    fwhms: list[list[float]] = [[], [], []]
    color_ratios: list[list[float]] = []

    for i in range(n):
        if len(color_ratios) >= max_candidates:
            break
        img = images[i]
        sig = sky_sigmas[i]
        # Look in outer annulus (away from central galaxy and away from edges)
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
            # Reject saturated or noisy-edge stamps
            if np.any(~np.isfinite(stamp)):
                continue
            # Require positivity in all 3 bands in inner 3x3 aperture
            core = stamp[7:10, 7:10, :].sum(axis=(0, 1))
            if np.any(core <= 0):
                continue

            # Measure FWHM via half-maximum radius in r-band and check roundness/compactness
            r_stamp = stamp[:, :, 1]
            peak = r_stamp[8, 8]
            if peak <= 0 or peak < 8 * sig[1]:
                continue

            # Second-moment compactness filter (reject extended galaxies)
            sy, sx = np.mgrid[-8:9, -8:9]
            rad = np.hypot(sy, sx)
            ap = rad <= 5.0
            w_r = np.clip(r_stamp[ap], 0.0, None)
            w_sum = w_r.sum()
            if w_sum <= 0:
                continue
            m_yy = np.sum(w_r * sy[ap] ** 2) / w_sum
            m_xx = np.sum(w_r * sx[ap] ** 2) / w_sum
            m_xy = np.sum(w_r * sy[ap] * sx[ap]) / w_sum
            # Ellipticity check
            trace = m_yy + m_xx
            if trace <= 0:
                continue
            e = np.hypot(m_xx - m_yy, 2 * m_xy) / trace
            if e > 0.25:
                continue

            # Half-max radial FWHM estimate per band
            band_fwhm = []
            valid = True
            for b in range(3):
                bs = stamp[:, :, b]
                bp = bs[8, 8]
                if bp < 5 * sig[b]:
                    valid = False
                    break
                # Area above half-maximum -> equivalent circular diameter
                above = np.sum(bs[rad <= 6.0] >= 0.5 * bp)
                fwhm_est = 2.0 * np.sqrt(above / np.pi)
                if not (2.0 <= fwhm_est <= 7.5):
                    valid = False
                    break
                band_fwhm.append(float(fwhm_est))
            if not valid:
                continue

            for b in range(3):
                fwhms[b].append(band_fwhm[b])

            # Aperture flux ratios normalized to r-band (5-px aperture)
            ap_flux = np.array([stamp[:, :, b][rad <= 5.0].sum() for b in range(3)], dtype=float)
            if ap_flux[1] > 0 and ap_flux[0] > 0 and ap_flux[2] > 0:
                g_over_r = ap_flux[0] / ap_flux[1]
                z_over_r = ap_flux[2] / ap_flux[1]
                if 0.05 <= g_over_r <= 5.0 and 0.1 <= z_over_r <= 10.0:
                    color_ratios.append([float(g_over_r), 1.0, float(z_over_r)])

    # Fallback defaults based on DECaLS DR9 typical seeing (~1.2 arcsec = 4.6 px at 0.262"/px)
    median_fwhm = [
        float(np.median(fwhms[b])) if len(fwhms[b]) >= 10 else [4.8, 4.4, 4.2][b]
        for b in range(3)
    ]

    return {
        "n_compact_sources_measured": len(color_ratios),
        "empirical_psf_fwhm_px": {
            "g": round(median_fwhm[0], 3),
            "r": round(median_fwhm[1], 3),
            "z": round(median_fwhm[2], 3),
        },
        "compact_source_flux_ratios_grz": color_ratios[:300],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache local DECaLS pilot dataset and compute stats.")
    parser.add_argument("--n-samples", type=int, default=2000, help="Number of cutouts to cache.")
    parser.add_argument("--out-dir", type=Path, default=Path("data"), help="Output directory.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = args.out_dir / f"pilot_decals_{args.n_samples}.npz"
    stats_path = args.out_dir / f"pilot_stats_{args.n_samples}.json"

    images = []
    redshifts = []
    targetids = []

    print(f"Streaming {args.n_samples} DECaLS cutouts from EiffL/AstroCLIP...")
    for sample in tqdm(stream_astroclip_samples(n_samples=args.n_samples), total=args.n_samples):
        images.append(np.asarray(sample["image"], dtype=np.float32))
        redshifts.append(float(sample["redshift"]))
        targetids.append(int(sample["targetid"]))

    images_arr = np.stack(images, axis=0)
    redshifts_arr = np.asarray(redshifts, dtype=np.float32)
    targetids_arr = np.asarray(targetids, dtype=np.int64)

    print("Measuring per-cutout sky noise (robust MAD on outer border)...")
    sky_sigmas = np.stack([estimate_border_sky_sigma(img) for img in images_arr], axis=0)

    print("Estimating empirical PSF FWHM and real compact-source color locus...")
    psf_color_stats = estimate_empirical_psf_and_colors(images_arr, sky_sigmas)

    stats = {
        "n_samples": int(args.n_samples),
        "image_shape": list(images_arr.shape[1:]),
        "bands": ["g", "r", "z"],
        "median_sky_sigma": {
            "g": float(np.median(sky_sigmas[:, 0])),
            "r": float(np.median(sky_sigmas[:, 1])),
            "z": float(np.median(sky_sigmas[:, 2])),
        },
        "pixel_percentiles": {
            "p1": float(np.percentile(images_arr, 1)),
            "p50": float(np.percentile(images_arr, 50)),
            "p99": float(np.percentile(images_arr, 99)),
        },
        **psf_color_stats,
    }

    print(f"Saving pilot dataset to {npz_path} ({images_arr.nbytes / 1e6:.1f} MB uncompressed)...")
    np.savez(
        npz_path,
        images=images_arr,
        sky_sigmas=sky_sigmas,
        redshifts=redshifts_arr,
        targetids=targetids_arr,
    )

    stats_path.write_text(json.dumps(stats, indent=2))
    print(f"Saved dataset statistics to {stats_path}")
    print("\nSummary statistics:")
    print(f"  Image tensor: {images_arr.shape} ({images_arr.dtype})")
    print(f"  Median sky sigma (g, r, z): {stats['median_sky_sigma']}")
    print(f"  Empirical PSF FWHM [px] (g, r, z): {stats['empirical_psf_fwhm_px']}")
    print(f"  Compact sources measured for color locus: {stats['n_compact_sources_measured']}")


if __name__ == "__main__":
    main()
