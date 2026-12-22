"""Phase 3a: Generate the deterministic paired synthetic injection benchmark dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from astro_technosig_bench.injector import InjectionClass, inject_anomaly


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deterministic paired injection benchmark set.")
    parser.add_argument("--data-npz", type=Path, default=Path("data/pilot_decals_2000.npz"))
    parser.add_argument("--stats-json", type=Path, default=Path("data/pilot_stats_2000.json"))
    parser.add_argument("--out-npz", type=Path, default=Path("data/benchmark_pilot_v1.npz"))
    parser.add_argument("--out-meta", type=Path, default=Path("data/benchmark_pilot_v1_meta.json"))
    parser.add_argument("--n-ref", type=int, default=1500, help="Clean reference cutouts for fitting scorers.")
    parser.add_argument("--n-inj", type=int, default=100, help="Held-out cutouts to inject per (class, SNR).")
    parser.add_argument("--radial-offset-px", type=float, default=34.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    d = np.load(args.data_npz)
    images = d["images"]
    sky_sigmas = d["sky_sigmas"]
    n_total = len(images)
    if args.n_ref + args.n_inj > n_total:
        raise ValueError(f"Need at least {args.n_ref + args.n_inj} cutouts, found {n_total}.")

    stats = json.loads(args.stats_json.read_text())
    fwhm = (
        float(stats["empirical_psf_fwhm_px"]["g"]),
        float(stats["empirical_psf_fwhm_px"]["r"]),
        float(stats["empirical_psf_fwhm_px"]["z"]),
    )
    locus = np.asarray(stats["compact_source_flux_ratios_grz"], dtype=np.float32)

    classes: list[InjectionClass] = [
        "null_star",
        "monochromatic_r_flash",
        "impossible_color_gz",
        "offcenter_geometric_triad",
    ]
    snrs = [15.0, 40.0, 100.0, 250.0]

    # Use held-out cutouts [n_ref : n_ref + n_inj] for paired injections
    base_indices = np.arange(args.n_ref, args.n_ref + args.n_inj, dtype=np.int32)
    rng = np.random.default_rng(args.seed)

    inj_images = []
    records = []

    for cls in classes:
        for snr in snrs:
            for idx in base_indices:
                # Deterministic sub-RNG per (idx, snr) so different classes get matched random angles
                # for a given cutout & SNR while staying independent across cutouts
                inj_img, meta = inject_anomaly(
                    images[idx],
                    injection_class=cls,
                    target_snr=snr,
                    radial_offset_px=args.radial_offset_px,
                    psf_fwhm_px=fwhm,
                    sky_sigmas=sky_sigmas[idx],
                    stellar_locus=locus,
                    rng=rng,
                )
                inj_images.append(inj_img)
                records.append(
                    {
                        "inj_row": len(records),
                        "base_index": int(idx),
                        "injection_class": cls,
                        "snr": float(snr),
                        "radial_offset_px": float(args.radial_offset_px),
                        "center_yx": [round(meta.center_yx[0], 2), round(meta.center_yx[1], 2)],
                        "band_fluxes": [round(f, 5) for f in meta.band_fluxes],
                    }
                )

    inj_arr = np.stack(inj_images, axis=0).astype(np.float32)
    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out_npz,
        injected_images=inj_arr,
        ref_indices=np.arange(0, args.n_ref, dtype=np.int32),
        bg_test_indices=np.arange(args.n_ref, n_total, dtype=np.int32),
        base_indices=base_indices,
    )

    payload = {
        "n_total_real": int(n_total),
        "n_ref": int(args.n_ref),
        "n_bg_test": int(n_total - args.n_ref),
        "n_inj_per_cell": int(args.n_inj),
        "classes": classes,
        "snrs": snrs,
        "radial_offset_px": float(args.radial_offset_px),
        "psf_fwhm_px": {"g": fwhm[0], "r": fwhm[1], "z": fwhm[2]},
        "seed": int(args.seed),
        "records": records,
    }
    args.out_meta.write_text(json.dumps(payload, indent=2))
    print(f"Saved {len(inj_arr)} paired injected cutouts to {args.out_npz} ({inj_arr.nbytes / 1e6:.1f} MB)")
    print(f"Saved metadata to {args.out_meta}")


if __name__ == "__main__":
    main()
