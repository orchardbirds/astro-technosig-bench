"""Phase 2b: Generate a visual diagnostic contact sheet of real vs. injected DECaLS cutouts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from astro_technosig_bench.injector import InjectionClass, inject_anomaly
from astro_technosig_bench.viz import decals_grz_to_rgb


def main() -> None:
    parser = argparse.ArgumentParser(description="Render diagnostic contact sheet of synthetic injections.")
    parser.add_argument("--data-npz", type=Path, default=Path("data/pilot_decals_2000.npz"))
    parser.add_argument("--stats-json", type=Path, default=Path("data/pilot_stats_2000.json"))
    parser.add_argument(
        "--out-png",
        type=Path,
        default=Path("outputs/phase2_injection_contact_sheet.png"),
    )
    parser.add_argument("--snr", type=float, default=100.0, help="SNR for main contact sheet.")
    args = parser.parse_args()

    d = np.load(args.data_npz)
    images = d["images"]
    sky_sigmas = d["sky_sigmas"]
    stats = json.loads(args.stats_json.read_text())

    fwhm = (
        stats["empirical_psf_fwhm_px"]["g"],
        stats["empirical_psf_fwhm_px"]["r"],
        stats["empirical_psf_fwhm_px"]["z"],
    )
    locus = np.asarray(stats["compact_source_flux_ratios_grz"], dtype=np.float32)
    if len(locus) < 5:
        locus = None

    classes: list[InjectionClass] = [
        "null_star",
        "monochromatic_r_flash",
        "impossible_color_gz",
        "offcenter_geometric_triad",
    ]
    labels = [
        "Original (Real DECaLS)",
        f"Control: null_star\n(SNR={args.snr:.0f})",
        f"monochromatic_r_flash\n(SNR={args.snr:.0f}, r-only)",
        f"impossible_color_gz\n(SNR={args.snr:.0f}, g+z, r=0)",
        f"offcenter_geometric_triad\n(SNR={args.snr:.0f}, normal color)",
    ]

    sample_indices = [0, 7, 19, 42]
    rng = np.random.default_rng(123)

    fig, axes = plt.subplots(len(sample_indices), len(labels), figsize=(15, 11.5), dpi=150)
    for row_idx, img_idx in enumerate(sample_indices):
        orig = images[img_idx]
        sig = sky_sigmas[img_idx]
        axes[row_idx, 0].imshow(decals_grz_to_rgb(orig), origin="lower")
        axes[row_idx, 0].set_ylabel(f"Cutout #{img_idx}", fontsize=10, fontweight="bold")

        for col_idx, cls in enumerate(classes, start=1):
            inj, meta = inject_anomaly(
                orig,
                injection_class=cls,
                target_snr=args.snr,
                radial_offset_px=34.0,
                psf_fwhm_px=fwhm,
                sky_sigmas=sig,
                stellar_locus=locus,
                rng=rng,
            )
            ax = axes[row_idx, col_idx]
            ax.imshow(decals_grz_to_rgb(inj), origin="lower")
            # Subtle dashed circle around injection site for human inspection
            y0, x0 = meta.center_yx
            circ = plt.Circle((x0, y0), radius=12, fill=False, edgecolor="yellow", lw=0.8, ls="--", alpha=0.75)
            ax.add_patch(circ)

    for col_idx, title in enumerate(labels):
        axes[0, col_idx].set_title(title, fontsize=10, fontweight="bold")

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"Synthetic Injection Diagnostic Contact Sheet (PSF FWHM g/r/z = {fwhm[0]:.1f}/{fwhm[1]:.1f}/{fwhm[2]:.1f} px)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()
    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved contact sheet to {args.out_png}")

    # Also save an SNR sweep figure for one cutout across SNR = [15, 40, 100, 250]
    snr_png = args.out_png.with_name("phase2_snr_sweep.png")
    snrs = [15.0, 40.0, 100.0, 250.0]
    fig2, axes2 = plt.subplots(len(classes), len(snrs), figsize=(12, 11.5), dpi=150)
    orig = images[7]
    sig = sky_sigmas[7]
    for r_idx, cls in enumerate(classes):
        for c_idx, snr_val in enumerate(snrs):
            sub_rng = np.random.default_rng(999 + r_idx)  # fixed position across SNR sweep
            inj, meta = inject_anomaly(
                orig,
                injection_class=cls,
                target_snr=snr_val,
                radial_offset_px=34.0,
                psf_fwhm_px=fwhm,
                sky_sigmas=sig,
                stellar_locus=locus,
                rng=sub_rng,
            )
            ax = axes2[r_idx, c_idx]
            ax.imshow(decals_grz_to_rgb(inj), origin="lower")
            y0, x0 = meta.center_yx
            circ = plt.Circle((x0, y0), radius=12, fill=False, edgecolor="yellow", lw=0.8, ls="--", alpha=0.75)
            ax.add_patch(circ)
            if r_idx == 0:
                ax.set_title(f"SNR = {snr_val:.0f}", fontsize=11, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(cls, fontsize=10, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    fig2.suptitle("SNR Sweep Across All Injection Classes (Cutout #7)", fontsize=12, fontweight="bold", y=0.99)
    plt.tight_layout()
    fig2.savefig(snr_png, bbox_inches="tight")
    plt.close(fig2)
    print(f"Saved SNR sweep to {snr_png}")


if __name__ == "__main__":
    main()
