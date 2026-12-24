"""Generate publication-quality vector PDF + 300-DPI PNG figures for the OJA N=10,000 manuscript.

Outputs in docs/figures/ (both .pdf and .png for every figure):
  - fig0_snr_sweep_cutouts: linear-flux Moffat-PSF SNR sweep (re-exported to PDF + PNG)
  - fig1_specialization_ladder_auroc: 10k 4-panel Global vs. PatchCore + Classical Color-Simplex
  - fig2_signal_survival_delta_z: 10k 4-panel paired embedding shift Delta-z
  - fig3_radial_sensitivity_profile: Continuous radial sensitivity curve (0..56 px)
  - fig4_multiband_and_cosmic_ray: All-band narrowband (g/r/z) + Cosmic-Ray vs. Moffat-PSF test
  - fig5_aion_codec_erasure: AION-1 discrete ImageCodec multi-band flux survival & color fidelity
  - fig6_patch_heatmaps_astrodino: Qualitative AstroDINO (Patch) spatial localization heatmaps
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from astro_technosig_bench.injector import inject_anomaly
from astro_technosig_bench.viz import decals_grz_to_rgb


def save_both(fig: plt.Figure, out_stem: Path) -> None:
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path("/Users/dan/Documents/danfun/astro-technosig-bench")
    res_dir = root / "outputs/oja_10k"
    fig_dir = root / "docs/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.5,
            "axes.titlesize": 10.0,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    model_order = [
        "dinov2_vitb14",
        "astrodino",
        "astroclip",
        "aion_base",
        "zoobot_convnext_nano",
    ]
    patch_models = ["dinov2_vitb14", "astrodino", "aion_base", "zoobot_convnext_nano"]
    model_names = {
        "dinov2_vitb14": "DINOv2",
        "astrodino": "AstroDINO",
        "astroclip": "AstroCLIP",
        "aion_base": "AION-1 Base",
        "zoobot_convnext_nano": "Zoobot",
    }
    model_colors = {
        "dinov2_vitb14": "#1f77b4",
        "astrodino": "#2ca02c",
        "astroclip": "#9467bd",
        "aion_base": "#e377c2",
        "zoobot_convnext_nano": "#bcbd22",
    }
    classes = [
        "null_star",
        "monochromatic_r_flash",
        "impossible_color_gz",
        "offcenter_geometric_triad",
    ]
    class_titles = {
        "null_star": "Control: null_star\n(normal stellar color)",
        "monochromatic_r_flash": "Monochromatic r-Flash\n(narrowband laser beacon)",
        "impossible_color_gz": "Impossible Color (g+z, r=0)\n(non-thermal spectrum)",
        "offcenter_geometric_triad": "Geometric Triad\n(normal color, spatial pattern)",
    }
    snrs = [15, 40, 100, 250]

    models_data = {m: json.loads((res_dir / f"model_{m}.json").read_text()) for m in model_order}
    classical = json.loads((res_dir / "classical_color_simplex.json").read_text())
    radial = json.loads((res_dir / "radial_sensitivity_curve.json").read_text())
    multiband = json.loads((res_dir / "multiband_and_cosmic_ray.json").read_text())
    classical_mb = json.loads((res_dir / "classical_multiband_cr.json").read_text())
    codec_audit = json.loads((res_dir / "aion_codec_multiband_audit.json").read_text())

    # ------------------------------------------------------------------
    # Fig 0: Clean SNR Sweep Visual Panel (from decals_10000.npz, PDF + PNG)
    # ------------------------------------------------------------------
    data10k = np.load(root / "data/decals_10000.npz")
    stats10k = json.loads((root / "data/decals_10000_stats.json").read_text())
    base_img = data10k["images"][9502]
    base_sig = data10k["sky_sigmas"][9502]
    psf = stats10k["unresolved_seeing_psf_fwhm_px"]
    psf_fwhm = (float(psf["g"]), float(psf["r"]), float(psf["z"]))
    locus = np.asarray(stats10k["compact_source_flux_ratios_grz"], dtype=np.float32)

    fig0, axes0 = plt.subplots(4, 4, figsize=(8.8, 8.8))
    row_labels = [
        "null_star\n(control)",
        "monochromatic\nr-flash",
        "impossible\ncolor (g+z)",
        "geometric\ntriad",
    ]
    for r_i, cls in enumerate(classes):
        for c_i, snr in enumerate(snrs):
            rng = np.random.default_rng(777 + r_i)
            inj, meta = inject_anomaly(
                base_img,
                injection_class=cls,  # type: ignore[arg-type]
                target_snr=float(snr),
                radial_offset_px=34.0,
                psf_fwhm_px=psf_fwhm,
                sky_sigmas=base_sig,
                stellar_locus=locus,
                rng=rng,
            )
            ax = axes0[r_i, c_i]
            ax.imshow(decals_grz_to_rgb(inj), origin="lower")
            y0, x0 = meta.center_yx
            ax.add_patch(plt.Circle((x0, y0), radius=10, fill=False, edgecolor="#ffea00", lw=0.9, ls="--"))
            ax.set_xticks([])
            ax.set_yticks([])
            if r_i == 0:
                ax.set_title(f"SNR = {snr}")
            if c_i == 0:
                ax.set_ylabel(row_labels[r_i])
    fig0.suptitle("Linear-Flux Synthetic Injection SNR Sweep (DECaLS g, r, z; r = 34 px)", y=0.995)
    plt.tight_layout()
    save_both(fig0, fig_dir / "fig0_snr_sweep_cutouts")

    # ------------------------------------------------------------------
    # Fig 1: Global 5-Rung Ladder vs. Spatial Patch-Token + Classical Color-Simplex (N=10,000)
    # ------------------------------------------------------------------
    fig1, axes1 = plt.subplots(1, 4, figsize=(15.5, 4.1), sharey=True)
    for ax, cls in zip(axes1, classes):
        c_ys = [classical["cells"][cls][str(s)]["auroc"] for s in snrs]
        ax.plot(snrs, c_ys, linestyle="-.", marker="x", lw=1.6, ms=5.0, color="#333333", alpha=0.88)

        for m in model_order:
            ys = [models_data[m]["global"][cls][str(s)]["knn"]["auroc"] for s in snrs]
            ax.plot(snrs, ys, linestyle="-", marker="o", lw=1.8, ms=4.8, color=model_colors[m], alpha=0.90)
        for m in patch_models:
            ys = [models_data[m]["patch"]["cells"][cls][str(s)]["max_patch"]["auroc"] for s in snrs]
            ax.plot(snrs, ys, linestyle="--", marker="^", lw=2.1, ms=5.5, color=model_colors[m])

        ax.axhline(0.5, color="gray", ls=":", lw=1.0, alpha=0.8)
        ax.set_xscale("log")
        ax.set_xticks(snrs)
        ax.set_xticklabels([str(s) for s in snrs])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_ylim(0.40, 1.03)
        ax.set_xlabel("Matched-Filter Injected SNR")
        ax.set_title(class_titles[cls])
        ax.grid(alpha=0.25)

    axes1[0].set_ylabel("Anomaly Detection AUROC\n(Disjoint Real N=2,500 vs. Injected N=500)")

    legend_handles = []
    legend_labels = []
    for m in model_order:
        col = model_colors[m]
        name = model_names[m]
        legend_handles.append(Line2D([0], [0], color=col, ls="-", marker="o", lw=1.8, ms=4.8))
        legend_labels.append(f"{name} (Global)")
        if m in patch_models:
            legend_handles.append(Line2D([0], [0], color=col, ls="--", marker="^", lw=2.1, ms=5.5))
            legend_labels.append(f"{name} (Patch)")
        else:
            legend_handles.append(Line2D([0], [0], color="#333333", ls="-.", marker="x", lw=1.6, ms=5.0))
            legend_labels.append("Classical (Color Simplex)")

    fig1.legend(
        legend_handles,
        legend_labels,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, -0.17),
        frameon=True,
        columnspacing=1.2,
    )
    plt.tight_layout()
    save_both(fig1, fig_dir / "fig1_specialization_ladder_auroc")

    # ------------------------------------------------------------------
    # Fig 2: Paired Signal Survival (Normalized Delta-z, N=10,000)
    # ------------------------------------------------------------------
    fig2, axes2 = plt.subplots(1, 4, figsize=(15.5, 3.8), sharey=True)
    for ax, cls in zip(axes2, classes):
        for m in model_order:
            ys = [models_data[m]["global"][cls][str(s)]["normalized_delta_z"] for s in snrs]
            ax.plot(
                snrs,
                ys,
                linestyle="-",
                marker="s",
                lw=1.9,
                ms=4.8,
                color=model_colors[m],
                label=f"{model_names[m]} (Global)",
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(snrs)
        ax.set_xticklabels([str(s) for s in snrs])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel("Matched-Filter Injected SNR")
        ax.set_title(class_titles[cls])
        ax.grid(alpha=0.25)
    axes2[0].set_ylabel("Normalized Paired Shift\n(Delta-z / median ref cosine dist)")
    h2, l2 = axes2[0].get_legend_handles_labels()
    fig2.legend(h2, l2, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.12), frameon=True)
    plt.tight_layout()
    save_both(fig2, fig_dir / "fig2_signal_survival_delta_z")

    # ------------------------------------------------------------------
    # Fig 3: Continuous Radial Sensitivity Profile (0..56 px, SNR=250)
    # ------------------------------------------------------------------
    radii = [0, 8, 16, 24, 34, 46, 56]
    rad_classes = ["null_star", "monochromatic_r_flash", "impossible_color_gz"]
    fig3, axes3 = plt.subplots(1, 3, figsize=(14.5, 4.1), sharey=True)

    for ax, cls in zip(axes3, rad_classes):
        for m in model_order:
            ys = [radial[m]["global"][cls][str(r)]["auroc"] for r in radii]
            ax.plot(radii, ys, ls="-", marker="o", lw=1.8, ms=4.8, color=model_colors[m], alpha=0.88)
        for m in ["astrodino", "aion_base"]:
            ys = [radial[m]["patch"][cls][str(r)]["auroc"] for r in radii]
            ax.plot(radii, ys, ls="--", marker="^", lw=2.2, ms=5.8, color=model_colors[m])

        ax.axvline(2.86, color="#9467bd", ls=":", lw=1.2, alpha=0.85)
        ax.axvline(48.0, color="#e377c2", ls=":", lw=1.2, alpha=0.85)
        ax.axhline(0.5, color="gray", ls=":", lw=1.0, alpha=0.75)
        ax.text(4.0, 0.97, "DESI fiber\n(0.75\")", fontsize=7.5, color="#6b3fa0", va="top")
        ax.text(46.8, 0.97, "AION FOV\n(48 px)", fontsize=7.5, color="#b8428c", ha="right", va="top")
        ax.set_xticks(radii)
        ax.set_ylim(0.41, 1.03)
        ax.set_xlabel("Radial Distance from Galaxy Center (px)")
        ax.set_title(class_titles[cls])
        ax.grid(alpha=0.25)

    axes3[0].set_ylabel("Anomaly Detection AUROC (SNR = 250)")
    h3 = [
        Line2D([0], [0], color=model_colors[m], ls="-", marker="o", lw=1.8, ms=4.8) for m in model_order
    ] + [
        Line2D([0], [0], color=model_colors["astrodino"], ls="--", marker="^", lw=2.2, ms=5.8),
        Line2D([0], [0], color=model_colors["aion_base"], ls="--", marker="^", lw=2.2, ms=5.8),
    ]
    l3 = [f"{model_names[m]} (Global)" for m in model_order] + [
        "AstroDINO (Patch)",
        "AION-1 Base (Patch)",
    ]
    fig3.legend(h3, l3, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.17), frameon=True)
    plt.tight_layout()
    save_both(fig3, fig_dir / "fig3_radial_sensitivity_profile")

    # ------------------------------------------------------------------
    # Fig 4: All-Band Narrowband Flashes (g/r/z) & Cosmic-Ray vs. Moffat-PSF Discrimination
    # ------------------------------------------------------------------
    fig4, (ax4a, ax4b) = plt.subplots(1, 2, figsize=(12.8, 4.3))

    # Panel A: g-only, r-only, z-only, and 1-px cosmic ray (PatchCore + Classical at SNR=250)
    mb_cats = [
        ("monochromatic_g_flash", "g-only\nFlash"),
        ("monochromatic_r_flash", "r-only\nFlash"),
        ("monochromatic_z_flash", "z-only\nFlash"),
        ("cosmic_ray_r_hit", "1-px r\nCosmic Ray"),
    ]
    bar_models = [
        ("astrodino", "AstroDINO (Patch)", model_colors["astrodino"]),
        ("dinov2_vitb14", "DINOv2 (Patch)", model_colors["dinov2_vitb14"]),
        ("aion_base", "AION-1 Base (Patch)", model_colors["aion_base"]),
        ("zoobot_convnext_nano", "Zoobot (Patch)", model_colors["zoobot_convnext_nano"]),
        ("classical", "Classical (Color Simplex)", "#444444"),
    ]
    x = np.arange(len(mb_cats))
    w = 0.16
    for idx, (mkey, mlabel, mcol) in enumerate(bar_models):
        vals = []
        for ckey, _ in mb_cats:
            if mkey == "classical":
                vals.append(classical_mb["cells"][ckey]["250"]["auroc"])
            else:
                vals.append(multiband[mkey]["patch"][ckey]["250"]["auroc"])
        bars = ax4a.bar(x + (idx - 2) * w, vals, width=w, label=mlabel, color=mcol, alpha=0.92)
        for b in bars:
            h = b.get_height()
            ax4a.text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=6.6)
    ax4a.axhline(0.5, color="gray", ls=":", lw=1.0)
    ax4a.set_xticks(x)
    ax4a.set_xticklabels([lbl for _, lbl in mb_cats])
    ax4a.set_ylim(0.40, 1.08)
    ax4a.set_ylabel("AUROC vs. Real Background (SNR = 250)")
    ax4a.set_title("(a) Multi-Band Narrowband Flashes vs. 1-Pixel Cosmic Ray")
    ax4a.legend(loc="upper right", fontsize=7.6, frameon=True)
    ax4a.grid(axis="y", alpha=0.25)

    # Panel B: Direct Moffat-PSF r-flash vs. 1-pixel r Cosmic-Ray separation across SNR
    abl_snrs = [40, 100, 250]
    for mkey, mlabel, mcol in bar_models:
        if mkey == "classical":
            ys = [classical_mb["flash_vs_cosmic_ray"][str(s)] for s in abl_snrs]
            ax4b.plot(abl_snrs, ys, ls="-.", marker="x", lw=1.8, ms=6.0, color=mcol, label=mlabel)
        else:
            ys = [multiband[mkey]["flash_vs_cosmic_ray"]["patch"][str(s)] for s in abl_snrs]
            ax4b.plot(abl_snrs, ys, ls="--", marker="^", lw=2.1, ms=6.2, color=mcol, label=mlabel)
    ax4b.axhline(0.5, color="gray", ls=":", lw=1.0)
    ax4b.set_xscale("log")
    ax4b.set_xticks(abl_snrs)
    ax4b.set_xticklabels([str(s) for s in abl_snrs])
    ax4b.xaxis.set_minor_formatter(plt.NullFormatter())
    ax4b.set_ylim(0.28, 1.05)
    ax4b.set_xlabel("Matched-Filter Injected SNR")
    ax4b.set_ylabel("Direct AUROC (Moffat-PSF r-Flash > 1-px Cosmic Ray)")
    ax4b.set_title("(b) PSF-Matched Flash vs. Single-Pixel Cosmic-Ray Separation")
    ax4b.grid(alpha=0.25)
    ax4b.text(
        43,
        0.31,
        "Below 0.50: detector flags 1-px cosmic rays\nmore strongly than PSF-matched flashes",
        fontsize=7.6,
        color="#555555",
    )
    plt.tight_layout()
    save_both(fig4, fig_dir / "fig4_multiband_and_cosmic_ray")

    # ------------------------------------------------------------------
    # Fig 5: AION-1 Discrete ImageCodec Multi-Band Signal Survival Audit (SNR=250)
    # ------------------------------------------------------------------
    codec_classes = [
        ("null_star", "null_star"),
        ("monochromatic_g_flash", "g-only\nflash"),
        ("monochromatic_r_flash", "r-only\nflash"),
        ("monochromatic_z_flash", "z-only\nflash"),
        ("cosmic_ray_r_hit", "1-px r\ncosmic ray"),
        ("impossible_color_gz", "impossible\ncolor (g+z)"),
        ("offcenter_geometric_triad", "geometric\ntriad"),
    ]
    fig5, ax5 = plt.subplots(figsize=(9.5, 3.8))
    xc = np.arange(len(codec_classes))
    wc = 0.36
    surv_vals = [codec_audit[c]["250"]["median_flux_survival"] for c, _ in codec_classes]
    cos_vals = [codec_audit[c]["250"]["median_color_cosine_fidelity"] for c, _ in codec_classes]
    b1 = ax5.bar(xc - wc / 2, surv_vals, width=wc, color="#d95f02", label="Projected Aperture Flux Survival")
    b2 = ax5.bar(xc + wc / 2, cos_vals, width=wc, color="#7570b3", label="3-Band Color Cosine Fidelity")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax5.text(
                b.get_x() + b.get_width() / 2,
                max(h, 0.0) + 0.02,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax5.axhline(1.0, color="gray", ls=":", lw=1.0)
    ax5.set_xticks(xc)
    ax5.set_xticklabels([lbl for _, lbl in codec_classes])
    ax5.set_ylim(-0.10, 1.24)
    ax5.set_ylabel("Codec Reconstruction Fidelity (SNR = 250)")
    ax5.set_title("AION-1 Discrete ImageCodec Signal Survival Across Classes (96x96 Codec FOV, N=50)", pad=18)
    ax5.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02), frameon=True)
    ax5.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    save_both(fig5, fig_dir / "fig5_aion_codec_erasure")

    # Copy qualitative AstroDINO heatmap as Fig 6 PNG (and wrap into vector PDF frame)
    src_hm = root / "outputs/phase5_patch/heatmaps_astrodino.png"
    if src_hm.exists():
        img_hm = plt.imread(src_hm)
        fig6, ax6 = plt.subplots(figsize=(6.8, 11.2))
        ax6.imshow(img_hm)
        ax6.axis("off")
        save_both(fig6, fig_dir / "fig6_patch_heatmaps_astrodino")

    print(f"Saved all OJA vector PDF + 300-DPI PNG figures to {fig_dir}")


if __name__ == "__main__":
    main()
