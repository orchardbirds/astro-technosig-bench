"""Generate clean, publication-quality figures in docs/figures/ with uniform legend labeling."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def main() -> None:
    root = Path("/Users/dan/Documents/danfun/astro-technosig-bench")
    fig_dir = root / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    global_res = json.loads((root / "outputs/phase4_results/benchmark_results.json").read_text())
    patch_res = json.loads((root / "outputs/phase5_patch/patch_results.json").read_text())
    offset_res = json.loads((root / "outputs/phase5_offset_ablation/offset_ablation_results.json").read_text())
    classical_res = json.loads(
        (root / "outputs/phase6_hardening/polish_controls.json").read_text()
    )["classical_color_simplex"]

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

    model_colors = {
        "dinov2_vitb14": "#1f77b4",
        "astrodino": "#2ca02c",
        "astroclip": "#9467bd",
        "aion_base": "#e377c2",
        "zoobot_convnext_nano": "#bcbd22",
    }
    model_names = {
        "dinov2_vitb14": "DINOv2",
        "astrodino": "AstroDINO",
        "astroclip": "AstroCLIP",
        "aion_base": "AION-1 Base",
        "zoobot_convnext_nano": "Zoobot",
    }
    model_order = [
        "dinov2_vitb14",
        "astrodino",
        "astroclip",
        "aion_base",
        "zoobot_convnext_nano",
    ]
    patch_models = ["dinov2_vitb14", "astrodino", "aion_base", "zoobot_convnext_nano"]

    # ------------------------------------------------------------------
    # Fig 1: Global 5-Rung Ladder vs. Spatial Patch-Token + Classical Baseline
    # ------------------------------------------------------------------
    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.9), dpi=180, sharey=True)

    for ax, cls in zip(axes, classes):
        # Unsupervised Classical Photometric Color-Simplex baseline
        c_ys = [classical_res[str(s)][cls]["bg500"]["auroc"] for s in snrs]
        ax.plot(snrs, c_ys, linestyle="-.", marker="x", lw=1.7, ms=5.5, color="#333333", alpha=0.85)

        for m in model_order:
            ys = [global_res[m]["cells"][cls][str(s)]["knn"]["auroc"] for s in snrs]
            ax.plot(
                snrs,
                ys,
                linestyle="-",
                marker="o",
                lw=2.0,
                ms=5.5,
                color=model_colors[m],
                alpha=0.88,
            )
        for m in patch_models:
            ys = [patch_res[f"{m}_patch"]["cells"][cls][str(s)]["max_patch"]["auroc"] for s in snrs]
            ax.plot(
                snrs,
                ys,
                linestyle="--",
                marker="^",
                lw=2.3,
                ms=6.5,
                color=model_colors[m],
            )

        ax.axhline(0.5, color="gray", ls=":", lw=1.1, alpha=0.8)
        ax.set_xscale("log")
        ax.set_xticks(snrs)
        ax.set_xticklabels([str(s) for s in snrs])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_ylim(0.42, 1.03)
        ax.set_xlabel("Matched-Filter Injected SNR")
        ax.set_title(class_titles[cls], fontsize=10.5, fontweight="bold")
        ax.grid(alpha=0.25)

    axes[0].set_ylabel("Anomaly Detection AUROC\n(Held-out Real N=500 vs. Injected N=100)")

    # Clean 2-row x 5-column aligned legend + Classical baseline in row 2 col 3
    legend_handles = []
    legend_labels = []
    for m in model_order:
        col = model_colors[m]
        name = model_names[m]
        legend_handles.append(Line2D([0], [0], color=col, ls="-", marker="o", lw=2.0, ms=5.5))
        legend_labels.append(f"{name} (Global)")

        if m in patch_models:
            legend_handles.append(Line2D([0], [0], color=col, ls="--", marker="^", lw=2.3, ms=6.5))
            legend_labels.append(f"{name} (Patch)")
        elif m == "astroclip":
            legend_handles.append(Line2D([0], [0], color="#333333", ls="-.", marker="x", lw=1.7, ms=5.5))
            legend_labels.append("Classical (Color Simplex)")
        else:
            legend_handles.append(Line2D([0], [0], color="none"))
            legend_labels.append("")

    fig.legend(
        legend_handles,
        legend_labels,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, -0.14),
        frameon=True,
        fontsize=9.2,
        columnspacing=1.3,
    )
    fig.suptitle(
        "Optical Technosignature Sensitivity Across the Specialization Ladder: Global vs. Spatial Patch Scoring",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(fig_dir / "fig1_specialization_ladder_auroc.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 2: Paired Signal Survival (Delta-z)
    # ------------------------------------------------------------------
    fig2, axes2 = plt.subplots(1, 4, figsize=(18.5, 4.5), dpi=180, sharey=True)
    for ax, cls in zip(axes2, classes):
        for m in model_order:
            ys = [global_res[m]["cells"][cls][str(s)]["normalized_delta_z"] for s in snrs]
            ax.plot(
                snrs,
                ys,
                linestyle="-",
                marker="s",
                lw=2.2,
                ms=5.5,
                color=model_colors[m],
                label=f"{model_names[m]} (Global)",
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(snrs)
        ax.set_xticklabels([str(s) for s in snrs])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel("Matched-Filter Injected SNR")
        ax.set_title(class_titles[cls], fontsize=10.5, fontweight="bold")
        ax.grid(alpha=0.25)
    axes2[0].set_ylabel("Normalized Embedding Shift\n(Δz / median dataset cosine dist)")
    handles2, labels2 = axes2[0].get_legend_handles_labels()
    fig2.legend(
        handles2,
        labels2,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, -0.10),
        frameon=True,
        fontsize=9.2,
    )
    fig2.suptitle(
        "Signal Survival: Paired Embedding Shift (Δz) Before & After Injection",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig2.savefig(fig_dir / "fig2_signal_survival_delta_z.png", bbox_inches="tight")
    plt.close(fig2)

    # ------------------------------------------------------------------
    # Fig 3: On-Galaxy (0 px) vs Off-Center (34 px) Mechanism Proof
    # ------------------------------------------------------------------
    short_names = [model_names[m] for m in model_order]
    ab_classes = ["null_star", "monochromatic_r_flash", "impossible_color_gz"]

    fig3, axes3 = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=180, sharey=True)
    x = np.arange(len(model_order))
    width = 0.36
    for ax, cls in zip(axes3, ab_classes):
        y0 = [offset_res[m][cls]["offset_0px"]["250"]["knn"]["auroc"] for m in model_order]
        y34 = [offset_res[m][cls]["offset_34px"]["250"]["knn"]["auroc"] for m in model_order]
        b1 = ax.bar(x - width / 2, y0, width, label="On-Galaxy (0 px)", color="#2b6cb0")
        b2 = ax.bar(x + width / 2, y34, width, label="Off-Center (34 px)", color="#dd6b20")
        ax.axhline(0.5, color="gray", ls=":", lw=1.1, alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(short_names, rotation=18, ha="right")
        ax.set_ylim(0.38, 1.06)
        ax.set_title(class_titles[cls], fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.012,
                    f"{h:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
    axes3[0].set_ylabel("k-NN Cosine AUROC (SNR = 250)")
    axes3[-1].legend(loc="upper right", fontsize=9.5, frameon=True)
    fig3.suptitle(
        "Mechanism Test: On-Galaxy (0 px) vs. Off-Center (34 px) with Tightened Point-Source PSF",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig3.savefig(fig_dir / "fig3_offset_mechanism_ablation.png", bbox_inches="tight")
    plt.close(fig3)

    # Fig 4: AstroDINO Patch Heatmaps; Fig 5: AION-1 Codec Signal Erasure
    src_hm = root / "outputs/phase5_patch/heatmaps_astrodino.png"
    if src_hm.exists():
        (fig_dir / "fig4_patch_heatmaps_astrodino.png").write_bytes(src_hm.read_bytes())
    src_aion = root / "outputs/phase6_hardening/aion_codec_reconstruction.png"
    if src_aion.exists():
        (fig_dir / "fig5_aion_codec_erasure.png").write_bytes(src_aion.read_bytes())

    print(f"Saved all publication figures to {fig_dir}")


if __name__ == "__main__":
    main()
