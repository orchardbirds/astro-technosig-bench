"""Generate clean, publication-quality figures in docs/figures/ for GitHub README and write-up."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path("/Users/dan/Documents/danfun/astro-technosig-bench")
    fig_dir = root / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    global_res = json.loads((root / "outputs/phase4_results/benchmark_results.json").read_text())
    patch_res = json.loads((root / "outputs/phase5_patch/patch_results.json").read_text())
    offset_res = json.loads((root / "outputs/phase5_offset_ablation/offset_ablation_results.json").read_text())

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

    # ------------------------------------------------------------------
    # Fig 1: Global 5-Rung Ladder vs. Spatial Patch-Token (PatchCore)
    # ------------------------------------------------------------------
    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.8), dpi=180, sharey=True)

    global_specs = [
        ("dinov2_vitb14", "1. DINOv2 (Global CLS)", "#1f77b4", "-", "o"),
        ("astrodino", "2. AstroDINO (Global CLS)", "#2ca02c", "-", "o"),
        ("astroclip", "3. AstroCLIP (Contrastive)", "#9467bd", "-", "o"),
        ("aion_base", "4. AION-1 Base (Mean Tok)", "#e377c2", "-", "o"),
        ("zoobot_convnext_nano", "5. Zoobot (Global Pool)", "#bcbd22", "-", "o"),
    ]
    patch_specs = [
        ("astrodino_patch", "AstroDINO-Patch (12x12)", "#2ca02c", "--", "^"),
        ("zoobot_convnext_nano_patch", "Zoobot-Patch (7x7)", "#bcbd22", "--", "^"),
        ("dinov2_vitb14_patch", "DINOv2-Patch (16x16)", "#1f77b4", "--", "^"),
    ]

    for ax, cls in zip(axes, classes):
        for m, label, col, ls, mk in global_specs:
            ys = [global_res[m]["cells"][cls][str(s)]["knn"]["auroc"] for s in snrs]
            ax.plot(snrs, ys, linestyle=ls, marker=mk, lw=2.0, ms=5.5, color=col, alpha=0.85, label=label)
        for m, label, col, ls, mk in patch_specs:
            ys = [patch_res[m]["cells"][cls][str(s)]["max_patch"]["auroc"] for s in snrs]
            ax.plot(snrs, ys, linestyle=ls, marker=mk, lw=2.3, ms=6.5, color=col, label=label)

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
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.14),
        frameon=True,
        fontsize=9,
    )
    fig.suptitle(
        "Optical Technosignature Sensitivity Across the Specialization Ladder: Global Pooling vs. Spatial Patch Tokens",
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
        for m, label, col, ls, mk in global_specs:
            ys = [global_res[m]["cells"][cls][str(s)]["normalized_delta_z"] for s in snrs]
            ax.plot(snrs, ys, linestyle="-", marker="s", lw=2.2, ms=5.5, color=col, label=label)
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
        fontsize=9,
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
    model_order = ["dinov2_vitb14", "astrodino", "astroclip", "aion_base", "zoobot_convnext_nano"]
    short_names = ["1. DINOv2", "2. AstroDINO", "3. AstroCLIP", "4. AION-1", "5. Zoobot"]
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

    # Copy the crisp AstroDINO spatial heatmaps into docs/figures/ as Fig 4
    src_hm = root / "outputs/phase5_patch/heatmaps_astrodino.png"
    if src_hm.exists():
        (fig_dir / "fig4_patch_heatmaps_astrodino.png").write_bytes(src_hm.read_bytes())

    print(f"Saved all publication figures to {fig_dir}")


if __name__ == "__main__":
    main()
