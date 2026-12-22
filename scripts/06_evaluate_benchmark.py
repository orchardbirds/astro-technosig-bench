"""Phase 4: Evaluate all cached model embeddings and generate sensitivity & Delta-z plots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from astro_technosig_bench.eval import (
    compute_retrieval_metrics,
    l2_normalize,
    paired_cosine_shift,
    score_isolation_forest,
    score_knn_cosine,
)

MODEL_ORDER = [
    "dinov2_vitb14",
    "astrodino",
    "astroclip",
    "aion_base",
    "zoobot_convnext_nano",
]

MODEL_LABELS = {
    "dinov2_vitb14": "1. DINOv2 (Generalist SSL)",
    "astrodino": "2. AstroDINO (Astro SSL)",
    "astroclip": "3. AstroCLIP (Astro Contrastive)",
    "aion_base": "4. AION-1 Base (Astro Omnimodal)",
    "zoobot_convnext_nano": "5. Zoobot (Astro Supervised)",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate cached embeddings and plot sensitivity curves.")
    parser.add_argument("--bench-npz", type=Path, default=Path("data/benchmark_pilot_v1.npz"))
    parser.add_argument("--bench-meta", type=Path, default=Path("data/benchmark_pilot_v1_meta.json"))
    parser.add_argument("--emb-dir", type=Path, default=Path("embeddings"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/phase4_results"))
    parser.add_argument("--k", type=int, default=10, help="k for k-NN cosine outlier scorer.")
    args = parser.parse_args()

    bench = np.load(args.bench_npz)
    ref_idx = bench["ref_indices"]
    bg_idx = bench["bg_test_indices"]
    meta = json.loads(args.bench_meta.read_text())
    classes: list[str] = meta["classes"]
    snrs: list[float] = meta["snrs"]
    records: list[dict] = meta["records"]

    available = [m for m in MODEL_ORDER if (args.emb_dir / f"{m}.npz").exists()]
    if not available:
        raise FileNotFoundError(f"No cached embeddings found in {args.emb_dir}")
    print(f"Evaluating models: {available}")

    results: dict[str, dict] = {}

    for model_name in available:
        d = np.load(args.emb_dir / f"{model_name}.npz")
        real_emb = d["real_embeddings"].astype(np.float32)
        inj_emb = d["injected_embeddings"].astype(np.float32)

        ref_emb = real_emb[ref_idx]
        bg_emb = real_emb[bg_idx]

        # Typical pairwise cosine distance in reference pool (for normalizing Delta-z)
        ref_norm = l2_normalize(ref_emb)
        rng = np.random.default_rng(0)
        p_a = ref_norm[rng.integers(0, len(ref_norm), size=2000)]
        p_b = ref_norm[rng.integers(0, len(ref_norm), size=2000)]
        median_ref_dist = float(np.median(1.0 - np.clip(np.sum(p_a * p_b, axis=1), -1.0, 1.0)))

        # Fit outlier scorers ONCE on ref_emb, score held-out bg_emb and all inj_emb
        bg_knn = score_knn_cosine(ref_emb, bg_emb, k=args.k)
        inj_knn = score_knn_cosine(ref_emb, inj_emb, k=args.k)

        bg_iso = score_isolation_forest(ref_emb, bg_emb, seed=42)
        inj_iso = score_isolation_forest(ref_emb, inj_emb, seed=42)

        model_res: dict[str, dict] = {
            "embedding_dim": int(real_emb.shape[1]),
            "median_ref_cosine_dist": median_ref_dist,
            "cells": {},
        }

        for cls in classes:
            model_res["cells"][cls] = {}
            for snr in snrs:
                rows = [r for r in records if r["injection_class"] == cls and r["snr"] == snr]
                inj_rows = np.array([r["inj_row"] for r in rows], dtype=int)
                base_rows = np.array([r["base_index"] for r in rows], dtype=int)

                dz = paired_cosine_shift(real_emb[base_rows], inj_emb[inj_rows])
                knn_metrics = compute_retrieval_metrics(bg_knn, inj_knn[inj_rows])
                iso_metrics = compute_retrieval_metrics(bg_iso, inj_iso[inj_rows])

                model_res["cells"][cls][str(int(snr))] = {
                    "median_delta_z": float(np.median(dz)),
                    "normalized_delta_z": float(np.median(dz) / max(median_ref_dist, 1e-8)),
                    "knn": knn_metrics,
                    "isoforest": iso_metrics,
                }

        # Compute delta-z ratio relative to null_star at each SNR
        for cls in classes:
            for snr in snrs:
                skey = str(int(snr))
                null_dz = model_res["cells"]["null_star"][skey]["median_delta_z"]
                cls_dz = model_res["cells"][cls][skey]["median_delta_z"]
                model_res["cells"][cls][skey]["delta_z_vs_null_ratio"] = float(
                    cls_dz / max(null_dz, 1e-10)
                )

        results[model_name] = model_res

    args.out_dir.mkdir(parents=True, exist_ok=True)
    res_json = args.out_dir / "benchmark_results.json"
    res_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full metrics JSON to {res_json}")

    # Print crisp console summary tables
    print("\n=== k-NN Cosine AUROC (Held-out Real N=500 vs. Injected N=100) ===")
    header = f"{'Model':<24} | " + " | ".join(f"{cls[:14]:>14}" for cls in classes)
    for snr in snrs:
        skey = str(int(snr))
        print(f"\n--- SNR = {skey} ---")
        print(header)
        print("-" * len(header))
        for m in available:
            vals = [results[m]["cells"][c][skey]["knn"]["auroc"] for c in classes]
            print(f"{m:<24} | " + " | ".join(f"{v:14.3f}" for v in vals))

    print("\n=== Paired Signal Survival: Delta-z Ratio vs. null_star (SNR = 250) ===")
    print(header)
    print("-" * len(header))
    for m in available:
        vals = [results[m]["cells"][c]["250"]["delta_z_vs_null_ratio"] for c in classes]
        print(f"{m:<24} | " + " | ".join(f"{v:14.2f}x" for v in vals))

    # Plot 1: k-NN AUROC sensitivity curves vs. SNR (4 subplots, one per class)
    fig, axes = plt.subplots(1, len(classes), figsize=(17, 4.3), dpi=160, sharey=True)
    colors = plt.cm.tab10(np.linspace(0, 0.8, len(available)))
    for ax, cls in zip(axes, classes):
        for m, col in zip(available, colors):
            ys = [results[m]["cells"][cls][str(int(s))]["knn"]["auroc"] for s in snrs]
            ax.plot(snrs, ys, marker="o", lw=2.2, label=MODEL_LABELS.get(m, m), color=col)
        ax.axhline(0.5, color="gray", ls="--", lw=1.0, alpha=0.7)
        ax.set_xscale("log")
        ax.set_xticks(snrs)
        ax.set_xticklabels([str(int(s)) for s in snrs])
        ax.set_ylim(0.35, 1.03)
        ax.set_xlabel("Injected SNR (matched-filter)")
        ax.set_title(cls, fontsize=11, fontweight="bold")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("k-NN Cosine AUROC")
    axes[-1].legend(loc="lower right", fontsize=8.5, frameon=True)
    fig.suptitle(
        "Specialization Ladder: Optical Technosignature Sensitivity Curves (DECaLS, k-NN Cosine)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    auroc_png = args.out_dir / "sensitivity_auroc_knn.png"
    fig.savefig(auroc_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved AUROC sensitivity plot to {auroc_png}")

    # Plot 2: Normalized Paired Embedding Shift (Delta-z / median_ref_dist) vs. SNR
    fig2, axes2 = plt.subplots(1, len(classes), figsize=(17, 4.3), dpi=160, sharey=True)
    for ax, cls in zip(axes2, classes):
        for m, col in zip(available, colors):
            ys = [results[m]["cells"][cls][str(int(s))]["normalized_delta_z"] for s in snrs]
            ax.plot(snrs, ys, marker="s", lw=2.2, label=MODEL_LABELS.get(m, m), color=col)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(snrs)
        ax.set_xticklabels([str(int(s)) for s in snrs])
        ax.set_xlabel("Injected SNR (matched-filter)")
        ax.set_title(cls, fontsize=11, fontweight="bold")
        ax.grid(alpha=0.25)
    axes2[0].set_ylabel("Normalized Embedding Shift (Δz / median ref dist)")
    axes2[-1].legend(loc="upper left", fontsize=8.5, frameon=True)
    fig2.suptitle(
        "Signal Survival: Paired Embedding Shift (Δz) Relative to Normal Dataset Variance",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    dz_png = args.out_dir / "signal_survival_delta_z.png"
    fig2.savefig(dz_png, bbox_inches="tight")
    plt.close(fig2)
    print(f"Saved Delta-z signal survival plot to {dz_png}")


if __name__ == "__main__":
    main()
