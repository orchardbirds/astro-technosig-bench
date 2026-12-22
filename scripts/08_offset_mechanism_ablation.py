"""Phase 5B: On-Galaxy (offset = 0 px) vs. Off-Center (offset = 34 px) Mechanism Ablation.

Reuses the cached real embeddings (N=2,000) for all 5 models and embeds only the 1,200
new paired ablation cutouts (tightened point-source PSF, 3 classes x 2 offsets x 2 SNRs),
directly testing Central-Object Attention Tunnel Vision vs. Manifold Suppression.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from astro_technosig_bench.device import describe_device, get_device
from astro_technosig_bench.eval import (
    compute_retrieval_metrics,
    paired_cosine_shift,
    score_knn_cosine,
)
from astro_technosig_bench.injector import InjectionClass, inject_anomaly
from astro_technosig_bench.models import build_embedder

# Tightened DECaLS unresolved point-source star PSF (~1.1" seeing at 0.262"/px)
POINT_SOURCE_FWHM_PX = (4.4, 4.1, 3.9)

MODEL_ORDER = [
    "dinov2_vitb14",
    "astrodino",
    "astroclip",
    "aion_base",
    "zoobot_convnext_nano",
]


def build_ablation_cutouts(
    real_images: np.ndarray,
    sky_sigmas: np.ndarray,
    stellar_locus: np.ndarray,
    base_indices: np.ndarray,
    seed: int = 101,
) -> tuple[np.ndarray, list[dict]]:
    classes: list[InjectionClass] = ["null_star", "monochromatic_r_flash", "impossible_color_gz"]
    offsets = [0.0, 34.0]
    snrs = [40.0, 250.0]

    rng = np.random.default_rng(seed)
    imgs = []
    records = []
    for cls in classes:
        for offset in offsets:
            for snr in snrs:
                for idx in base_indices:
                    inj, meta = inject_anomaly(
                        real_images[idx],
                        injection_class=cls,
                        target_snr=snr,
                        radial_offset_px=offset,
                        psf_fwhm_px=POINT_SOURCE_FWHM_PX,
                        sky_sigmas=sky_sigmas[idx],
                        stellar_locus=stellar_locus,
                        rng=rng,
                    )
                    imgs.append(inj)
                    records.append(
                        {
                            "row": len(records),
                            "base_index": int(idx),
                            "injection_class": cls,
                            "offset_px": float(offset),
                            "snr": float(snr),
                            "center_yx": [round(meta.center_yx[0], 2), round(meta.center_yx[1], 2)],
                        }
                    )
    return np.stack(imgs, axis=0).astype(np.float32), records


def main() -> None:
    parser = argparse.ArgumentParser(description="Run on-galaxy vs off-center ablation across all 5 models.")
    parser.add_argument("--pilot-npz", type=Path, default=Path("data/pilot_decals_2000.npz"))
    parser.add_argument("--stats-json", type=Path, default=Path("data/pilot_stats_2000.json"))
    parser.add_argument("--bench-npz", type=Path, default=Path("data/benchmark_pilot_v1.npz"))
    parser.add_argument("--emb-dir", type=Path, default=Path("embeddings"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/phase5_offset_ablation"))
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    device = get_device()
    print(f"Device: {describe_device(device)}")

    d = np.load(args.pilot_npz)
    real_images = d["images"]
    sky_sigmas = d["sky_sigmas"]
    stats = json.loads(args.stats_json.read_text())
    locus = np.asarray(stats["compact_source_flux_ratios_grz"], dtype=np.float32)

    bench = np.load(args.bench_npz)
    ref_idx = bench["ref_indices"]
    bg_idx = bench["bg_test_indices"]
    base_idx = bench["base_indices"]

    print("Generating 1,200 paired on-galaxy (0 px) vs off-center (34 px) cutouts (tightened point-source PSF)...")
    ablation_imgs, records = build_ablation_cutouts(real_images, sky_sigmas, locus, base_idx)
    print(f"Built ablation tensor: {ablation_imgs.shape}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.out_dir / "offset_ablation_results.json"
    results: dict[str, dict] = {}

    classes = ["null_star", "monochromatic_r_flash", "impossible_color_gz"]
    offsets = [0.0, 34.0]
    snrs = [40.0, 250.0]

    for model_name in MODEL_ORDER:
        real_emb = np.load(args.emb_dir / f"{model_name}.npz")["real_embeddings"].astype(np.float32)
        ref_emb = real_emb[ref_idx]
        bg_emb = real_emb[bg_idx]

        t0 = time.perf_counter()
        bs = 16 if model_name == "aion_base" else 32
        embedder = build_embedder(model_name, device=device)
        ab_emb = embedder.embed_all(ablation_imgs, batch_size=bs, desc=f"{model_name} [offset ablation]")
        elapsed = time.perf_counter() - t0
        print(f"Embedded {model_name} ablation ({ab_emb.shape}) in {elapsed:.1f}s")

        bg_knn = score_knn_cosine(ref_emb, bg_emb, k=args.k)
        ab_knn = score_knn_cosine(ref_emb, ab_emb, k=args.k)

        m_res: dict[str, dict] = {}
        for cls in classes:
            m_res[cls] = {}
            for off in offsets:
                okey = f"offset_{int(off)}px"
                m_res[cls][okey] = {}
                for snr in snrs:
                    skey = str(int(snr))
                    rows = [
                        r
                        for r in records
                        if r["injection_class"] == cls and r["offset_px"] == off and r["snr"] == snr
                    ]
                    r_idx = np.array([r["row"] for r in rows], dtype=int)
                    b_idx = np.array([r["base_index"] for r in rows], dtype=int)

                    dz = paired_cosine_shift(real_emb[b_idx], ab_emb[r_idx])
                    knn_m = compute_retrieval_metrics(bg_knn, ab_knn[r_idx])
                    m_res[cls][okey][skey] = {
                        "median_delta_z": float(np.median(dz)),
                        "knn": knn_m,
                    }

        results[model_name] = m_res
        results_path.write_text(json.dumps(results, indent=2))

        del embedder
        if device.type == "mps":
            torch.mps.empty_cache()

    # Print crisp comparison table at SNR = 250
    print("\n=== On-Galaxy (0 px) vs. Off-Center (34 px) k-NN AUROC (SNR = 250, Tightened Point-Source PSF) ===")
    print(
        f"{'Model':<24} | {'null 0px':>8} {'null 34px':>9} | "
        f"{'r_fl 0px':>8} {'r_fl 34px':>9} | {'gz 0px':>8} {'gz 34px':>9}"
    )
    print("-" * 92)
    for m in MODEL_ORDER:
        n0 = results[m]["null_star"]["offset_0px"]["250"]["knn"]["auroc"]
        n34 = results[m]["null_star"]["offset_34px"]["250"]["knn"]["auroc"]
        r0 = results[m]["monochromatic_r_flash"]["offset_0px"]["250"]["knn"]["auroc"]
        r34 = results[m]["monochromatic_r_flash"]["offset_34px"]["250"]["knn"]["auroc"]
        g0 = results[m]["impossible_color_gz"]["offset_0px"]["250"]["knn"]["auroc"]
        g34 = results[m]["impossible_color_gz"]["offset_34px"]["250"]["knn"]["auroc"]
        print(f"{m:<24} | {n0:8.3f} {n34:9.3f} | {r0:8.3f} {r34:9.3f} | {g0:8.3f} {g34:9.3f}")

    # Plot grouped bar comparison (0 px vs 34 px at SNR=250)
    short_names = ["DINOv2", "AstroDINO", "AstroCLIP", "AION-1", "Zoobot"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=160, sharey=True)
    x = np.arange(len(MODEL_ORDER))
    width = 0.36
    for ax, cls in zip(axes, classes):
        y0 = [results[m][cls]["offset_0px"]["250"]["knn"]["auroc"] for m in MODEL_ORDER]
        y34 = [results[m][cls]["offset_34px"]["250"]["knn"]["auroc"] for m in MODEL_ORDER]
        b1 = ax.bar(x - width / 2, y0, width, label="On-Galaxy (0 px)", color="#1f77b4")
        b2 = ax.bar(x + width / 2, y34, width, label="Off-Center (34 px)", color="#ff7f0e")
        ax.axhline(0.5, color="gray", ls="--", lw=1.0, alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(short_names, rotation=20, ha="right")
        ax.set_ylim(0.35, 1.05)
        ax.set_title(cls, fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    axes[0].set_ylabel("k-NN Cosine AUROC (SNR = 250)")
    axes[-1].legend(loc="upper right", fontsize=9)
    fig.suptitle(
        "Mechanism Test: On-Galaxy (0 px) vs. Off-Center (34 px) Sensitivity (Tightened Point-Source PSF)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_png = args.out_dir / "offset_mechanism_snr250.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved offset mechanism plot to {out_png}")


if __name__ == "__main__":
    main()
