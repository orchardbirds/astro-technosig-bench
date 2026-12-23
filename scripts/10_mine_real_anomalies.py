"""Mine and visualize top-N REAL (un-injected) DECaLS cutouts ranked by AstroDINO-Patch or AstroCLIP."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from astro_technosig_bench.eval import score_knn_cosine
from astro_technosig_bench.viz import decals_grz_to_rgb


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect top real un-injected DECaLS anomalies.")
    parser.add_argument(
        "--rank-by",
        choices=["astrodino_patch", "astroclip", "astrodino_global"],
        default="astrodino_patch",
    )
    parser.add_argument("--pilot-npz", type=Path, default=Path("data/pilot_decals_2000.npz"))
    parser.add_argument("--bench-npz", type=Path, default=Path("data/benchmark_pilot_v1.npz"))
    parser.add_argument(
        "--patch-npz",
        type=Path,
        default=Path("outputs/phase5_patch/patch_scores_astrodino.npz"),
    )
    parser.add_argument("--emb-dir", type=Path, default=Path("embeddings"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/real_anomalies"))
    parser.add_argument("--top-n", type=int, default=20)
    args = parser.parse_args()

    pilot = np.load(args.pilot_npz)
    real_images = pilot["images"]
    redshifts = pilot["redshifts"]
    targetids = pilot["targetids"]
    sky_sigmas = pilot["sky_sigmas"]

    bench = np.load(args.bench_npz)
    ref_idx = bench["ref_indices"]
    bg_idx = bench["bg_test_indices"]

    scores_map: dict[str, np.ndarray] = {
        "astrodino_patch": np.load(args.patch_npz)["bg_max"],
    }
    ac = np.load(args.emb_dir / "astroclip.npz")["real_embeddings"].astype(np.float32)
    ad = np.load(args.emb_dir / "astrodino.npz")["real_embeddings"].astype(np.float32)
    scores_map["astroclip"] = score_knn_cosine(ac[ref_idx], ac[bg_idx], k=10)
    scores_map["astrodino_global"] = score_knn_cosine(ad[ref_idx], ad[bg_idx], k=10)

    ranks_map: dict[str, np.ndarray] = {}
    for k_name, sc in scores_map.items():
        r = np.empty(len(sc), dtype=int)
        r[np.argsort(-sc)] = np.arange(1, len(sc) + 1)
        ranks_map[k_name] = r

    primary_scores = scores_map[args.rank_by]
    top_local = np.argsort(-primary_scores)[: args.top_n]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    print(
        f"Ranking by: {args.rank_by}\n"
        f"{'Rank':>4} | {'Cutout':>6} | {'DESI TARGETID':>18} | {'z':>6} | "
        f"{'Score':>8} | {'Patch#':>8} | {'ADINO#':>8} | {'ACLIP#':>8} | {'Peak SNR (g/r/z)':>24}"
    )
    print("-" * 116)

    cols = 5
    rows = int(np.ceil(args.top_n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(16, 3.4 * rows), dpi=160)

    other_label = "Patch" if args.rank_by == "astroclip" else "ACLIP"
    other_key = "astrodino_patch" if args.rank_by == "astroclip" else "astroclip"

    for rank_i, loc_idx in enumerate(top_local, start=1):
        g_idx = int(bg_idx[loc_idx])
        img = real_images[g_idx]
        sig = sky_sigmas[g_idx]
        crop = img[4:148, 4:148, :]

        peak_snrs = [float(crop[:, :, b].max() / sig[b]) for b in range(3)]
        tid = int(targetids[g_idx])
        zval = float(redshifts[g_idx])
        sc_val = float(primary_scores[loc_idx])
        r_p = int(ranks_map["astrodino_patch"][loc_idx])
        r_ad = int(ranks_map["astrodino_global"][loc_idx])
        r_ac = int(ranks_map["astroclip"][loc_idx])
        r_other = int(ranks_map[other_key][loc_idx])

        print(
            f"{rank_i:4d} | {g_idx:6d} | {tid:18d} | {zval:6.3f} | "
            f"{sc_val:8.4f} | {r_p:4d}/500 | {r_ad:4d}/500 | {r_ac:4d}/500 | "
            f"{peak_snrs[0]:7.1f} / {peak_snrs[1]:6.1f} / {peak_snrs[2]:6.1f}"
        )

        summary.append(
            {
                "rank": rank_i,
                "cutout_index": g_idx,
                "targetid": tid,
                "redshift": round(zval, 4),
                "score": round(sc_val, 5),
                "astrodino_patch_rank": r_p,
                "astrodino_global_rank": r_ad,
                "astroclip_global_rank": r_ac,
                "peak_pixel_snr_grz": [round(x, 1) for x in peak_snrs],
            }
        )

        ax = axes.ravel()[rank_i - 1]
        ax.imshow(decals_grz_to_rgb(crop), origin="lower")
        ax.set_title(
            f"#{rank_i} (idx {g_idx}, z={zval:.2f})\n"
            f"score={sc_val:.3f} | {other_label} #{r_other}/500",
            fontsize=8.5,
            fontweight="bold",
        )
        ax.set_xticks([])
        ax.set_yticks([])

    for ax in axes.ravel()[args.top_n :]:
        ax.axis("off")

    pretty = {
        "astrodino_patch": "AstroDINO-Patch",
        "astroclip": "AstroCLIP",
        "astrodino_global": "AstroDINO (Global)",
    }[args.rank_by]
    fig.suptitle(
        f"Top {args.top_n} Real (Un-Injected) DECaLS Anomalies Flagged by {pretty} (out of 500 Held-Out Cutouts)",
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    out_png = args.out_dir / f"top{args.top_n}_real_decals_{args.rank_by}.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)

    (args.out_dir / f"top{args.top_n}_real_decals_{args.rank_by}.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(f"\nSaved visual gallery to {out_png}")


if __name__ == "__main__":
    main()
