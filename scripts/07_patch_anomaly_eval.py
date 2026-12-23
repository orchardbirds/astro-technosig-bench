"""Phase 5A: Online PatchCore-style spatial patch-token anomaly detection & localization.

Tests whether scoring individual spatial tokens (max-patch / top-3-patch k-NN cosine distance
against a 20,000-patch reference memory bank) cracks the SNR <= 40 blindness of global pooling.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from astro_technosig_bench.device import describe_device, get_device
from astro_technosig_bench.eval import compute_retrieval_metrics
from astro_technosig_bench.models import (
    AIONEmbedder,
    AstroDINOEmbedder,
    TimmRGBEmbedder,
    batch_grz_to_astroclip_tensor,
    batch_grz_to_rgb_tensor,
    build_embedder,
)
from astro_technosig_bench.viz import decals_grz_to_rgb


@torch.inference_mode()
def extract_patch_tokens(embedder, batch_grz: np.ndarray) -> tuple[torch.Tensor, tuple[int, int]]:
    """Return L2-normalized spatial patch tokens (B, N_patches, D) on embedder.device and (H_p, W_p)."""
    if isinstance(embedder, TimmRGBEmbedder):
        x = batch_grz_to_rgb_tensor(
            batch_grz,
            crop_size=144,
            out_size=embedder.out_size,
            mean=embedder.mean,
            std=embedder.std,
        ).to(embedder.device)
        feats = embedder.model.forward_features(x)
        if feats.ndim == 4:
            # ConvNeXt / CNN feature map: (B, C, H_p, W_p) -> (B, H_p*W_p, C)
            b, c, hp, wp = feats.shape
            tokens = feats.permute(0, 2, 3, 1).reshape(b, hp * wp, c)
        else:
            # ViT tokens: drop CLS (and any register tokens)
            n_prefix = getattr(embedder.model, "num_prefix_tokens", 1)
            tokens = feats[:, n_prefix:, :]
            side = round(float(np.sqrt(tokens.shape[1])))
            hp, wp = side, side
        return F.normalize(tokens.float(), dim=-1), (hp, wp)

    if isinstance(embedder, AstroDINOEmbedder):
        x = batch_grz_to_astroclip_tensor(batch_grz, crop_size=144).to(embedder.device)
        feats = embedder.model.forward_features(x)
        tokens = feats[:, 1:, :]  # drop CLS -> (B, 144, 1024)
        return F.normalize(tokens.float(), dim=-1), (12, 12)

    if isinstance(embedder, AIONEmbedder):
        flux = (
            torch.from_numpy(np.asarray(batch_grz, dtype=np.float32))
            .permute(0, 3, 1, 2)
            .contiguous()
            .to(embedder.device)
        )
        img_mod = embedder.LegacySurveyImage(flux=flux, bands=["DES-G", "DES-R", "DES-Z"])
        toks = embedder.codec_manager.encode(img_mod)
        enc = embedder.model.encode(toks, num_encoder_tokens=576)  # (B, 576, 768)
        side = round(float(np.sqrt(enc.shape[1])))
        return F.normalize(enc.float(), dim=-1), (side, side)

    raise TypeError(f"Patch extraction not supported for {type(embedder).__name__}")


@torch.inference_mode()
def build_memory_bank(
    embedder,
    ref_images: np.ndarray,
    batch_size: int = 32,
    patches_per_image: int = 16,
    seed: int = 42,
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Subsample L2-normalized reference patch tokens into a compact PatchCore memory bank."""
    rng = np.random.default_rng(seed)
    bank_chunks = []
    grid_hw: tuple[int, int] = (0, 0)

    for start in tqdm(range(0, len(ref_images), batch_size), desc=f"{embedder.name} [ref bank]"):
        batch = ref_images[start : start + batch_size]
        tokens, grid_hw = extract_patch_tokens(embedder, batch)  # (B, P, D)
        b, p, _ = tokens.shape
        k_sub = min(patches_per_image, p)
        idx = torch.from_numpy(
            np.stack([rng.choice(p, size=k_sub, replace=False) for _ in range(b)], axis=0)
        ).to(embedder.device)
        gathered = torch.gather(tokens, 1, idx.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))
        bank_chunks.append(gathered.reshape(-1, tokens.shape[-1]).cpu())

    bank = torch.cat(bank_chunks, dim=0)  # (N_ref * k_sub, D)
    return bank.to(embedder.device), grid_hw


@torch.inference_mode()
def score_images_patchcore(
    embedder,
    images: np.ndarray,
    memory_bank: torch.Tensor,
    k: int = 5,
    batch_size: int = 32,
    desc: str = "",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score images via patch-level k-NN cosine distance to `memory_bank`.

    Returns:
        max_scores: (N,) max patch anomaly score per image
        top3_scores: (N,) mean of top-3 most anomalous patches per image
        anomaly_maps: (N, H_p, W_p) spatial anomaly score grid per image
    """
    bank_t = memory_bank.T.contiguous()  # (D, M)
    max_list = []
    top3_list = []
    map_list = []

    for start in tqdm(range(0, len(images), batch_size), desc=desc):
        batch = images[start : start + batch_size]
        tokens, (hp, wp) = extract_patch_tokens(embedder, batch)  # (B, P, D)
        b, p, d = tokens.shape
        # Exact cosine similarity against memory bank on GPU: (B*P, D) @ (D, M) -> (B*P, M)
        flat = tokens.reshape(b * p, d)
        # Chunk bank matmul if needed to keep peak MPS memory modest
        sims = torch.matmul(flat, bank_t)  # (B*P, M)
        top_sims, _ = torch.topk(sims, k=k, dim=1, largest=True, sorted=False)
        patch_dists = (1.0 - top_sims).mean(dim=1).reshape(b, p)  # (B, P)

        max_s = patch_dists.max(dim=1).values
        top3_s = torch.topk(patch_dists, k=min(3, p), dim=1, largest=True).values.mean(dim=1)
        amap = patch_dists.reshape(b, hp, wp)

        max_list.append(max_s.cpu().numpy())
        top3_list.append(top3_s.cpu().numpy())
        map_list.append(amap.cpu().numpy())

    return (
        np.concatenate(max_list, axis=0),
        np.concatenate(top3_list, axis=0),
        np.concatenate(map_list, axis=0),
    )


def compute_localization_accuracy(
    anomaly_maps: np.ndarray,
    centers_yx: np.ndarray,
    orig_size: int = 152,
    crop_size: int = 144,
    tol_px: float = 16.0,
) -> float:
    """Fraction of cutouts whose peak anomaly patch falls within `tol_px` of the injected center."""
    offset = (orig_size - crop_size) / 2.0
    n, hp, wp = anomaly_maps.shape
    hits = 0
    for i in range(n):
        amap = anomaly_maps[i]
        py, px = np.unravel_index(int(np.argmax(amap)), (hp, wp))
        pred_y = offset + (py + 0.5) * (crop_size / hp)
        pred_x = offset + (px + 0.5) * (crop_size / wp)
        dist = float(np.hypot(pred_y - centers_yx[i, 0], pred_x - centers_yx[i, 1]))
        if dist <= tol_px:
            hits += 1
    return hits / max(n, 1)


def save_qualitative_heatmaps(
    model_name: str,
    real_images: np.ndarray,
    inj_images: np.ndarray,
    inj_maps: np.ndarray,
    records: list[dict],
    out_png: Path,
    crop_size: int = 144,
) -> None:
    """Save a visual grid of real vs. injected cutouts + PatchCore anomaly heatmaps."""
    show_specs = [
        ("monochromatic_r_flash", 40.0),
        ("monochromatic_r_flash", 100.0),
        ("impossible_color_gz", 40.0),
        ("impossible_color_gz", 100.0),
        ("offcenter_geometric_triad", 100.0),
        ("null_star", 100.0),
    ]
    off = (152 - crop_size) // 2
    fig, axes = plt.subplots(len(show_specs), 3, figsize=(9.5, 16.5), dpi=150)
    for row_i, (cls, snr) in enumerate(show_specs):
        rec = next(r for r in records if r["injection_class"] == cls and r["snr"] == snr)
        ir = rec["inj_row"]
        bi = rec["base_index"]
        y0, x0 = rec["center_yx"]

        orig_rgb = decals_grz_to_rgb(real_images[bi])[off : off + crop_size, off : off + crop_size]
        inj_rgb = decals_grz_to_rgb(inj_images[ir])[off : off + crop_size, off : off + crop_size]
        amap = inj_maps[ir]

        axes[row_i, 0].imshow(orig_rgb, origin="lower")
        axes[row_i, 0].set_ylabel(f"{cls}\n(SNR={int(snr)})", fontsize=9, fontweight="bold")

        axes[row_i, 1].imshow(inj_rgb, origin="lower")
        circ = plt.Circle((x0 - off, y0 - off), radius=10, fill=False, edgecolor="yellow", lw=1.0, ls="--")
        axes[row_i, 1].add_patch(circ)

        axes[row_i, 2].imshow(inj_rgb, origin="lower")
        axes[row_i, 2].imshow(
            amap,
            origin="lower",
            extent=[0, crop_size, 0, crop_size],
            cmap="inferno",
            alpha=0.55,
            interpolation="bilinear",
        )
        axes[row_i, 2].plot(x0 - off, y0 - off, marker="+", color="cyan", markersize=10, mew=1.5)

    for c_i, title in enumerate(["Original DECaLS", "Injected Cutout", f"{model_name} Patch Heatmap"]):
        axes[0, c_i].set_title(title, fontsize=10, fontweight="bold")
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(f"Spatial Patch-Token Anomaly Localization ({model_name})", fontsize=12, fontweight="bold", y=0.995)
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PatchCore spatial-token evaluation.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["dinov2_vitb14", "zoobot_convnext_nano", "astrodino"],
        help="Models to evaluate with patch-token PatchCore scoring.",
    )
    parser.add_argument("--pilot-npz", type=Path, default=Path("data/pilot_decals_2000.npz"))
    parser.add_argument("--bench-npz", type=Path, default=Path("data/benchmark_pilot_v1.npz"))
    parser.add_argument("--bench-meta", type=Path, default=Path("data/benchmark_pilot_v1_meta.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/phase5_patch"))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--patches-per-image", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    device = get_device()
    print(f"Device: {describe_device(device)}")

    real_images = np.load(args.pilot_npz)["images"]
    bench = np.load(args.bench_npz)
    ref_idx = bench["ref_indices"]
    bg_idx = bench["bg_test_indices"]
    inj_images = bench["injected_images"]

    meta = json.loads(args.bench_meta.read_text())
    classes: list[str] = meta["classes"]
    snrs: list[float] = meta["snrs"]
    records: list[dict] = meta["records"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.out_dir / "patch_results.json"
    all_results: dict[str, dict] = json.loads(results_path.read_text()) if results_path.exists() else {}

    for model_name in args.models:
        t0 = time.perf_counter()
        bs = min(args.batch_size, 8) if model_name == "aion_base" else args.batch_size
        crop_sz = 96 if model_name == "aion_base" else 144
        embedder = build_embedder(model_name, device=device)

        bank, grid_hw = build_memory_bank(
            embedder,
            real_images[ref_idx],
            batch_size=bs,
            patches_per_image=args.patches_per_image,
        )
        bg_max, bg_top3, _ = score_images_patchcore(
            embedder, real_images[bg_idx], bank, k=args.k, batch_size=bs, desc=f"{model_name} [bg]"
        )
        inj_max, inj_top3, inj_maps = score_images_patchcore(
            embedder, inj_images, bank, k=args.k, batch_size=bs, desc=f"{model_name} [inj]"
        )
        elapsed = time.perf_counter() - t0
        print(f"Finished {model_name} patch scoring (grid={grid_hw}, bank={tuple(bank.shape)}) in {elapsed:.1f}s")

        # Save heatmaps for visual verification
        save_qualitative_heatmaps(
            model_name=model_name,
            real_images=real_images,
            inj_images=inj_images,
            inj_maps=inj_maps,
            records=records,
            out_png=args.out_dir / f"heatmaps_{model_name}.png",
            crop_size=crop_sz,
        )

        # Save raw scores so we can re-analyze without re-running inference
        np.savez(
            args.out_dir / f"patch_scores_{model_name}.npz",
            bg_max=bg_max,
            bg_top3=bg_top3,
            inj_max=inj_max,
            inj_top3=inj_top3,
        )

        m_res: dict[str, object] = {
            "grid_hw": list(grid_hw),
            "memory_bank_size": int(bank.shape[0]),
            "cells": {},
        }
        for cls in classes:
            m_res["cells"][cls] = {}  # type: ignore[index]
            for snr in snrs:
                rows = [r for r in records if r["injection_class"] == cls and r["snr"] == snr]
                inj_rows = np.array([r["inj_row"] for r in rows], dtype=int)
                centers = np.array([r["center_yx"] for r in rows], dtype=np.float32)

                max_m = compute_retrieval_metrics(bg_max, inj_max[inj_rows])
                top3_m = compute_retrieval_metrics(bg_top3, inj_top3[inj_rows])
                loc_acc = compute_localization_accuracy(inj_maps[inj_rows], centers, crop_size=crop_sz)

                m_res["cells"][cls][str(int(snr))] = {  # type: ignore[index]
                    "max_patch": max_m,
                    "top3_patch": top3_m,
                    "localization_acc_16px": float(loc_acc),
                }

        all_results[f"{model_name}_patch"] = m_res
        results_path.write_text(json.dumps(all_results, indent=2))

        # Free GPU memory before next model
        del embedder, bank
        if device.type == "mps":
            torch.mps.empty_cache()

    # Print crisp summary table
    print("\n=== Patch-Token (PatchCore Max-Patch) AUROC ===")
    header = f"{'Model':<28} | " + " | ".join(f"{c[:14]:>14}" for c in classes)
    for snr in snrs:
        skey = str(int(snr))
        print(f"\n--- SNR = {skey} ---")
        print(header)
        print("-" * len(header))
        for mkey, mval in all_results.items():
            vals = [mval["cells"][c][skey]["max_patch"]["auroc"] for c in classes]
            print(f"{mkey:<28} | " + " | ".join(f"{v:14.3f}" for v in vals))

    print("\n=== Spatial Localization Accuracy (within 16 px of true injection, SNR = 100) ===")
    print(header)
    print("-" * len(header))
    for mkey, mval in all_results.items():
        vals = [mval["cells"][c]["100"]["localization_acc_16px"] for c in classes]
        print(f"{mkey:<28} | " + " | ".join(f"{v:13.1%} " for v in vals))


if __name__ == "__main__":
    main()
