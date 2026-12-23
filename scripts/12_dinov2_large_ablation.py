"""Reviewer #2 Hardening #2: Confound-free DINOv2-Large (ViT-L/14, 304M) on exact AstroCLIP ToRGB.

Eliminates both parameter-scale (ViT-B vs ViT-L) and preprocessing (Lupton vs ToRGB) confounds
between Rung 1 (Vanilla DINOv2) and Rung 2 (AstroDINO), evaluating both Global CLS and Spatial PatchCore.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from astro_technosig_bench.device import describe_device, get_device
from astro_technosig_bench.eval import (
    compute_retrieval_metrics,
    paired_cosine_shift,
    score_knn_cosine,
)
from astro_technosig_bench.models import batch_grz_to_astroclip_tensor

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)


@torch.inference_mode()
def extract_cls_and_patches(
    model: torch.nn.Module,
    batch_grz: np.ndarray,
    device: torch.device,
    img_size: int = 154,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply exact AstroCLIP ToRGB (144x144) -> resize 154x154 (11x11 patches) -> ImageNet norm."""
    x = batch_grz_to_astroclip_tensor(batch_grz, crop_size=144)  # (B, 3, 144, 144) in [0, 1]
    x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", align_corners=False)
    x = ((x - IMAGENET_MEAN) / IMAGENET_STD).to(device)
    feats = model.forward_features(x)  # (B, 1 + 121, 1024)
    cls_tok = feats[:, 0, :].float()
    n_prefix = getattr(model, "num_prefix_tokens", 1)
    patch_toks = F.normalize(feats[:, n_prefix:, :].float(), dim=-1)  # (B, 121, 1024)
    return cls_tok, patch_toks


@torch.inference_mode()
def main() -> None:
    root = Path("/Users/dan/Documents/danfun/astro-technosig-bench")
    device = get_device()
    print(f"Device: {describe_device(device)}")

    t0 = time.perf_counter()
    model = timm.create_model(
        "vit_large_patch14_dinov2.lvd142m",
        pretrained=True,
        num_classes=0,
        dynamic_img_size=True,
    )
    model.eval().to(device)
    print(f"Loaded vit_large_patch14_dinov2 (304M) in {time.perf_counter() - t0:.1f}s")

    real_imgs = np.load(root / "data/pilot_decals_2000.npz")["images"]
    bench = np.load(root / "data/benchmark_pilot_v1.npz")
    ref_idx = bench["ref_indices"]
    bg_idx = bench["bg_test_indices"]
    inj_imgs = bench["injected_images"]
    meta = json.loads((root / "data/benchmark_pilot_v1_meta.json").read_text())
    records = meta["records"]
    classes = meta["classes"]
    snrs = [15.0, 40.0, 100.0, 250.0]

    batch_size = 32
    rng = np.random.default_rng(42)

    # Pass 1: Extract global CLS for all 2,000 real cutouts + build 24,000-patch bank from ref_idx
    real_cls_chunks = []
    bank_chunks = []
    bg_patch_bank_list = []

    ref_set = {int(i) for i in ref_idx}
    t1 = time.perf_counter()
    for start in tqdm(range(0, len(real_imgs), batch_size), desc="dinov2_vitl14_torgb [real]"):
        end = min(start + batch_size, len(real_imgs))
        cls_t, patch_t = extract_cls_and_patches(model, real_imgs[start:end], device=device)
        real_cls_chunks.append(cls_t.cpu().numpy())

        for local_i, global_i in enumerate(range(start, end)):
            if global_i in ref_set:
                p_idx = torch.from_numpy(rng.choice(patch_t.shape[1], size=16, replace=False)).to(device)
                bank_chunks.append(patch_t[local_i, p_idx].cpu())
            else:
                bg_patch_bank_list.append(patch_t[local_i].cpu())

    real_cls = np.concatenate(real_cls_chunks, axis=0)
    memory_bank = torch.cat(bank_chunks, dim=0).to(device)  # (24000, 1024)
    bank_t = memory_bank.T.contiguous()

    # Score held-out bg patches
    bg_max_list = []
    for start in range(0, len(bg_patch_bank_list), 32):
        pt = torch.stack(bg_patch_bank_list[start : start + 32], dim=0).to(device)  # (B, 121, 1024)
        b, p, d = pt.shape
        sims = torch.matmul(pt.reshape(b * p, d), bank_t)
        top_s, _ = torch.topk(sims, k=5, dim=1, largest=True, sorted=False)
        dists = (1.0 - top_s).mean(dim=1).reshape(b, p)
        bg_max_list.append(dists.max(dim=1).values.cpu().numpy())
    bg_max = np.concatenate(bg_max_list, axis=0)

    # Pass 2: Extract global CLS + PatchCore max-patch scores for all 1,600 injected cutouts
    inj_cls_chunks = []
    inj_max_list = []
    for start in tqdm(range(0, len(inj_imgs), batch_size), desc="dinov2_vitl14_torgb [inj]"):
        cls_t, patch_t = extract_cls_and_patches(model, inj_imgs[start : start + batch_size], device=device)
        inj_cls_chunks.append(cls_t.cpu().numpy())
        b, p, d = patch_t.shape
        sims = torch.matmul(patch_t.reshape(b * p, d), bank_t)
        top_s, _ = torch.topk(sims, k=5, dim=1, largest=True, sorted=False)
        dists = (1.0 - top_s).mean(dim=1).reshape(b, p)
        inj_max_list.append(dists.max(dim=1).values.cpu().numpy())

    inj_cls = np.concatenate(inj_cls_chunks, axis=0)
    inj_max = np.concatenate(inj_max_list, axis=0)
    elapsed = time.perf_counter() - t1
    print(f"Finished DINOv2-Large (ToRGB) global + patch in {elapsed:.1f}s")

    # Cache embeddings
    np.savez(
        root / "embeddings/dinov2_vitl14_torgb.npz",
        real_embeddings=real_cls,
        injected_embeddings=inj_cls,
        model_name="dinov2_vitl14_torgb",
        model_family="generalist_ssl_large_torgb",
    )

    # Compute global k-NN & PatchCore metrics
    bg_knn = score_knn_cosine(real_cls[ref_idx], real_cls[bg_idx], k=10)
    inj_knn = score_knn_cosine(real_cls[ref_idx], inj_cls, k=10)

    res: dict[str, dict] = {"global": {}, "patch": {}, "matched_tech_vs_null": {"global": {}, "patch": {}}}
    for cls in classes:
        res["global"][cls] = {}
        res["patch"][cls] = {}
        for snr in snrs:
            skey = str(int(snr))
            rows = np.array([r["inj_row"] for r in records if r["injection_class"] == cls and r["snr"] == snr])
            base_rows = np.array([r["base_index"] for r in records if r["injection_class"] == cls and r["snr"] == snr])
            dz = paired_cosine_shift(real_cls[base_rows], inj_cls[rows])
            res["global"][cls][skey] = {
                "median_delta_z": float(np.median(dz)),
                "knn": compute_retrieval_metrics(bg_knn, inj_knn[rows]),
            }
            res["patch"][cls][skey] = {
                "max_patch": compute_retrieval_metrics(bg_max, inj_max[rows]),
            }

    for snr in [40.0, 100.0, 250.0]:
        skey = str(int(snr))
        null_rows = np.array([r["inj_row"] for r in records if r["injection_class"] == "null_star" and r["snr"] == snr])
        res["matched_tech_vs_null"]["global"][skey] = {}
        res["matched_tech_vs_null"]["patch"][skey] = {}
        for cls in ["monochromatic_r_flash", "impossible_color_gz", "offcenter_geometric_triad"]:
            c_rows = np.array([r["inj_row"] for r in records if r["injection_class"] == cls and r["snr"] == snr])
            y = np.concatenate([np.zeros(len(null_rows)), np.ones(len(c_rows))])
            res["matched_tech_vs_null"]["global"][skey][cls] = float(
                roc_auc_score(y, np.concatenate([inj_knn[null_rows], inj_knn[c_rows]]))
            )
            res["matched_tech_vs_null"]["patch"][skey][cls] = float(
                roc_auc_score(y, np.concatenate([inj_max[null_rows], inj_max[c_rows]]))
            )

    out_dir = root / "outputs/phase6_hardening"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dinov2_vitl14_torgb_results.json").write_text(json.dumps(res, indent=2))

    print("\n=== Confound-Free DINOv2-Large (ViT-L/14, exact AstroCLIP ToRGB) ===")
    for mode in ["global", "patch"]:
        print(f"\n--- {mode.upper()} AUROC ---")
        for snr in ["40", "100", "250"]:
            key = "knn" if mode == "global" else "max_patch"
            vals = [res[mode][c][snr][key]["auroc"] for c in classes]
            print(f"SNR={snr:>3} | null={vals[0]:.3f} | r_flash={vals[1]:.3f} | gz={vals[2]:.3f} | triad={vals[3]:.3f}")


if __name__ == "__main__":
    main()
