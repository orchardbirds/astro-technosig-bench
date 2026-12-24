"""Full N=10,000 OJA Journal Benchmark: Single-pass Global + PatchCore + Classical Color-Simplex.

Strictly disjoint splits (zero host-galaxy overlap between ref, bg, and injected sets):
  - N_ref = 7,000 (indices 0..6999): reference pool for k-NN, IsoForest, PatchCore, Color Simplex
  - N_bg  = 2,500 (indices 7000..9499): clean held-out background (enables TPR@5%, 1%, 0.2% FPR)
  - N_inj = 500   (indices 9500..9999): held-out paired injection base cutouts

All 8,000 injected cutouts (4 classes x 4 SNRs x 500) are generated deterministically on-the-fly
in RAM with zero extra disk footprint, using the exact same per-cell seeds across every model.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from scipy import ndimage
from scipy.signal import fftconvolve
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm

from astro_technosig_bench.device import describe_device, get_device
from astro_technosig_bench.eval import (
    l2_normalize,
    paired_cosine_shift,
    score_isolation_forest,
    score_knn_cosine,
)
from astro_technosig_bench.injector import inject_anomaly, render_moffat_psf
from astro_technosig_bench.models import (
    AIONEmbedder,
    AstroCLIPEmbedder,
    AstroDINOEmbedder,
    TimmRGBEmbedder,
    batch_grz_to_astroclip_tensor,
    batch_grz_to_rgb_tensor,
    build_embedder,
)

CORE_CLASSES = [
    "null_star",
    "monochromatic_r_flash",
    "impossible_color_gz",
    "offcenter_geometric_triad",
]
CORE_SNRS = [15.0, 40.0, 100.0, 250.0]
K_VALUES = (1, 5, 10, 20)
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)


def compute_metrics_10k(
    bg_scores: np.ndarray,
    inj_scores: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, object]:
    """Compute AUROC, 95% bootstrap CI, TPR@5%/1%/0.2%FPR, and Recall@Top-K."""
    y_true = np.concatenate([np.zeros(len(bg_scores), dtype=int), np.ones(len(inj_scores), dtype=int)])
    y_score = np.concatenate([bg_scores, inj_scores])
    auroc = float(roc_auc_score(y_true, y_score))

    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_boot, dtype=np.float64)
    n_bg, n_inj = len(bg_scores), len(inj_scores)
    for b in range(n_boot):
        bs = bg_scores[rng.integers(0, n_bg, size=n_bg)]
        js = inj_scores[rng.integers(0, n_inj, size=n_inj)]
        boot_vals[b] = roc_auc_score(y_true, np.concatenate([bs, js]))
    lo, hi = np.percentile(boot_vals, [2.5, 97.5])

    out: dict[str, object] = {
        "auroc": auroc,
        "ci95": [float(lo), float(hi)],
    }
    for fpr, tag in ((0.05, "5pct"), (0.01, "1pct"), (0.002, "0p2pct")):
        thresh = float(np.quantile(bg_scores, 1.0 - fpr))
        out[f"tpr_at_{tag}_fpr"] = float(np.mean(inj_scores > thresh))

    order = np.argsort(-y_score)
    y_sorted = y_true[order]
    for k in (50, 100, 250, 500):
        out[f"recall_at_{k}"] = float(y_sorted[:k].sum() / len(inj_scores))
    return out


def compute_saturation_mask(images: np.ndarray, sky_sigmas: np.ndarray, snr_thresh: float = 1500.0) -> np.ndarray:
    """Boolean mask True for cutouts with peak single-pixel SNR >= snr_thresh (saturated stars/bleeds)."""
    mask = np.zeros(len(images), dtype=bool)
    for i in range(len(images)):
        crop = images[i, 4:148, 4:148, :]
        peak_snr = float(np.max(crop / sky_sigmas[i][None, None, :]))
        mask[i] = peak_snr >= snr_thresh
    return mask


def generate_injected_cell(
    base_images: np.ndarray,
    base_sigmas: np.ndarray,
    cls: str,
    snr: float,
    psf_fwhm_px: tuple[float, float, float],
    stellar_locus: np.ndarray,
    radial_offset_px: float = 34.0,
    base_seed: int = 20260000,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically generate one (class, snr) cell of injected cutouts in RAM."""
    cls_id = CORE_CLASSES.index(cls) if cls in CORE_CLASSES else abs(hash(cls)) % 97
    n = len(base_images)
    out = np.empty_like(base_images)
    centers = np.empty((n, 2), dtype=np.float32)
    for i in range(n):
        rng = np.random.default_rng(base_seed + cls_id * 100000 + round(snr) * 1000 + i)
        inj_img, meta = inject_anomaly(
            base_images[i],
            injection_class=cls,  # type: ignore[arg-type]
            target_snr=snr,
            radial_offset_px=radial_offset_px,
            psf_fwhm_px=psf_fwhm_px,
            sky_sigmas=base_sigmas[i],
            stellar_locus=stellar_locus,
            rng=rng,
        )
        out[i] = inj_img
        centers[i] = meta.center_yx
    return out, centers


def build_unified_model(model_name: str, device: torch.device):
    """Load any of the 6 benchmark models (5 rungs + DINOv2-Large ToRGB confound control)."""
    if model_name == "dinov2_vitl14_torgb":
        model = timm.create_model(
            "vit_large_patch14_dinov2.lvd142m",
            pretrained=True,
            num_classes=0,
            dynamic_img_size=True,
        )
        model.eval().to(device)
        return ("dinov2_vitl14_torgb", model, device)
    return (model_name, build_embedder(model_name, device=device), device)


@torch.inference_mode()
def forward_global_and_patches(
    model_bundle,
    batch_grz: np.ndarray,
) -> tuple[np.ndarray, torch.Tensor | None, tuple[int, int] | None]:
    """Single forward pass returning (global_emb [B,D] numpy, patch_toks [B,P,D] L2-norm tensor, (Hp,Wp))."""
    name, obj, device = model_bundle

    if name == "dinov2_vitl14_torgb":
        x = batch_grz_to_astroclip_tensor(batch_grz, crop_size=144)
        x = F.interpolate(x, size=(154, 154), mode="bilinear", align_corners=False)
        x = ((x - IMAGENET_MEAN) / IMAGENET_STD).to(device)
        feats = obj.forward_features(x)
        cls_tok = feats[:, 0, :].float()
        n_prefix = getattr(obj, "num_prefix_tokens", 1)
        patch_toks = F.normalize(feats[:, n_prefix:, :].float(), dim=-1)
        return cls_tok.cpu().numpy(), patch_toks, (11, 11)

    if isinstance(obj, AstroCLIPEmbedder):
        emb = obj.embed_batch(batch_grz)
        return emb, None, None

    if isinstance(obj, AstroDINOEmbedder):
        x = batch_grz_to_astroclip_tensor(batch_grz, crop_size=144).to(device)
        feats = obj.model.forward_features(x)
        cls_tok = feats[:, 0, :].float()
        patch_toks = F.normalize(feats[:, 1:, :].float(), dim=-1)
        return cls_tok.cpu().numpy(), patch_toks, (12, 12)

    if isinstance(obj, TimmRGBEmbedder):
        x = batch_grz_to_rgb_tensor(
            batch_grz,
            crop_size=144,
            out_size=obj.out_size,
            mean=obj.mean,
            std=obj.std,
        ).to(device)
        feats = obj.model.forward_features(x)
        glob = obj.model.forward_head(feats, pre_logits=True)
        if glob.ndim > 2:
            glob = glob.mean(dim=tuple(range(2, glob.ndim)))
        if feats.ndim == 4:
            b, c, hp, wp = feats.shape
            tokens = feats.permute(0, 2, 3, 1).reshape(b, hp * wp, c)
        else:
            n_prefix = getattr(obj.model, "num_prefix_tokens", 1)
            tokens = feats[:, n_prefix:, :]
            side = round(float(np.sqrt(tokens.shape[1])))
            hp, wp = side, side
        return glob.detach().cpu().float().numpy(), F.normalize(tokens.float(), dim=-1), (hp, wp)

    if isinstance(obj, AIONEmbedder):
        flux = (
            torch.from_numpy(np.asarray(batch_grz, dtype=np.float32))
            .permute(0, 3, 1, 2)
            .contiguous()
            .to(device)
        )
        img_mod = obj.LegacySurveyImage(flux=flux, bands=["DES-G", "DES-R", "DES-Z"])
        toks = obj.codec_manager.encode(img_mod)
        enc = obj.model.encode(toks, num_encoder_tokens=576).float()  # (B, 576, 768)
        glob = enc.mean(dim=1)
        side = round(float(np.sqrt(enc.shape[1])))
        return glob.detach().cpu().numpy(), F.normalize(enc, dim=-1), (side, side)

    raise TypeError(f"Unsupported model bundle: {name}")


@torch.inference_mode()
def score_patch_batch_multi_k(
    patch_toks: torch.Tensor,
    bank_t: torch.Tensor,
    k_values: tuple[int, ...] = K_VALUES,
    bank_chunk: int = 14000,
) -> tuple[dict[int, np.ndarray], np.ndarray, np.ndarray]:
    """Chunked GPU cosine top-k against memory bank returning max_scores[k], top3 (k=5), argmax_patch (k=5)."""
    b, p, d = patch_toks.shape
    flat = patch_toks.reshape(b * p, d)
    k_max = max(k_values)
    m = bank_t.shape[1]

    if m <= bank_chunk:
        sims = torch.matmul(flat, bank_t)
        top_sims, _ = torch.topk(sims, k=k_max, dim=1, largest=True, sorted=True)
    else:
        running_top = None
        for s in range(0, m, bank_chunk):
            sims_chunk = torch.matmul(flat, bank_t[:, s : s + bank_chunk])
            cand, _ = torch.topk(sims_chunk, k=min(k_max, sims_chunk.shape[1]), dim=1, largest=True, sorted=False)
            if running_top is None:
                running_top = cand
            else:
                merged = torch.cat([running_top, cand], dim=1)
                running_top, _ = torch.topk(merged, k=k_max, dim=1, largest=True, sorted=False)
        top_sims, _ = torch.sort(running_top, dim=1, descending=True)  # type: ignore[arg-type]

    dists_sorted = 1.0 - top_sims  # (B*P, k_max) ascending distance
    max_by_k: dict[int, np.ndarray] = {}
    top3_k5 = np.empty(b, dtype=np.float32)
    argmax_k5 = np.empty(b, dtype=np.int32)

    for k in k_values:
        pd = dists_sorted[:, :k].mean(dim=1).reshape(b, p)
        mx_vals, mx_idx = pd.max(dim=1)
        max_by_k[k] = mx_vals.cpu().numpy().astype(np.float32)
        if k == 5:
            top3_k5 = torch.topk(pd, k=min(3, p), dim=1, largest=True).values.mean(dim=1).cpu().numpy().astype(np.float32)
            argmax_k5 = mx_idx.cpu().numpy().astype(np.int32)

    return max_by_k, top3_k5, argmax_k5


def localization_from_argmax(
    argmax_idx: np.ndarray,
    grid_hw: tuple[int, int],
    centers_yx: np.ndarray,
    orig_size: int = 152,
    crop_size: int = 144,
    tol_px: float = 16.0,
) -> float:
    hp, wp = grid_hw
    offset = (orig_size - crop_size) / 2.0
    py = argmax_idx // wp
    px = argmax_idx % wp
    pred_y = offset + (py + 0.5) * (crop_size / hp)
    pred_x = offset + (px + 0.5) * (crop_size / wp)
    dists = np.hypot(pred_y - centers_yx[:, 0], pred_x - centers_yx[:, 1])
    return float(np.mean(dists <= tol_px))


def run_classical_color_simplex(
    images: np.ndarray,
    sky_sigmas: np.ndarray,
    psf_fwhm: tuple[float, float, float],
    stellar_locus: np.ndarray,
    bg_sat_mask: np.ndarray,
    out_dir: Path,
) -> None:
    """Run Unsupervised Classical Photometric Color-Simplex Baseline on the N=10,000 split."""
    t0 = time.perf_counter()
    psfs_norm = []
    for b in range(3):
        p = render_moffat_psf((21, 21), 10.0, 10.0, psf_fwhm[b])
        psfs_norm.append(p / np.sqrt(np.sum(p**2)))

    def extract_peaks(imgs: np.ndarray, sigs: np.ndarray, desc: str) -> list[np.ndarray]:
        peaks_list: list[np.ndarray] = []
        for i in tqdm(range(len(imgs)), desc=desc, leave=False):
            crop = imgs[i, 4:148, 4:148, :]
            sig = sigs[i]
            f_maps = []
            s_maps = []
            for b in range(3):
                conv = fftconvolve(crop[:, :, b], psfs_norm[b], mode="same")
                f_maps.append(conv)
                s_maps.append(conv / sig[b])
            f_stack = np.stack(f_maps, axis=-1)
            s_max = np.max(np.stack(s_maps, axis=-1), axis=-1)
            inner = np.zeros_like(s_max, dtype=bool)
            inner[5:-5, 5:-5] = True
            lmax = (ndimage.maximum_filter(s_max, size=7) == s_max) & inner & (s_max >= 5.0)
            ys, xs = np.where(lmax)
            if len(ys) == 0:
                peaks_list.append(np.empty((0, 3), dtype=np.float32))
                continue
            if len(ys) > 20:
                top = np.argsort(-s_max[ys, xs])[:20]
                ys, xs = ys[top], xs[top]
            vals = f_stack[ys, xs, :]
            denom = np.sum(np.abs(vals), axis=1, keepdims=True)
            peaks_list.append((vals / np.maximum(denom, 1e-8)).astype(np.float32))
        return peaks_list

    print("\n=== Running Classical Photometric Color-Simplex Baseline (N_ref=7000, N_bg=2500, N_inj=500) ===")
    ref_peaks = extract_peaks(images[:7000], sky_sigmas[:7000], "Classical [ref 7000]")
    ref_bank = np.concatenate([p for p in ref_peaks if len(p) > 0], axis=0)
    print(f"Classical reference peak color bank: {ref_bank.shape}")
    nn = NearestNeighbors(n_neighbors=10, metric="euclidean", n_jobs=-1).fit(ref_bank)

    def score_list(plist: list[np.ndarray]) -> np.ndarray:
        scores = np.zeros(len(plist), dtype=np.float32)
        for i, p in enumerate(plist):
            if len(p) > 0:
                dists, _ = nn.kneighbors(p, return_distance=True)
                scores[i] = float(np.max(dists.mean(axis=1)))
        return scores

    bg_scores = score_list(extract_peaks(images[7000:9500], sky_sigmas[7000:9500], "Classical [bg 2500]"))
    bg_clean = bg_scores[~bg_sat_mask]

    res: dict[str, object] = {
        "model": "classical_color_simplex",
        "n_ref_peaks": len(ref_bank),
        "bg_sat_vetoed": int(bg_sat_mask.sum()),
        "cells": {},
        "cells_vetoed": {},
        "matched_tech_vs_null": {},
    }
    raw_inj: dict[str, np.ndarray] = {}

    for cls in CORE_CLASSES:
        res["cells"][cls] = {}  # type: ignore[index]
        res["cells_vetoed"][cls] = {}  # type: ignore[index]
        for snr in CORE_SNRS:
            skey = str(int(snr))
            inj_imgs, _ = generate_injected_cell(
                images[9500:10000], sky_sigmas[9500:10000], cls, snr, psf_fwhm, stellar_locus
            )
            inj_s = score_list(extract_peaks(inj_imgs, sky_sigmas[9500:10000], f"Classical [{cls} {skey}]"))
            raw_inj[f"{cls}_{skey}"] = inj_s
            res["cells"][cls][skey] = compute_metrics_10k(bg_scores, inj_s)  # type: ignore[index]
            res["cells_vetoed"][cls][skey] = compute_metrics_10k(bg_clean, inj_s)  # type: ignore[index]

    for snr in CORE_SNRS:
        skey = str(int(snr))
        null_s = raw_inj[f"null_star_{skey}"]
        res["matched_tech_vs_null"][skey] = {}  # type: ignore[index]
        for cls in CORE_CLASSES[1:]:
            c_s = raw_inj[f"{cls}_{skey}"]
            y = np.concatenate([np.zeros(len(null_s)), np.ones(len(c_s))])
            res["matched_tech_vs_null"][skey][cls] = float(roc_auc_score(y, np.concatenate([null_s, c_s])))  # type: ignore[index]

    res["elapsed_sec"] = float(time.perf_counter() - t0)
    (out_dir / "classical_color_simplex.json").write_text(json.dumps(res, indent=2))
    print(f"Finished Classical Color-Simplex in {res['elapsed_sec']:.1f}s")
    for snr in ["40", "100", "250"]:
        vals = [res["cells"][c][snr]["auroc"] for c in CORE_CLASSES]  # type: ignore[index]
        print(f"  SNR={snr:>3} | null={vals[0]:.3f} | r_flash={vals[1]:.3f} | gz={vals[2]:.3f} | triad={vals[3]:.3f}")


def run_model_10k(
    model_name: str,
    images: np.ndarray,
    sky_sigmas: np.ndarray,
    psf_fwhm: tuple[float, float, float],
    stellar_locus: np.ndarray,
    bg_sat_mask: np.ndarray,
    device: torch.device,
    out_dir: Path,
    emb_dir: Path,
    patches_per_image: int = 6,
    batch_size: int = 32,
) -> None:
    """Run one frozen foundation model (Global + PatchCore multi-k) in a single pass on N=10,000."""
    t0 = time.perf_counter()
    bs = min(batch_size, 8) if model_name == "aion_base" else batch_size
    crop_sz = 96 if model_name == "aion_base" else 144

    print(f"\n=== Running {model_name} (N=10,000 single-pass Global + PatchCore, bs={bs}) ===")
    bundle = build_unified_model(model_name, device=device)
    has_patch = model_name != "astroclip"

    rng_bank = np.random.default_rng(42)
    extra_seeds = (137, 2026) if model_name == "astrodino" else ()
    extra_rngs = {s: np.random.default_rng(s) for s in extra_seeds}
    extra_bank_chunks: dict[int, list[torch.Tensor]] = {s: [] for s in extra_seeds}

    real_global_chunks: list[np.ndarray] = []
    bank_chunks: list[torch.Tensor] = []
    grid_hw: tuple[int, int] | None = None

    # 1A. Reference pool 0..6999: global embeddings + PatchCore memory bank (+ 2 extra seeds for AstroDINO)
    for start in tqdm(range(0, 7000, bs), desc=f"{model_name} [ref 7000]"):
        end = min(start + bs, 7000)
        g_emb, p_tok, ghw = forward_global_and_patches(bundle, images[start:end])
        real_global_chunks.append(g_emb)
        if has_patch and p_tok is not None:
            grid_hw = ghw
            b_sz, p_cnt, _ = p_tok.shape
            k_sub = min(patches_per_image, p_cnt)
            idx = torch.from_numpy(
                np.stack([rng_bank.choice(p_cnt, size=k_sub, replace=False) for _ in range(b_sz)], axis=0)
            ).to(device)
            gathered = torch.gather(p_tok, 1, idx.unsqueeze(-1).expand(-1, -1, p_tok.shape[-1]))
            bank_chunks.append(gathered.reshape(-1, p_tok.shape[-1]).cpu())
            for s in extra_seeds:
                idx_s = torch.from_numpy(
                    np.stack([extra_rngs[s].choice(p_cnt, size=k_sub, replace=False) for _ in range(b_sz)], axis=0)
                ).to(device)
                g_s = torch.gather(p_tok, 1, idx_s.unsqueeze(-1).expand(-1, -1, p_tok.shape[-1]))
                extra_bank_chunks[s].append(g_s.reshape(-1, p_tok.shape[-1]).cpu())

    bank_t: torch.Tensor | None = None
    extra_banks_t: dict[int, torch.Tensor] = {}
    bank_size = 0
    emb_dir.mkdir(parents=True, exist_ok=True)
    if has_patch:
        memory_bank = torch.cat(bank_chunks, dim=0)
        np.save(emb_dir / f"{model_name}_bank.npy", memory_bank.numpy().astype(np.float16))
        bank_size = int(memory_bank.shape[0])
        bank_t = memory_bank.to(device).T.contiguous()
        del bank_chunks, memory_bank
        for s in extra_seeds:
            mb_s = torch.cat(extra_bank_chunks[s], dim=0).to(device)
            extra_banks_t[s] = mb_s.T.contiguous()
            del mb_s
        extra_bank_chunks.clear()

    # 1B. Held-out clean background 7000..9499: global embeddings + PatchCore scores
    bg_patch_by_k: dict[int, list[np.ndarray]] = {k: [] for k in K_VALUES}
    bg_patch_top3_list: list[np.ndarray] = []
    bg_extra_seeds: dict[int, list[np.ndarray]] = {s: [] for s in extra_seeds}
    for start in tqdm(range(7000, 9500, bs), desc=f"{model_name} [bg 2500]"):
        end = min(start + bs, 9500)
        g_emb, p_tok, _ = forward_global_and_patches(bundle, images[start:end])
        real_global_chunks.append(g_emb)
        if has_patch and p_tok is not None and bank_t is not None:
            mbk, top3, _ = score_patch_batch_multi_k(p_tok, bank_t)
            for k in K_VALUES:
                bg_patch_by_k[k].append(mbk[k])
            bg_patch_top3_list.append(top3)
            for s in extra_seeds:
                mbk_s, _, _ = score_patch_batch_multi_k(p_tok, extra_banks_t[s], k_values=(5,))
                bg_extra_seeds[s].append(mbk_s[5])

    # 1C. Injection base cutouts 9500..9999: unmodified global embeddings (for exact paired Delta-z)
    for start in tqdm(range(9500, 10000, bs), desc=f"{model_name} [base 500]"):
        end = min(start + bs, 10000)
        g_emb, _, _ = forward_global_and_patches(bundle, images[start:end])
        real_global_chunks.append(g_emb)

    real_global = np.concatenate(real_global_chunks, axis=0)  # (10000, D)
    bg_patch_scores = {k: np.concatenate(bg_patch_by_k[k], axis=0) for k in K_VALUES} if has_patch else {}
    bg_patch_top3 = np.concatenate(bg_patch_top3_list, axis=0) if has_patch else np.empty(0, dtype=np.float32)
    bg_extra_seed_scores = {s: np.concatenate(bg_extra_seeds[s], axis=0) for s in extra_seeds}

    # 2. On-the-fly injected cells: 4 classes x 4 SNRs x 500 = 8,000 cutouts
    inj_global_by_cell: dict[str, np.ndarray] = {}
    inj_patch_by_cell: dict[str, dict[int, np.ndarray]] = {}
    inj_top3_by_cell: dict[str, np.ndarray] = {}
    inj_extra_seed_by_cell: dict[str, dict[int, np.ndarray]] = {}
    loc_by_cell: dict[str, float] = {}

    base_imgs = images[9500:10000]
    base_sigs = sky_sigmas[9500:10000]

    for cls in CORE_CLASSES:
        for snr in CORE_SNRS:
            skey = str(int(snr))
            ckey = f"{cls}__{skey}"
            inj_imgs, centers = generate_injected_cell(
                base_imgs, base_sigs, cls, snr, psf_fwhm, stellar_locus
            )
            g_chunks: list[np.ndarray] = []
            pk_chunks: dict[int, list[np.ndarray]] = {k: [] for k in K_VALUES}
            t3_chunks: list[np.ndarray] = []
            am_chunks: list[np.ndarray] = []
            es_chunks: dict[int, list[np.ndarray]] = {s: [] for s in extra_seeds}

            for start in tqdm(range(0, len(inj_imgs), bs), desc=f"{model_name} [{cls[:10]} {skey}]", leave=False):
                end = min(start + bs, len(inj_imgs))
                g_emb, p_tok, _ = forward_global_and_patches(bundle, inj_imgs[start:end])
                g_chunks.append(g_emb)
                if has_patch and p_tok is not None and bank_t is not None:
                    mbk, top3, amax = score_patch_batch_multi_k(p_tok, bank_t)
                    for k in K_VALUES:
                        pk_chunks[k].append(mbk[k])
                    t3_chunks.append(top3)
                    am_chunks.append(amax)
                    for s in extra_seeds:
                        mbk_s, _, _ = score_patch_batch_multi_k(p_tok, extra_banks_t[s], k_values=(5,))
                        es_chunks[s].append(mbk_s[5])

            inj_global_by_cell[ckey] = np.concatenate(g_chunks, axis=0)
            if has_patch and grid_hw is not None:
                inj_patch_by_cell[ckey] = {k: np.concatenate(pk_chunks[k], axis=0) for k in K_VALUES}
                inj_top3_by_cell[ckey] = np.concatenate(t3_chunks, axis=0)
                if extra_seeds:
                    inj_extra_seed_by_cell[ckey] = {s: np.concatenate(es_chunks[s], axis=0) for s in extra_seeds}
                am_all = np.concatenate(am_chunks, axis=0)
                loc_by_cell[ckey] = localization_from_argmax(am_all, grid_hw, centers, crop_size=crop_sz)

    # Free GPU before CPU metric computation
    del bundle, bank_t, extra_banks_t
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    # 3. Compute global metrics (cosine k-NN k=10 + Isolation Forest cross-check at SNR=250 + Delta-z)
    print(f"Scoring global k-NN & bootstrap CIs for {model_name}...")
    ref_g = real_global[:7000]
    bg_g = real_global[7000:9500]
    base_g = real_global[9500:10000]

    # Reference pairwise median cosine distance (1,000 random ref pairs) for normalized Delta-z
    rng_pair = np.random.default_rng(123)
    ref_norm = l2_normalize(ref_g)
    ia = rng_pair.integers(0, len(ref_norm), size=2000)
    ib = rng_pair.integers(0, len(ref_norm), size=2000)
    med_ref_cos_dist = float(np.median(1.0 - np.clip(np.sum(ref_norm[ia] * ref_norm[ib], axis=1), -1.0, 1.0)))

    bg_knn = score_knn_cosine(ref_g, bg_g, k=10)
    bg_knn_vetoed = bg_knn[~bg_sat_mask]
    bg_iso = score_isolation_forest(ref_g, bg_g, seed=42)

    # Fit IsoForest once on ref_g for SNR=250 cross-check
    from sklearn.ensemble import IsolationForest

    iso = IsolationForest(n_estimators=200, random_state=42, n_jobs=-1).fit(ref_norm)

    global_res: dict[str, dict] = {}
    global_vetoed_res: dict[str, dict] = {}
    global_knn_scores: dict[str, np.ndarray] = {}
    for cls in CORE_CLASSES:
        global_res[cls] = {}
        global_vetoed_res[cls] = {}
        for snr in CORE_SNRS:
            skey = str(int(snr))
            ckey = f"{cls}__{skey}"
            ig = inj_global_by_cell[ckey]
            dz = paired_cosine_shift(base_g, ig)
            inj_knn = score_knn_cosine(ref_g, ig, k=10)
            global_knn_scores[ckey] = inj_knn
            cell_entry: dict[str, object] = {
                "median_delta_z": float(np.median(dz)),
                "normalized_delta_z": float(np.median(dz) / max(med_ref_cos_dist, 1e-8)),
                "knn": compute_metrics_10k(bg_knn, inj_knn),
            }
            if snr == 250.0:
                inj_iso = -iso.decision_function(l2_normalize(ig))
                cell_entry["isolation_forest_auroc"] = float(
                    roc_auc_score(
                        np.concatenate([np.zeros(len(bg_iso)), np.ones(len(inj_iso))]),
                        np.concatenate([bg_iso, inj_iso]),
                    )
                )
            global_res[cls][skey] = cell_entry
            global_vetoed_res[cls][skey] = compute_metrics_10k(bg_knn_vetoed, inj_knn)

    # Global matched-SNR tech vs null_star
    global_vs_null: dict[str, dict] = {}
    for snr in CORE_SNRS:
        skey = str(int(snr))
        null_s = global_knn_scores[f"null_star__{skey}"]
        global_vs_null[skey] = {}
        for cls in CORE_CLASSES[1:]:
            c_s = global_knn_scores[f"{cls}__{skey}"]
            y = np.concatenate([np.zeros(len(null_s)), np.ones(len(c_s))])
            global_vs_null[skey][cls] = float(roc_auc_score(y, np.concatenate([null_s, c_s])))

    # 4. PatchCore metrics (primary k=5 + vetoed + k-sensitivity k=1,5,10,20 + top3 + matched tech vs null)
    patch_res: dict[str, object] = {}
    if has_patch and grid_hw is not None:
        bg_k5 = bg_patch_scores[5]
        bg_k5_vetoed = bg_k5[~bg_sat_mask]
        p_cells: dict[str, dict] = {}
        p_cells_vetoed: dict[str, dict] = {}
        p_k_sens: dict[str, dict] = {str(k): {} for k in K_VALUES}
        p_vs_null: dict[str, dict] = {}

        for cls in CORE_CLASSES:
            p_cells[cls] = {}
            p_cells_vetoed[cls] = {}
            for k in K_VALUES:
                p_k_sens[str(k)][cls] = {}
            for snr in CORE_SNRS:
                skey = str(int(snr))
                ckey = f"{cls}__{skey}"
                inj_k5 = inj_patch_by_cell[ckey][5]
                p_cells[cls][skey] = {
                    "max_patch": compute_metrics_10k(bg_k5, inj_k5),
                    "top3_patch_auroc": float(
                        roc_auc_score(
                            np.concatenate([np.zeros(len(bg_patch_top3)), np.ones(len(inj_top3_by_cell[ckey]))]),
                            np.concatenate([bg_patch_top3, inj_top3_by_cell[ckey]]),
                        )
                    ),
                    "localization_acc_16px": float(loc_by_cell[ckey]),
                }
                p_cells_vetoed[cls][skey] = compute_metrics_10k(bg_k5_vetoed, inj_k5)
                for k in K_VALUES:
                    y_k = np.concatenate([np.zeros(len(bg_patch_scores[k])), np.ones(len(inj_patch_by_cell[ckey][k]))])
                    p_k_sens[str(k)][cls][skey] = float(
                        roc_auc_score(y_k, np.concatenate([bg_patch_scores[k], inj_patch_by_cell[ckey][k]]))
                    )

        for snr in CORE_SNRS:
            skey = str(int(snr))
            null_p = inj_patch_by_cell[f"null_star__{skey}"][5]
            p_vs_null[skey] = {}
            for cls in CORE_CLASSES[1:]:
                c_p = inj_patch_by_cell[f"{cls}__{skey}"][5]
                y = np.concatenate([np.zeros(len(null_p)), np.ones(len(c_p))])
                p_vs_null[skey][cls] = float(roc_auc_score(y, np.concatenate([null_p, c_p])))

        seed_stability: dict[str, dict] = {}
        if extra_seeds:
            for cls in CORE_CLASSES:
                seed_stability[cls] = {}
                for snr in CORE_SNRS:
                    skey = str(int(snr))
                    ckey = f"{cls}__{skey}"
                    aurocs = [float(p_cells[cls][skey]["max_patch"]["auroc"])]
                    t1s = [float(p_cells[cls][skey]["max_patch"]["tpr_at_1pct_fpr"])]
                    for s in extra_seeds:
                        bg_s = bg_extra_seed_scores[s]
                        inj_s = inj_extra_seed_by_cell[ckey][s]
                        y_s = np.concatenate([np.zeros(len(bg_s)), np.ones(len(inj_s))])
                        aurocs.append(float(roc_auc_score(y_s, np.concatenate([bg_s, inj_s]))))
                        th1 = float(np.quantile(bg_s, 0.99))
                        t1s.append(float(np.mean(inj_s > th1)))
                    seed_stability[cls][skey] = {
                        "seeds": [42, *extra_seeds],
                        "aurocs": aurocs,
                        "auroc_mean": float(np.mean(aurocs)),
                        "auroc_std": float(np.std(aurocs)),
                        "tpr1_mean": float(np.mean(t1s)),
                        "tpr1_std": float(np.std(t1s)),
                    }

        patch_res = {
            "grid_hw": list(grid_hw),
            "crop_size": crop_sz,
            "memory_bank_size": bank_size,
            "patches_per_image": patches_per_image,
            "cells": p_cells,
            "cells_vetoed": p_cells_vetoed,
            "k_sensitivity_auroc": p_k_sens,
            "seed_stability": seed_stability if extra_seeds else None,
            "matched_tech_vs_null": p_vs_null,
        }

    # Save compact cached embeddings & scores for fast re-analysis
    emb_dir.mkdir(parents=True, exist_ok=True)
    save_dict: dict[str, np.ndarray] = {
        "real_global": real_global.astype(np.float16),
        "bg_knn": bg_knn.astype(np.float32),
    }
    for ckey, arr in global_knn_scores.items():
        save_dict[f"inj_knn__{ckey}"] = arr.astype(np.float32)
    if has_patch:
        save_dict["bg_patch_k5"] = bg_patch_scores[5]
        for ckey in inj_patch_by_cell:
            save_dict[f"inj_patch_k5__{ckey}"] = inj_patch_by_cell[ckey][5]
    np.savez_compressed(emb_dir / f"{model_name}_10k.npz", **save_dict)

    elapsed = float(time.perf_counter() - t0)
    result = {
        "model": model_name,
        "n_ref": 7000,
        "n_bg": 2500,
        "n_inj": 500,
        "bg_sat_vetoed": int(bg_sat_mask.sum()),
        "med_ref_cos_dist": med_ref_cos_dist,
        "elapsed_sec": elapsed,
        "global": global_res,
        "global_vetoed": global_vetoed_res,
        "global_matched_tech_vs_null": global_vs_null,
        "patch": patch_res if has_patch else None,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"model_{model_name}.json").write_text(json.dumps(result, indent=2))
    print(f"Finished {model_name} in {elapsed:.1f}s -> {out_dir / f'model_{model_name}.json'}")

    # Crisp summary print
    for snr in ["40", "100", "250"]:
        gv = [global_res[c][snr]["knn"]["auroc"] for c in CORE_CLASSES]
        print(f"  GLOBAL SNR={snr:>3} | null={gv[0]:.3f} | r_flash={gv[1]:.3f} | gz={gv[2]:.3f} | triad={gv[3]:.3f}")
    if has_patch:
        for snr in ["40", "100", "250"]:
            pv = [patch_res["cells"][c][snr]["max_patch"]["auroc"] for c in CORE_CLASSES]  # type: ignore[index]
            t1 = [patch_res["cells"][c][snr]["max_patch"]["tpr_at_1pct_fpr"] for c in CORE_CLASSES]  # type: ignore[index]
            print(
                f"  PATCH  SNR={snr:>3} | null={pv[0]:.3f} ({t1[0]:.0%}) | "
                f"r_flash={pv[1]:.3f} ({t1[1]:.0%}) | gz={pv[2]:.3f} ({t1[2]:.0%}) | triad={pv[3]:.3f} ({t1[3]:.0%})"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full N=10,000 OJA benchmark.")
    parser.add_argument(
        "--models",
        nargs="*",
        default=[
            "zoobot_convnext_nano",
            "dinov2_vitb14",
            "dinov2_vitl14_torgb",
            "astrodino",
            "astroclip",
            "aion_base",
        ],
    )
    parser.add_argument("--include-classical", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--data-npz", type=Path, default=Path("data/decals_10000.npz"))
    parser.add_argument("--stats-json", type=Path, default=Path("data/decals_10000_stats.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/oja_10k"))
    parser.add_argument("--emb-dir", type=Path, default=Path("embeddings_10k"))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    device = get_device()
    print(f"Device: {describe_device(device)}")

    data = np.load(args.data_npz)
    images = data["images"]
    sky_sigmas = data["sky_sigmas"]
    stats = json.loads(args.stats_json.read_text())

    # Use unresolved DECaLS seeing PSF (4.4, 4.1, 3.9 px ~ 1.15"/1.07"/1.02", Dey et al. 2019)
    psf = stats["unresolved_seeing_psf_fwhm_px"]
    psf_fwhm = (float(psf["g"]), float(psf["r"]), float(psf["z"]))
    stellar_locus = np.asarray(stats["compact_source_flux_ratios_grz"], dtype=np.float32)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bg_sat_mask = compute_saturation_mask(images[7000:9500], sky_sigmas[7000:9500], snr_thresh=1500.0)
    print(
        f"Loaded {images.shape} | PSF={psf_fwhm} | locus={len(stellar_locus)} | "
        f"bg saturated (>=1500 sigma): {bg_sat_mask.sum()}/{len(bg_sat_mask)} ({bg_sat_mask.mean():.1%})"
    )

    if args.include_classical:
        cpath = args.out_dir / "classical_color_simplex.json"
        if args.overwrite or not cpath.exists():
            run_classical_color_simplex(images, sky_sigmas, psf_fwhm, stellar_locus, bg_sat_mask, args.out_dir)
        else:
            print(f"Skipping classical_color_simplex (already exists at {cpath})")

    for m in args.models:
        mpath = args.out_dir / f"model_{m}.json"
        if not args.overwrite and mpath.exists():
            print(f"Skipping {m} (already exists at {mpath})")
            continue
        run_model_10k(
            model_name=m,
            images=images,
            sky_sigmas=sky_sigmas,
            psf_fwhm=psf_fwhm,
            stellar_locus=stellar_locus,
            bg_sat_mask=bg_sat_mask,
            device=device,
            out_dir=args.out_dir,
            emb_dir=args.emb_dir,
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    main()
