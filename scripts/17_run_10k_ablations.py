"""Full OJA Journal Ablations (reusing cached N=10,000 reference embeddings & PatchCore banks):

1. Continuous Radial Sensitivity Profile (r = 0, 8, 16, 24, 34, 46, 56 px) at SNR=250 (N_inj=250)
   across all 5 global rungs + AstroDINO (Patch) + AION-1 Base (Patch).
2. All-Band Narrowband Flash Check (g-only, r-only, z-only) at SNR=40, 100, 250 across models
   + AION-1 discrete ImageCodec signal survival audit across all 3 bands + cosmic rays.
3. Cosmic-Ray vs. Moffat-PSF Laser Discrimination (cosmic_ray_r_hit vs. monochromatic_r_flash)
   at SNR=40, 100, 250 across PatchCore models & Classical Color-Simplex.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from scipy.signal import fftconvolve
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm

# Reuse helpers cleanly from 16_run_10k_main_benchmark
sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib

m16 = importlib.import_module("16_run_10k_main_benchmark")

from astro_technosig_bench.device import describe_device, get_device
from astro_technosig_bench.eval import paired_cosine_shift, score_knn_cosine
from astro_technosig_bench.injector import render_moffat_psf

RADII_PX = [0.0, 8.0, 16.0, 24.0, 34.0, 46.0, 56.0]
RADIAL_CLASSES = ["null_star", "monochromatic_r_flash", "impossible_color_gz"]
MULTIBAND_CLASSES = [
    "monochromatic_g_flash",
    "monochromatic_r_flash",
    "monochromatic_z_flash",
    "cosmic_ray_r_hit",
]
ABL_SNRS = [40.0, 100.0, 250.0]


def run_aion_multiband_codec_audit(
    base_imgs: np.ndarray,
    base_sigs: np.ndarray,
    psf_fwhm: tuple[float, float, float],
    stellar_locus: np.ndarray,
    device: torch.device,
    out_dir: Path,
) -> dict[str, dict]:
    """Audit AION-1 ImageCodec survival across null_star, g/r/z flashes, impossible_gz, triad, and cosmic ray."""
    from aion.codecs import CodecManager
    from aion.modalities import LegacySurveyImage

    codec_manager = CodecManager(device=device)
    classes = [
        "null_star",
        "monochromatic_g_flash",
        "monochromatic_r_flash",
        "monochromatic_z_flash",
        "cosmic_ray_r_hit",
        "impossible_color_gz",
        "offcenter_geometric_triad",
    ]
    n_check = 50
    orig_sub = base_imgs[:n_check]
    sigs_sub = base_sigs[:n_check]

    @torch.inference_mode()
    def encode_decode(batch_grz: np.ndarray, cm) -> np.ndarray:
        outs = []
        for s in range(0, len(batch_grz), 16):
            flux = (
                torch.from_numpy(np.asarray(batch_grz[s : s + 16], dtype=np.float32))
                .permute(0, 3, 1, 2)
                .contiguous()
                .to(device)
            )
            mod = LegacySurveyImage(flux=flux, bands=["DES-G", "DES-R", "DES-Z"])
            toks = cm.encode(mod)
            dec = cm.decode(toks, LegacySurveyImage, bands=["DES-G", "DES-R", "DES-Z"])
            bidx = [dec.bands.index(b) for b in ["DES-G", "DES-R", "DES-Z"]]
            outs.append(dec.flux[:, bidx, :, :].permute(0, 2, 3, 1).detach().cpu().float().numpy())
        return np.concatenate(outs, axis=0)

    dec_orig = encode_decode(orig_sub, codec_manager)
    h_dec, w_dec = dec_orig.shape[1], dec_orig.shape[2]
    crop_off = (152 - h_dec) // 2
    orig_crop = orig_sub[:, crop_off : crop_off + h_dec, crop_off : crop_off + w_dec, :]
    yy, xx = np.mgrid[:h_dec, :w_dec]

    audit: dict[str, dict] = {}
    for cls in classes:
        audit[cls] = {}
        for snr in ABL_SNRS:
            inj_sub, centers = m16.generate_injected_cell(
                orig_sub, sigs_sub, cls, snr, psf_fwhm, stellar_locus, radial_offset_px=34.0, base_seed=30260000
            )
            dec_inj = encode_decode(inj_sub, codec_manager)
            inj_crop = inj_sub[:, crop_off : crop_off + h_dec, crop_off : crop_off + w_dec, :]
            true_diff = inj_crop - orig_crop
            dec_diff = dec_inj - dec_orig

            surv_list = []
            cos_list = []
            inside = 0
            for i in range(n_check):
                y0 = centers[i, 0] - crop_off
                x0 = centers[i, 1] - crop_off
                if not (6 <= y0 < h_dec - 6 and 6 <= x0 < w_dec - 6):
                    continue
                inside += 1
                ap = np.hypot(yy - y0, xx - x0) <= 6.0
                t_flux = np.array([true_diff[i, :, :, b][ap].sum() for b in range(3)], dtype=np.float64)
                d_flux = np.array([dec_diff[i, :, :, b][ap].sum() for b in range(3)], dtype=np.float64)
                tn = float(np.linalg.norm(t_flux))
                dn = float(np.linalg.norm(d_flux))
                surv_list.append(float(np.dot(d_flux, t_flux) / max(tn * tn, 1e-12)))
                cos_list.append(float(np.dot(d_flux, t_flux) / max(tn * dn, 1e-12)) if dn > 1e-8 else 0.0)

            audit[cls][str(int(snr))] = {
                "fraction_inside_codec_fov": float(inside / n_check),
                "median_flux_survival": float(np.median(surv_list)) if surv_list else 0.0,
                "median_color_cosine_fidelity": float(np.median(cos_list)) if cos_list else 0.0,
            }

    del codec_manager
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    (out_dir / "aion_codec_multiband_audit.json").write_text(json.dumps(audit, indent=2))
    print("\n=== AION-1 Multi-Band & Cosmic-Ray Codec Audit (SNR=250) ===")
    for cls in classes:
        a = audit[cls]["250"]
        print(
            f"  {cls:<26} | inside={a['fraction_inside_codec_fov']:4.0%} "
            f"| flux_surv={a['median_flux_survival']:5.2f} | color_cos={a['median_color_cosine_fidelity']:5.3f}"
        )
    return audit


def run_classical_multiband_and_cr(
    images: np.ndarray,
    sky_sigmas: np.ndarray,
    psf_fwhm: tuple[float, float, float],
    stellar_locus: np.ndarray,
    out_dir: Path,
) -> dict[str, dict]:
    """Evaluate Classical Color-Simplex on g/r/z flashes and cosmic_ray_r_hit (N_inj=250)."""
    psfs_norm = []
    for b in range(3):
        p = render_moffat_psf((21, 21), 10.0, 10.0, psf_fwhm[b])
        psfs_norm.append(p / np.sqrt(np.sum(p**2)))

    def extract_peaks(imgs: np.ndarray, sigs: np.ndarray) -> list[np.ndarray]:
        out = []
        for i in range(len(imgs)):
            crop = imgs[i, 4:148, 4:148, :]
            sig = sigs[i]
            f_maps = [fftconvolve(crop[:, :, b], psfs_norm[b], mode="same") for b in range(3)]
            s_maps = [f_maps[b] / sig[b] for b in range(3)]
            f_stack = np.stack(f_maps, axis=-1)
            s_max = np.max(np.stack(s_maps, axis=-1), axis=-1)
            inner = np.zeros_like(s_max, dtype=bool)
            inner[5:-5, 5:-5] = True
            lmax = (ndimage.maximum_filter(s_max, size=7) == s_max) & inner & (s_max >= 5.0)
            ys, xs = np.where(lmax)
            if len(ys) == 0:
                out.append(np.empty((0, 3), dtype=np.float32))
                continue
            if len(ys) > 20:
                top = np.argsort(-s_max[ys, xs])[:20]
                ys, xs = ys[top], xs[top]
            vals = f_stack[ys, xs, :]
            denom = np.sum(np.abs(vals), axis=1, keepdims=True)
            out.append((vals / np.maximum(denom, 1e-8)).astype(np.float32))
        return out

    # Use 2,000 ref cutouts for fast peak bank or all 7,000 (7,000 takes ~25s)
    ref_bank = np.concatenate([p for p in extract_peaks(images[:7000], sky_sigmas[:7000]) if len(p) > 0], axis=0)
    nn = NearestNeighbors(n_neighbors=10, metric="euclidean", n_jobs=-1).fit(ref_bank)

    def score_list(plist: list[np.ndarray]) -> np.ndarray:
        s = np.zeros(len(plist), dtype=np.float32)
        for i, p in enumerate(plist):
            if len(p) > 0:
                d, _ = nn.kneighbors(p, return_distance=True)
                s[i] = float(np.max(d.mean(axis=1)))
        return s

    bg_s = score_list(extract_peaks(images[7000:9500], sky_sigmas[7000:9500]))
    base_sub = images[9500:9750]
    sigs_sub = sky_sigmas[9500:9750]

    res: dict[str, dict] = {"cells": {}, "flash_vs_cosmic_ray": {}}
    raw: dict[str, np.ndarray] = {}
    for cls in MULTIBAND_CLASSES:
        res["cells"][cls] = {}
        for snr in ABL_SNRS:
            skey = str(int(snr))
            inj_sub, _ = m16.generate_injected_cell(
                base_sub, sigs_sub, cls, snr, psf_fwhm, stellar_locus, radial_offset_px=34.0, base_seed=40260000
            )
            sc = score_list(extract_peaks(inj_sub, sigs_sub))
            raw[f"{cls}_{skey}"] = sc
            res["cells"][cls][skey] = m16.compute_metrics_10k(bg_s, sc, n_boot=500)

    for snr in ABL_SNRS:
        skey = str(int(snr))
        cr_s = raw[f"cosmic_ray_r_hit_{skey}"]
        fl_s = raw[f"monochromatic_r_flash_{skey}"]
        y = np.concatenate([np.zeros(len(cr_s)), np.ones(len(fl_s))])
        res["flash_vs_cosmic_ray"][skey] = float(roc_auc_score(y, np.concatenate([cr_s, fl_s])))

    (out_dir / "classical_multiband_cr.json").write_text(json.dumps(res, indent=2))
    return res


def eval_batch_set(
    bundle,
    inj_imgs: np.ndarray,
    centers: np.ndarray,
    bs: int,
    has_patch: bool,
    bank_t: torch.Tensor | None,
    crop_sz: int,
) -> tuple[np.ndarray, np.ndarray | None, float]:
    g_chunks = []
    p_chunks = []
    am_chunks = []
    ghw_last = None
    for s in range(0, len(inj_imgs), bs):
        g_emb, p_tok, ghw = m16.forward_global_and_patches(bundle, inj_imgs[s : s + bs])
        g_chunks.append(g_emb)
        if has_patch and p_tok is not None and bank_t is not None:
            ghw_last = ghw
            mbk, _, amax = m16.score_patch_batch_multi_k(p_tok, bank_t, k_values=(5,))
            p_chunks.append(mbk[5])
            am_chunks.append(amax)
    g_all = np.concatenate(g_chunks, axis=0)
    if has_patch and ghw_last is not None:
        p_all = np.concatenate(p_chunks, axis=0)
        loc = m16.localization_from_argmax(
            np.concatenate(am_chunks, axis=0), ghw_last, centers, crop_size=crop_sz
        )
        return g_all, p_all, loc
    return g_all, None, 0.0


def main() -> None:
    root = Path("/Users/dan/Documents/danfun/astro-technosig-bench")
    out_dir = root / "outputs/oja_10k"
    emb_dir = root / "embeddings_10k"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print(f"Device: {describe_device(device)}")

    data = np.load(root / "data/decals_10000.npz")
    images = data["images"]
    sky_sigmas = data["sky_sigmas"]
    stats = json.loads((root / "data/decals_10000_stats.json").read_text())
    psf = stats["unresolved_seeing_psf_fwhm_px"]
    psf_fwhm = (float(psf["g"]), float(psf["r"]), float(psf["z"]))
    stellar_locus = np.asarray(stats["compact_source_flux_ratios_grz"], dtype=np.float32)

    base_sub = images[9500:9750]  # N_inj = 250 for ablations (disjoint from ref & bg)
    sigs_sub = sky_sigmas[9500:9750]

    # 1. AION-1 Multi-band & Cosmic-Ray ImageCodec Audit
    codec_path = out_dir / "aion_codec_multiband_audit.json"
    if not codec_path.exists():
        run_aion_multiband_codec_audit(base_sub, sigs_sub, psf_fwhm, stellar_locus, device, out_dir)
    else:
        print("Skipping AION codec multiband audit (already exists)")

    # 2. Classical Multi-band & Cosmic-Ray Check
    cl_path = out_dir / "classical_multiband_cr.json"
    if not cl_path.exists():
        run_classical_multiband_and_cr(images, sky_sigmas, psf_fwhm, stellar_locus, out_dir)
    else:
        print("Skipping classical multiband/CR check (already exists)")

    # 3. Model Ablations: Radial Sensitivity Curve (0..56 px) + Multi-band (g/r/z) + Cosmic-Ray vs PSF
    radial_models = [
        "dinov2_vitb14",
        "astrodino",
        "astroclip",
        "aion_base",
        "zoobot_convnext_nano",
    ]
    radial_path = out_dir / "radial_sensitivity_curve.json"
    multiband_path = out_dir / "multiband_and_cosmic_ray.json"
    radial_all: dict[str, dict] = json.loads(radial_path.read_text()) if radial_path.exists() else {}
    mb_all: dict[str, dict] = json.loads(multiband_path.read_text()) if multiband_path.exists() else {}

    for m_name in radial_models:
        if m_name in radial_all and m_name in mb_all:
            print(f"Skipping {m_name} ablations (already computed)")
            continue
        t0 = time.perf_counter()
        bs = 8 if m_name == "aion_base" else 32
        crop_sz = 96 if m_name == "aion_base" else 144
        has_patch = m_name != "astroclip"

        print(f"\n=== Running Ablations for {m_name} (Radial 0..56px + g/r/z + Cosmic Ray) ===")
        cached = np.load(emb_dir / f"{m_name}_10k.npz")
        real_global = cached["real_global"].astype(np.float32)
        ref_g = real_global[:7000]
        base_g = real_global[9500:9750]
        bg_knn = cached["bg_knn"].astype(np.float32)

        bank_t: torch.Tensor | None = None
        bg_patch_k5 = np.empty(0, dtype=np.float32)
        if has_patch:
            bank_np = np.load(emb_dir / f"{m_name}_bank.npy").astype(np.float32)
            bank_t = torch.from_numpy(bank_np).to(device).T.contiguous()
            bg_patch_k5 = cached["bg_patch_k5"].astype(np.float32)
            del bank_np

        bundle = m16.build_unified_model(m_name, device=device)

        # A. Radial Sensitivity Curve (SNR = 250, radii 0..56 px)
        m_rad: dict[str, dict] = {"global": {}, "patch": {} if has_patch else None}  # type: ignore[dict-item]
        for cls in RADIAL_CLASSES:
            m_rad["global"][cls] = {}
            if has_patch:
                m_rad["patch"][cls] = {}
            for r_px in tqdm(RADII_PX, desc=f"{m_name} radial [{cls[:10]}]", leave=False):
                rkey = str(int(r_px))
                inj_imgs, centers = m16.generate_injected_cell(
                    base_sub,
                    sigs_sub,
                    cls,
                    250.0,
                    psf_fwhm,
                    stellar_locus,
                    radial_offset_px=r_px,
                    base_seed=50260000 + int(r_px) * 1000,
                )
                g_all, p_all, loc = eval_batch_set(bundle, inj_imgs, centers, bs, has_patch, bank_t, crop_sz)
                dz = paired_cosine_shift(base_g, g_all)
                inj_knn = score_knn_cosine(ref_g, g_all, k=10)
                y = np.concatenate([np.zeros(len(bg_knn)), np.ones(len(inj_knn))])
                m_rad["global"][cls][rkey] = {
                    "auroc": float(roc_auc_score(y, np.concatenate([bg_knn, inj_knn]))),
                    "median_delta_z": float(np.median(dz)),
                    "tpr_at_5pct_fpr": float(np.mean(inj_knn > np.quantile(bg_knn, 0.95))),
                    "tpr_at_1pct_fpr": float(np.mean(inj_knn > np.quantile(bg_knn, 0.99))),
                }
                if has_patch and p_all is not None:
                    yp = np.concatenate([np.zeros(len(bg_patch_k5)), np.ones(len(p_all))])
                    m_rad["patch"][cls][rkey] = {
                        "auroc": float(roc_auc_score(yp, np.concatenate([bg_patch_k5, p_all]))),
                        "tpr_at_5pct_fpr": float(np.mean(p_all > np.quantile(bg_patch_k5, 0.95))),
                        "tpr_at_1pct_fpr": float(np.mean(p_all > np.quantile(bg_patch_k5, 0.99))),
                        "localization_acc_16px": loc,
                    }
        radial_all[m_name] = m_rad
        radial_path.write_text(json.dumps(radial_all, indent=2))

        # B. Multi-band narrowband flashes (g, r, z) + Cosmic-Ray vs Moffat-PSF laser discrimination
        m_mb: dict[str, dict] = {
            "global": {},
            "patch": {} if has_patch else None,  # type: ignore[dict-item]
            "flash_vs_cosmic_ray": {"global": {}, "patch": {} if has_patch else None},  # type: ignore[dict-item]
        }
        raw_g_scores: dict[str, np.ndarray] = {}
        raw_p_scores: dict[str, np.ndarray] = {}
        for cls in MULTIBAND_CLASSES:
            m_mb["global"][cls] = {}
            if has_patch:
                m_mb["patch"][cls] = {}
            for snr in ABL_SNRS:
                skey = str(int(snr))
                inj_imgs, centers = m16.generate_injected_cell(
                    base_sub,
                    sigs_sub,
                    cls,
                    snr,
                    psf_fwhm,
                    stellar_locus,
                    radial_offset_px=34.0,
                    base_seed=40260000,
                )
                g_all, p_all, loc = eval_batch_set(bundle, inj_imgs, centers, bs, has_patch, bank_t, crop_sz)
                inj_knn = score_knn_cosine(ref_g, g_all, k=10)
                raw_g_scores[f"{cls}_{skey}"] = inj_knn
                m_mb["global"][cls][skey] = m16.compute_metrics_10k(bg_knn, inj_knn, n_boot=500)
                if has_patch and p_all is not None:
                    raw_p_scores[f"{cls}_{skey}"] = p_all
                    pm = m16.compute_metrics_10k(bg_patch_k5, p_all, n_boot=500)
                    pm["localization_acc_16px"] = loc
                    m_mb["patch"][cls][skey] = pm

        for snr in ABL_SNRS:
            skey = str(int(snr))
            cr_g = raw_g_scores[f"cosmic_ray_r_hit_{skey}"]
            fl_g = raw_g_scores[f"monochromatic_r_flash_{skey}"]
            y = np.concatenate([np.zeros(len(cr_g)), np.ones(len(fl_g))])
            m_mb["flash_vs_cosmic_ray"]["global"][skey] = float(roc_auc_score(y, np.concatenate([cr_g, fl_g])))
            if has_patch:
                cr_p = raw_p_scores[f"cosmic_ray_r_hit_{skey}"]
                fl_p = raw_p_scores[f"monochromatic_r_flash_{skey}"]
                m_mb["flash_vs_cosmic_ray"]["patch"][skey] = float(roc_auc_score(y, np.concatenate([cr_p, fl_p])))

        mb_all[m_name] = m_mb
        multiband_path.write_text(json.dumps(mb_all, indent=2))

        del bundle, bank_t
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

        print(f"Completed ablations for {m_name} in {time.perf_counter() - t0:.1f}s")
        print(
            "  Radial gz (0->56 px): "
            + " ".join(f"{r}px={m_rad['global']['impossible_color_gz'][str(int(r))]['auroc']:.3f}" for r in RADII_PX)
        )
        if has_patch:
            print(
                f"  Patch SNR=100 g/r/z/CR: "
                f"g={m_mb['patch']['monochromatic_g_flash']['100']['auroc']:.3f}, "
                f"r={m_mb['patch']['monochromatic_r_flash']['100']['auroc']:.3f}, "
                f"z={m_mb['patch']['monochromatic_z_flash']['100']['auroc']:.3f}, "
                f"CR={m_mb['patch']['cosmic_ray_r_hit']['100']['auroc']:.3f} "
                f"(r_flash vs CR={m_mb['flash_vs_cosmic_ray']['patch']['100']:.3f})"
            )

    print(f"\nAll OJA ablations saved to {out_dir}")


if __name__ == "__main__":
    main()
