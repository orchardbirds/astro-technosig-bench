"""Reviewer #2 Hardening #4: Audit AION-1's discrete ImageCodec tokenizer for signal erasure.

Tests whether AION-1's weak sensitivity to single-band and impossible-color flashes occurs in
the transformer or BEFORE the transformer—inside the discrete ImageCodec quantizer—by encoding
and decoding paired (original, injected) cutouts and measuring flux/color survival at the injection site.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from astro_technosig_bench.device import describe_device, get_device
from astro_technosig_bench.viz import decals_grz_to_rgb


@torch.inference_mode()
def main() -> None:
    from aion.codecs import CodecManager
    from aion.modalities import LegacySurveyImage

    root = Path("/Users/dan/Documents/danfun/astro-technosig-bench")
    device = get_device()
    print(f"Device: {describe_device(device)}")

    codec_manager = CodecManager(device=device)
    real_imgs = np.load(root / "data/pilot_decals_2000.npz")["images"]
    inj_imgs = np.load(root / "data/benchmark_pilot_v1.npz")["injected_images"]
    meta = json.loads((root / "data/benchmark_pilot_v1_meta.json").read_text())
    records = meta["records"]

    # Check 40 paired cutouts per (class, SNR) at SNR = 40, 100, 250
    classes = ["null_star", "monochromatic_r_flash", "impossible_color_gz", "offcenter_geometric_triad"]
    snrs = [40.0, 100.0, 250.0]

    def encode_decode(batch_grz: np.ndarray) -> np.ndarray:
        flux = (
            torch.from_numpy(np.asarray(batch_grz, dtype=np.float32))
            .permute(0, 3, 1, 2)
            .contiguous()
            .to(device)
        )
        mod = LegacySurveyImage(flux=flux, bands=["DES-G", "DES-R", "DES-Z"])
        toks = codec_manager.encode(mod)
        dec = codec_manager.decode(toks, LegacySurveyImage, bands=["DES-G", "DES-R", "DES-Z"])
        # dec.flux has shape (B, C_dec, H_dec, W_dec); map back to (B, H, W, 3) for DES-G, DES-R, DES-Z
        band_idx = [dec.bands.index(b) for b in ["DES-G", "DES-R", "DES-Z"]]
        out = dec.flux[:, band_idx, :, :].permute(0, 2, 3, 1).detach().cpu().float().numpy()
        return out

    # Probe exact output shape/bands once
    probe = encode_decode(real_imgs[:2])
    h_dec, w_dec = probe.shape[1], probe.shape[2]
    crop_off = (152 - h_dec) // 2
    print(f"AION ImageCodec decoded shape: {probe.shape} (crop offset from 152px = {crop_off} px)")

    audit: dict[str, dict] = {}
    vis_examples = []

    for cls in classes:
        audit[cls] = {}
        for snr in snrs:
            rows = [r for r in records if r["injection_class"] == cls and r["snr"] == snr][:40]
            base_idx = np.array([r["base_index"] for r in rows], dtype=int)
            inj_idx = np.array([r["inj_row"] for r in rows], dtype=int)

            orig_batch = real_imgs[base_idx]
            inj_batch = inj_imgs[inj_idx]
            dec_orig = encode_decode(orig_batch)
            dec_inj = encode_decode(inj_batch)

            # Measure aperture residual (radius 6 px around injection center) in true vs codec-decoded difference
            orig_crop = orig_batch[:, crop_off : crop_off + h_dec, crop_off : crop_off + w_dec, :]
            inj_crop = inj_batch[:, crop_off : crop_off + h_dec, crop_off : crop_off + w_dec, :]
            true_diff = inj_crop - orig_crop
            dec_diff = dec_inj - dec_orig

            yy, xx = np.mgrid[:h_dec, :w_dec]
            flux_ratios_r = []
            color_leakage = []
            valid_inside = 0

            for k, rec in enumerate(rows):
                y0 = rec["center_yx"][0] - crop_off
                x0 = rec["center_yx"][1] - crop_off
                if not (6 <= y0 < h_dec - 6 and 6 <= x0 < w_dec - 6):
                    continue
                valid_inside += 1
                ap = np.hypot(yy - y0, xx - x0) <= 6.0
                t_flux = np.array([true_diff[k, :, :, b][ap].sum() for b in range(3)], dtype=np.float64)
                d_flux = np.array([dec_diff[k, :, :, b][ap].sum() for b in range(3)], dtype=np.float64)

                # Total signal survival (L2 norm of band flux vector)
                t_norm = float(np.linalg.norm(t_flux))
                d_proj = float(np.dot(d_flux, t_flux) / max(t_norm, 1e-8))
                flux_ratios_r.append(d_proj / max(t_norm, 1e-8))

                # Color fidelity: cosine similarity between injected 3-band flux vector and decoded 3-band residual
                d_norm = float(np.linalg.norm(d_flux))
                cos_col = float(np.dot(d_flux, t_flux) / max(t_norm * d_norm, 1e-8)) if d_norm > 1e-8 else 0.0
                color_leakage.append(cos_col)

                if snr == 250.0 and len([v for v in vis_examples if v[0] == cls]) == 0:
                    vis_examples.append((cls, y0, x0, orig_crop[k], inj_crop[k], dec_inj[k], dec_diff[k]))

            audit[cls][str(int(snr))] = {
                "n_inside_crop": int(valid_inside),
                "n_total_checked": len(rows),
                "fraction_inside_codec_fov": float(valid_inside / len(rows)),
                "median_flux_survival": float(np.median(flux_ratios_r)) if flux_ratios_r else 0.0,
                "median_color_cosine_fidelity": float(np.median(color_leakage)) if color_leakage else 0.0,
            }

    out_dir = root / "outputs/phase6_hardening"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "aion_codec_audit.json").write_text(json.dumps(audit, indent=2))

    print("\n=== AION-1 Discrete ImageCodec Signal Survival Audit ===")
    for cls in classes:
        for snr in ["40", "100", "250"]:
            a = audit[cls][snr]
            print(
                f"{cls:<26} SNR={snr:>3} | inside_FOV={a['fraction_inside_codec_fov']:5.0%} "
                f"| flux_survival={a['median_flux_survival']:6.2f} | color_cos={a['median_color_cosine_fidelity']:6.3f}"
            )

    if vis_examples:
        fig, axes = plt.subplots(len(vis_examples), 3, figsize=(9.5, 3.1 * len(vis_examples)), dpi=150)
        for r_i, (cls, y0, x0, oc, ic, di, _) in enumerate(vis_examples):
            axes[r_i, 0].imshow(decals_grz_to_rgb(oc), origin="lower")
            axes[r_i, 0].set_ylabel(cls, fontsize=9, fontweight="bold")
            axes[r_i, 1].imshow(decals_grz_to_rgb(ic), origin="lower")
            axes[r_i, 2].imshow(decals_grz_to_rgb(di), origin="lower")
            for c_i in (1, 2):
                axes[r_i, c_i].add_patch(
                    plt.Circle((x0, y0), radius=8, fill=False, edgecolor="yellow", lw=1.0, ls="--")
                )
        for c_i, t in enumerate(["Original (Codec FOV)", "Injected (SNR=250)", "AION Codec Decoded"]):
            axes[0, c_i].set_title(t, fontsize=10, fontweight="bold")
        for ax in axes.ravel():
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(f"AION-1 ImageCodec Bottleneck Check ({h_dec}x{w_dec} Codec FOV)", fontsize=11.5, fontweight="bold")
        plt.tight_layout()
        fig.savefig(out_dir / "aion_codec_reconstruction.png", bbox_inches="tight")
        plt.close(fig)
        print(f"Saved codec visual check to {out_dir / 'aion_codec_reconstruction.png'}")


if __name__ == "__main__":
    main()
