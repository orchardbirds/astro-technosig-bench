"""Phase 1 inspection script: verify local device and inspect real DECaLS cutouts."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from astro_technosig_bench.data import stream_astroclip_samples
from astro_technosig_bench.device import describe_device, get_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect EiffL/AstroCLIP DECaLS cutouts.")
    parser.add_argument("--n-samples", type=int, default=10, help="Number of cutouts to stream.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/phase1_inspect"),
        help="Directory to save quicklook diagnostic plots.",
    )
    args = parser.parse_args()

    device = get_device()
    print(f"Selected device: {describe_device(device)}")
    print(f"Streaming {args.n_samples} samples from EiffL/AstroCLIP...")

    samples = list(stream_astroclip_samples(n_samples=args.n_samples))
    if not samples:
        raise RuntimeError("No samples returned from EiffL/AstroCLIP.")

    first = samples[0]
    print("\nAvailable keys in dataset row:", list(first.keys()))
    for key, val in first.items():
        arr = np.asarray(val)
        if np.issubdtype(arr.dtype, np.number):
            print(
                f"  - {key}: shape={arr.shape}, dtype={arr.dtype}, "
                f"min={arr.min():.4g}, median={np.median(arr):.4g}, max={arr.max():.4g}"
            )
        else:
            print(f"  - {key}: type={type(val).__name__}, value={str(val)[:80]}")

    if "image" in first:
        imgs = np.stack([np.asarray(s["image"], dtype=np.float32) for s in samples])
        print(f"\nStacked images shape: {imgs.shape}")
        p1, p50, p99 = np.percentile(imgs, [1, 50, 99])
        print(f"Pixel percentiles across sample: p1={p1:.4g}, p50={p50:.4g}, p99={p99:.4g}")
        print(
            "Likely scaling check:",
            "linear flux (negative sky noise present)"
            if p1 < 0
            else "non-negative / possibly pre-stretched",
        )


if __name__ == "__main__":
    main()
