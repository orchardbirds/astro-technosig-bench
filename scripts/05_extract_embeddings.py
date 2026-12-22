"""Phase 3b: Extract and cache frozen embeddings for a model on the pilot benchmark dataset."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from astro_technosig_bench.device import describe_device, get_device
from astro_technosig_bench.models import build_embedder


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frozen embeddings for benchmark cutouts.")
    parser.add_argument("--model", type=str, required=True, help="Model name from registry.")
    parser.add_argument("--pilot-npz", type=Path, default=Path("data/pilot_decals_2000.npz"))
    parser.add_argument("--bench-npz", type=Path, default=Path("data/benchmark_pilot_v1.npz"))
    parser.add_argument("--out-dir", type=Path, default=Path("embeddings"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default=None, help="Override device (mps/cuda/cpu).")
    args = parser.parse_args()

    device = get_device(args.device)
    print(f"Model: {args.model} | Device: {describe_device(device)} | Batch size: {args.batch_size}")

    t0 = time.perf_counter()
    embedder = build_embedder(args.model, device=device)
    print(f"Loaded {embedder.name} ({embedder.family}) in {time.perf_counter() - t0:.1f}s")

    real_imgs = np.load(args.pilot_npz)["images"]
    inj_imgs = np.load(args.bench_npz)["injected_images"]

    t1 = time.perf_counter()
    real_emb = embedder.embed_all(real_imgs, batch_size=args.batch_size, desc=f"{args.model} [real]")
    inj_emb = embedder.embed_all(inj_imgs, batch_size=args.batch_size, desc=f"{args.model} [injected]")
    elapsed = time.perf_counter() - t1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"{args.model}.npz"
    np.savez(
        out_path,
        real_embeddings=real_emb,
        injected_embeddings=inj_emb,
        model_name=args.model,
        model_family=embedder.family,
    )
    print(
        f"Saved {out_path} | real={real_emb.shape}, injected={inj_emb.shape} | "
        f"inference time={elapsed:.1f}s ({(len(real_imgs) + len(inj_imgs)) / elapsed:.1f} img/s)"
    )


if __name__ == "__main__":
    main()
