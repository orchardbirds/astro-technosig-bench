"""Streaming data utilities for loading DECaLS cutouts from EiffL/AstroCLIP."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from datasets import load_dataset


def stream_astroclip_samples(
    n_samples: int = 20,
    split: str = "train",
    hf_repo: str = "EiffL/AstroCLIP",
) -> Iterator[dict[str, Any]]:
    """Yield up to `n_samples` examples from the Hugging Face AstroCLIP dataset."""
    ds = load_dataset(hf_repo, split=split, streaming=True)
    for idx, example in enumerate(ds):
        if idx >= n_samples:
            break
        yield example
