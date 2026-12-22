"""Unified device selection helper for Apple Silicon (MPS), NVIDIA CUDA, and CPU."""

from __future__ import annotations

import os

import torch


def get_device(preferred: str | None = None) -> torch.device:
    """Return the best available torch.device and enable MPS fallback on macOS."""
    if preferred:
        return torch.device(preferred)

    if torch.cuda.is_available():
        return torch.device("cuda")

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        return torch.device("mps")

    return torch.device("cpu")


def describe_device(device: torch.device) -> str:
    """Return a concise human-readable description of the selected compute device."""
    if device.type == "cuda":
        idx = device.index or 0
        name = torch.cuda.get_device_name(idx)
        mem_gb = torch.cuda.get_device_properties(idx).total_memory / (1024**3)
        return f"CUDA ({name}, {mem_gb:.1f} GB VRAM)"
    if device.type == "mps":
        return "Apple Silicon MPS (PYTORCH_ENABLE_MPS_FALLBACK=1)"
    return "CPU"
