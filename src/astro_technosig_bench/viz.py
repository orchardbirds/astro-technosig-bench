"""Visualization utilities for DECaLS multi-band cutouts (Legacy Survey Lupton arcsinh RGB)."""

from __future__ import annotations

import numpy as np


def decals_grz_to_rgb(
    image_grz: np.ndarray,
    scales: tuple[float, float, float] = (6.0, 3.4, 1.8),
    Q: float = 8.0,
    minimum: float = -0.005,
) -> np.ndarray:
    """Convert linear-flux DECaLS (H, W, 3) [g, r, z] cutout to [0, 1] RGB (R=z, G=r, B=g).

    Uses a standard Lupton et al. (2004) arcsinh color-preserving stretch calibrated
    for DECaLS nanomaggie cutouts so both faint outer features and bright cores remain legible.
    """
    g = np.clip(image_grz[:, :, 0] - minimum, 0.0, None) * scales[0]
    r = np.clip(image_grz[:, :, 1] - minimum, 0.0, None) * scales[1]
    z = np.clip(image_grz[:, :, 2] - minimum, 0.0, None) * scales[2]

    rgb = np.stack([z, r, g], axis=-1)
    intensity = np.mean(rgb, axis=-1, keepdims=True)
    # Lupton arcsinh stretch preserving hue ratios
    factor = np.arcsinh(Q * intensity) / np.maximum(Q * intensity, 1e-8)
    out = rgb * factor / np.arcsinh(Q)
    return np.clip(out, 0.0, 1.0).astype(np.float32)
