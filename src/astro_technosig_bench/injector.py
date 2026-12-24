"""Physics-clean synthetic technosignature & null-control injector for linear-flux DECaLS cutouts.

All injections operate strictly in linear sky-subtracted flux units (nanomaggies) BEFORE
any arcsinh display stretch or model-specific normalization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

InjectionClass = Literal[
    "null_star",
    "monochromatic_r_flash",
    "monochromatic_g_flash",
    "monochromatic_z_flash",
    "cosmic_ray_r_hit",
    "impossible_color_gz",
    "offcenter_geometric_triad",
]

# Default DECaLS empirical PSF FWHM in pixels (0.262 arcsec/px, ~1.2" seeing)
DEFAULT_PSF_FWHM_PX = (4.8, 4.4, 4.2)  # (g, r, z)
DEFAULT_MOFFAT_BETA = 3.0
# Effective gain (electrons / nanomaggie) for DECaLS coadds (~4m DECam, ZP=22.5, ~3 exposures)
DEFAULT_EFFECTIVE_GAIN = 600.0

# Representative normal stellar flux ratios (g, r, z) normalized to r=1.0
DEFAULT_STELLAR_LOCUS = np.array(
    [
        [0.45, 1.0, 1.35],
        [0.60, 1.0, 1.15],
        [0.75, 1.0, 0.95],
        [0.95, 1.0, 0.80],
        [0.30, 1.0, 1.65],
    ],
    dtype=np.float32,
)


@dataclass(frozen=True)
class InjectionMetadata:
    """Metadata describing a single synthetic injection applied to a cutout."""

    injection_class: InjectionClass
    target_snr: float
    radial_offset_px: float
    center_yx: tuple[float, float]
    band_fluxes: tuple[float, float, float]
    psf_fwhm_px: tuple[float, float, float]


def estimate_cutout_sky_sigma(image: np.ndarray, border: int = 16) -> np.ndarray:
    """Robust per-band sky sigma (MAD) measured from the cutout's outer border pixels."""
    h, w, c = image.shape
    mask = np.zeros((h, w), dtype=bool)
    mask[:border, :] = True
    mask[-border:, :] = True
    mask[:, :border] = True
    mask[:, -border:] = True

    sigmas = np.empty(c, dtype=np.float32)
    for b in range(c):
        vals = image[:, :, b][mask]
        med = np.median(vals)
        mad = np.median(np.abs(vals - med))
        sigmas[b] = max(1.4826 * mad, 1e-6)
    return sigmas


def render_moffat_psf(
    shape: tuple[int, int],
    y0: float,
    x0: float,
    fwhm_px: float,
    beta: float = DEFAULT_MOFFAT_BETA,
    oversample: int = 3,
) -> np.ndarray:
    """Render a sub-pixel-accurate, unit-sum 2D Moffat PSF on a grid of `shape` (H, W).

    Moffat profile: I(r) = (1 + (r / alpha)^2)^(-beta),
    where alpha = FWHM / (2 * sqrt(2^(1/beta) - 1)).
    """
    h, w = shape
    alpha = fwhm_px / (2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0))

    # Sub-pixel oversampling prevents aliasing artifacts on compact sources
    sub_offsets = (np.arange(oversample, dtype=np.float64) + 0.5) / oversample - 0.5
    yy = np.arange(h, dtype=np.float64)[:, None] - y0
    xx = np.arange(w, dtype=np.float64)[None, :] - x0

    psf = np.zeros((h, w), dtype=np.float64)
    for dy in sub_offsets:
        y2 = (yy + dy) ** 2
        for dx in sub_offsets:
            r2 = y2 + (xx + dx) ** 2
            psf += (1.0 + r2 / (alpha * alpha)) ** (-beta)

    psf /= oversample * oversample
    total = psf.sum()
    if total > 0:
        psf /= total
    return psf.astype(np.float32)


def flux_for_matched_filter_snr(
    target_snr: float,
    psf: np.ndarray,
    sky_sigma: float,
) -> float:
    """Compute total integrated flux F needed to achieve exact matched-filter SNR."""
    norm = float(np.sqrt(np.sum(psf.astype(np.float64) ** 2)))
    if norm <= 0:
        raise ValueError("PSF norm must be positive.")
    return float(target_snr * sky_sigma / norm)


def add_poisson_shot_noise(
    signal: np.ndarray,
    rng: np.random.Generator,
    effective_gain: float = DEFAULT_EFFECTIVE_GAIN,
) -> np.ndarray:
    """Add realistic photon shot noise to a positive synthetic flux map (in nanomaggies)."""
    if effective_gain <= 0:
        return signal
    pos = np.clip(signal, 0.0, None)
    # Variance of flux F with gain g (e-/nanomaggie) is F / g
    std = np.sqrt(pos / effective_gain)
    return (signal + rng.normal(0.0, std)).astype(np.float32)


def _sample_position(
    shape: tuple[int, int],
    radial_offset_px: float,
    rng: np.random.Generator,
    margin_px: int = 16,
) -> tuple[float, float]:
    h, w = shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    if radial_offset_px <= 0:
        # Small sub-pixel jitter around center
        y0 = cy + rng.uniform(-1.5, 1.5)
        x0 = cx + rng.uniform(-1.5, 1.5)
    else:
        angle = rng.uniform(0.0, 2.0 * np.pi)
        y0 = cy + radial_offset_px * np.sin(angle)
        x0 = cx + radial_offset_px * np.cos(angle)
    y0 = float(np.clip(y0, margin_px, h - 1 - margin_px))
    x0 = float(np.clip(x0, margin_px, w - 1 - margin_px))
    return y0, x0


def inject_anomaly(
    image: np.ndarray,
    injection_class: InjectionClass,
    target_snr: float,
    radial_offset_px: float = 24.0,
    psf_fwhm_px: tuple[float, float, float] = DEFAULT_PSF_FWHM_PX,
    sky_sigmas: np.ndarray | None = None,
    stellar_locus: np.ndarray | None = None,
    effective_gain: float = DEFAULT_EFFECTIVE_GAIN,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, InjectionMetadata]:
    """Inject a physically modeled synthetic source into a linear-flux (H, W, 3) cutout.

    Returns:
        (injected_image_float32, InjectionMetadata)
    """
    if rng is None:
        rng = np.random.default_rng()

    out = np.array(image, dtype=np.float32, copy=True)
    h, w, c = out.shape
    if c != 3:
        raise ValueError(f"Expected 3-band (g, r, z) image, got shape {out.shape}")

    if sky_sigmas is None:
        sky_sigmas = estimate_cutout_sky_sigma(out)

    locus = DEFAULT_STELLAR_LOCUS if stellar_locus is None else np.asarray(stellar_locus, dtype=np.float32)

    y0, x0 = _sample_position((h, w), radial_offset_px, rng)
    synthetic = np.zeros_like(out)

    if injection_class == "null_star":
        # Normal star drawn from the empirical (g, r, z) locus; total multi-band SNR = target_snr
        ratios = locus[rng.integers(0, len(locus))].astype(np.float64)
        psfs = [render_moffat_psf((h, w), y0, x0, psf_fwhm_px[b]) for b in range(3)]
        # Choose scale factor k so combined SNR = sqrt(sum_b SNR_b^2) == target_snr
        unit_snrs = np.array(
            [ratios[b] * np.sqrt(np.sum(psfs[b].astype(np.float64) ** 2)) / sky_sigmas[b] for b in range(3)]
        )
        scale = target_snr / float(np.sqrt(np.sum(unit_snrs**2)))
        fluxes = tuple(float(scale * ratios[b]) for b in range(3))
        for b in range(3):
            synthetic[:, :, b] += fluxes[b] * psfs[b]

    elif injection_class == "monochromatic_r_flash":
        # Narrowband optical laser flash: PSF-matched in r-band only, zero in g and z
        psf_r = render_moffat_psf((h, w), y0, x0, psf_fwhm_px[1])
        flux_r = flux_for_matched_filter_snr(target_snr, psf_r, float(sky_sigmas[1]))
        synthetic[:, :, 1] += flux_r * psf_r
        fluxes = (0.0, flux_r, 0.0)

    elif injection_class == "monochromatic_g_flash":
        # Narrowband optical laser flash in g-band only, zero in r and z
        psf_g = render_moffat_psf((h, w), y0, x0, psf_fwhm_px[0])
        flux_g = flux_for_matched_filter_snr(target_snr, psf_g, float(sky_sigmas[0]))
        synthetic[:, :, 0] += flux_g * psf_g
        fluxes = (flux_g, 0.0, 0.0)

    elif injection_class == "monochromatic_z_flash":
        # Narrowband optical laser flash in z-band only, zero in g and r
        psf_z = render_moffat_psf((h, w), y0, x0, psf_fwhm_px[2])
        flux_z = flux_for_matched_filter_snr(target_snr, psf_z, float(sky_sigmas[2]))
        synthetic[:, :, 2] += flux_z * psf_z
        fluxes = (0.0, 0.0, flux_z)

    elif injection_class == "cosmic_ray_r_hit":
        # Sharp single-pixel detector cosmic ray in r-band (sub-seeing delta hit, zero in g and z)
        # Scaled to exact target_snr under its own 1-pixel matched filter (norm = 1.0)
        iy = int(np.clip(round(y0), 0, h - 1))
        ix = int(np.clip(round(x0), 0, w - 1))
        flux_r = float(target_snr * sky_sigmas[1])
        synthetic[iy, ix, 1] += flux_r
        fluxes = (0.0, flux_r, 0.0)

    elif injection_class == "impossible_color_gz":
        # Non-thermal V-shaped spectrum: equally bright in g and z (combined SNR = target_snr), ZERO in r
        psf_g = render_moffat_psf((h, w), y0, x0, psf_fwhm_px[0])
        psf_z = render_moffat_psf((h, w), y0, x0, psf_fwhm_px[2])
        per_band_snr = target_snr / np.sqrt(2.0)
        flux_g = flux_for_matched_filter_snr(per_band_snr, psf_g, float(sky_sigmas[0]))
        flux_z = flux_for_matched_filter_snr(per_band_snr, psf_z, float(sky_sigmas[2]))
        synthetic[:, :, 0] += flux_g * psf_g
        synthetic[:, :, 2] += flux_z * psf_z
        fluxes = (flux_g, 0.0, flux_z)

    elif injection_class == "offcenter_geometric_triad":
        # Three identical stars forming a crisp equilateral triangle (pure spatial geometry anomaly
        # with completely normal stellar colors!)
        ratios = locus[rng.integers(0, len(locus))].astype(np.float64)
        spacing_px = 2.4 * psf_fwhm_px[1]  # resolved separation (~10.5 px)
        radius = spacing_px / np.sqrt(3.0)
        base_angle = rng.uniform(0.0, 2.0 * np.pi)
        # Ensure triangle vertices stay inside margins
        y0 = float(np.clip(y0, 22, h - 23))
        x0 = float(np.clip(x0, 22, w - 23))

        per_vertex_snr = target_snr / np.sqrt(3.0)
        total_fluxes = np.zeros(3, dtype=np.float64)
        for k in range(3):
            theta = base_angle + k * (2.0 * np.pi / 3.0)
            vy = y0 + radius * np.sin(theta)
            vx = x0 + radius * np.cos(theta)
            psfs = [render_moffat_psf((h, w), vy, vx, psf_fwhm_px[b]) for b in range(3)]
            unit_snrs = np.array(
                [ratios[b] * np.sqrt(np.sum(psfs[b].astype(np.float64) ** 2)) / sky_sigmas[b] for b in range(3)]
            )
            scale = per_vertex_snr / float(np.sqrt(np.sum(unit_snrs**2)))
            for b in range(3):
                fb = scale * ratios[b]
                synthetic[:, :, b] += fb * psfs[b]
                total_fluxes[b] += fb
        fluxes = (float(total_fluxes[0]), float(total_fluxes[1]), float(total_fluxes[2]))

    else:
        raise ValueError(f"Unknown injection class: {injection_class}")

    synthetic_noisy = add_poisson_shot_noise(synthetic, rng=rng, effective_gain=effective_gain)
    out += synthetic_noisy

    meta = InjectionMetadata(
        injection_class=injection_class,
        target_snr=float(target_snr),
        radial_offset_px=float(radial_offset_px),
        center_yx=(y0, x0),
        band_fluxes=fluxes,
        psf_fwhm_px=psf_fwhm_px,
    )
    return out, meta
