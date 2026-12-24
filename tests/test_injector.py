"""Unit tests for the physics-clean synthetic injector."""

from __future__ import annotations

import numpy as np
import pytest

from astro_technosig_bench.injector import (
    estimate_cutout_sky_sigma,
    flux_for_matched_filter_snr,
    inject_anomaly,
    render_moffat_psf,
)


def _blank_noisy_cutout(seed: int = 0, sigma: float = 0.005) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, sigma, size=(152, 152, 3)).astype(np.float32)


def test_moffat_psf_normalized_and_centered() -> None:
    psf = render_moffat_psf((65, 65), y0=32.0, x0=32.0, fwhm_px=4.5)
    assert np.isclose(psf.sum(), 1.0, atol=1e-4)
    assert np.unravel_index(np.argmax(psf), psf.shape) == (32, 32)


def test_matched_filter_snr_accuracy() -> None:
    sigma = 0.005
    psf = render_moffat_psf((152, 152), y0=76.0, x0=76.0, fwhm_px=4.4)
    target_snr = 20.0
    flux = flux_for_matched_filter_snr(target_snr, psf, sigma)
    # Matched-filter SNR on noiseless signal should match target_snr exactly
    measured_snr = float(np.sum((flux * psf) * psf) / (sigma * np.sqrt(np.sum(psf**2))))
    assert np.isclose(measured_snr, target_snr, rtol=1e-4)


def test_monochromatic_r_flash_only_modifies_r_band() -> None:
    base = _blank_noisy_cutout(seed=1)
    inj, meta = inject_anomaly(
        base,
        injection_class="monochromatic_r_flash",
        target_snr=30.0,
        radial_offset_px=25.0,
        effective_gain=0.0,  # noiseless signal check
        rng=np.random.default_rng(42),
    )
    diff = inj - base
    assert np.allclose(diff[:, :, 0], 0.0)
    assert np.allclose(diff[:, :, 2], 0.0)
    assert diff[:, :, 1].sum() > 0
    assert meta.band_fluxes[0] == 0.0 and meta.band_fluxes[2] == 0.0 and meta.band_fluxes[1] > 0


def test_impossible_color_gz_has_zero_r_band() -> None:
    base = _blank_noisy_cutout(seed=2)
    inj, meta = inject_anomaly(
        base,
        injection_class="impossible_color_gz",
        target_snr=30.0,
        radial_offset_px=25.0,
        effective_gain=0.0,
        rng=np.random.default_rng(42),
    )
    diff = inj - base
    assert diff[:, :, 0].sum() > 0
    assert np.allclose(diff[:, :, 1], 0.0)
    assert diff[:, :, 2].sum() > 0
    assert meta.band_fluxes[1] == 0.0


@pytest.mark.parametrize(
    "cls",
    [
        "null_star",
        "monochromatic_r_flash",
        "monochromatic_g_flash",
        "monochromatic_z_flash",
        "cosmic_ray_r_hit",
        "impossible_color_gz",
        "offcenter_geometric_triad",
    ],
)
def test_all_injection_classes_preserve_shape_and_finite(cls: str) -> None:
    base = _blank_noisy_cutout(seed=3)
    sig = estimate_cutout_sky_sigma(base)
    inj, meta = inject_anomaly(
        base,
        injection_class=cls,  # type: ignore[arg-type]
        target_snr=15.0,
        radial_offset_px=30.0,
        sky_sigmas=sig,
        rng=np.random.default_rng(7),
    )
    assert inj.shape == base.shape
    assert inj.dtype == np.float32
    assert np.all(np.isfinite(inj))
    assert meta.injection_class == cls


def test_cosmic_ray_is_single_pixel_r_hit() -> None:
    base = _blank_noisy_cutout(seed=4)
    inj, meta = inject_anomaly(
        base,
        injection_class="cosmic_ray_r_hit",
        target_snr=40.0,
        radial_offset_px=30.0,
        effective_gain=0.0,
        rng=np.random.default_rng(11),
    )
    diff = inj - base
    assert np.allclose(diff[:, :, 0], 0.0)
    assert np.allclose(diff[:, :, 2], 0.0)
    assert int(np.count_nonzero(np.abs(diff[:, :, 1]) > 1e-7)) == 1
    assert meta.band_fluxes[1] > 0
