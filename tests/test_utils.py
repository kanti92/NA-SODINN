#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

import numpy as np
import pytest

from nasodinn.utils import (annulus_samples, compute_fwhm, normalize, patch_fits, 
                            residual_cube)


def test_compute_fwhm_of_gaussian(psf):
    # The fit of the synthetic PSF must give its FWHM (4 px), rounded up
    assert compute_fwhm(psf) == 4


def test_normalize_slice_range():
    rng = np.random.default_rng(0)
    arr = rng.normal(0, 5, (6, 4, 5, 5)).astype("float32")
    out = normalize(arr, mode="slice")
    assert out.shape == arr.shape
    assert np.allclose(out.min(axis=(2, 3)), 0)
    assert np.allclose(out.max(axis=(2, 3)), 1)
    # The input is not modified
    assert not np.allclose(arr.min(), 0)


def test_normalize_constant_slice_is_zero():
    arr = np.ones((2, 3, 4, 4), dtype="float32")
    out = normalize(arr, mode="slice")
    assert np.all(out == 0)


def test_normalize_sample_mode_and_bad_mode():
    rng = np.random.default_rng(0)
    arr = rng.normal(0, 5, (3, 4, 5, 5)).astype("float32")
    out = normalize(arr, mode="sample")
    assert np.allclose(out.max(axis=(1, 2, 3)), 1)
    with pytest.raises(RuntimeError):
        normalize(arr, mode="other")


def test_patch_fits_borders():
    x = np.array([0, 2, 10, 17, 18])
    y = np.array([10, 10, 10, 10, 10])
    fits = patch_fits(x, y, psize=4, frame_shape=(20, 20))
    assert fits.tolist() == [False, True, True, True, False]


def test_residual_cube_and_annulus_samples(cube):
    frames, pa = cube
    fwhm, sep, pclist, psize = 4, 12, [1, 2, 3, 4], 8
    res = residual_cube(frames, pa, fwhm, sep, pclist, nproc=1)
    assert res.shape == (len(pclist), frames.shape[1], frames.shape[2])
    assert np.isfinite(res).all()

    # Pixels of the annulus whose patch fits inside the frame
    c = frames.shape[1] // 2
    ang = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    x = np.round(c + sep * np.cos(ang)).astype(int)
    y = np.round(c + sep * np.sin(ang)).astype(int)

    mlar, snr = annulus_samples(res, fwhm, pclist, psize, x, y, nproc=1)
    assert mlar.shape == (len(x), len(pclist), psize, psize)
    assert snr.shape == (len(x), len(pclist))

    # The parallel chunks give exactly the sequential result
    mlar2, snr2 = annulus_samples(res, fwhm, pclist, psize, x, y, nproc=3)
    assert np.array_equal(mlar, mlar2)
    assert np.array_equal(snr, snr2)
