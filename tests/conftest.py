#! /usr/bin/env python

"""
    Shared fixtures: a small synthetic ADI cube with its Gaussian PSF, and synthetic
    patch sequences for the trainers. Everything is random with a fixed seed, so the
    tests are fast and reproducible and do not need any data file.
"""

__author__ = "Carles Cantero Mitjans"


import numpy as np
import pytest


@pytest.fixture(scope="session")
def psf():
    # Normalized Gaussian PSF of FWHM 4 px on a 21 x 21 grid
    size, fwhm = 21, 4.0
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    y, x = np.mgrid[:size, :size] - size // 2
    psf = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    return (psf / psf.max()).astype("float32")


@pytest.fixture(scope="session")
def cube(psf):
    # 24 frames of 60 x 60 px: a bright star (the PSF) plus speckle-like noise that is
    # correlated between frames, and a set of parallactic angles with 40 deg of rotation
    rng = np.random.default_rng(0)
    nfr, size = 24, 60
    frames = np.zeros((nfr, size, size), dtype="float32")
    c = size // 2
    h = psf.shape[0] // 2
    static = rng.normal(0, 1, (size, size)).astype("float32")
    for i in range(nfr):
        frames[i] = 50 * static + rng.normal(0, 1, (size, size))
        frames[i, c - h:c + h + 1, c - h:c + h + 1] += 1000 * psf
    pa = np.linspace(-20, 20, nfr).astype("float64")
    return frames, pa


@pytest.fixture(scope="session")
def sequences():
    # Synthetic C+ and C- patch sequences (npcs = 8, patch = 8 px) with their S/N curves.
    # The C+ samples carry a bump at the centre so that the models have something to learn.
    rng = np.random.default_rng(1)
    npcs, psize = 8, 8

    def make(n, planet):
        mlar = (rng.normal(0, 0.3, (n, npcs, psize, psize))).astype("float32")
        snr = rng.normal(0, 1, (n, npcs)).astype("float32")
        if planet:
            mlar[:, :, 3:5, 3:5] += 1.0
            snr += 2.0
        return mlar, snr

    cp_t, s_cp_t = make(120, True)
    cm_t, s_cm_t = make(120, False)
    cp_v, s_cp_v = make(40, True)
    cm_v, s_cm_v = make(40, False)
    return dict(mlar_cp_train=cp_t, snr_cp_train=s_cp_t, mlar_cm_train=cm_t, snr_cm_train=s_cm_t,
                mlar_cp_valid=cp_v, snr_cp_valid=s_cp_v, mlar_cm_valid=cm_v, snr_cm_valid=s_cm_v)
