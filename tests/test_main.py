#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

import pytest

from nasodinn import nasodinn


def test_constructor_accepts_valid_inputs(cube, psf):
    frames, pa = cube
    ns = nasodinn(frames, pa, psf, 0.01225, pc_range=[1, 6, 1], snr_range=[2, 4], seed=0)
    assert ns.fwhm == 4
    assert ns.patch_size == 8           # patch_size = 2 FWHM
    assert ns.backend == "tensorflow"
    assert ns.pc_range == [1, 6, 1]


@pytest.mark.parametrize("backend", ["tensorflow", "pytorch"])
def test_constructor_backends(cube, psf, backend):
    pytest.importorskip("torch" if backend == "pytorch" else "tensorflow")
    frames, pa = cube
    ns = nasodinn(frames, pa, psf, 0.01225, backend=backend, seed=0)
    assert ns.backend == backend


def test_constructor_rejects_bad_inputs(cube, psf):
    frames, pa = cube
    with pytest.raises(ValueError):
        nasodinn(frames, pa, psf, 0.01225, backend="jax")
    with pytest.raises(ValueError):
        nasodinn(frames[0], pa, psf, 0.01225)                # cube must be 3D
    with pytest.raises(ValueError):
        nasodinn(frames, pa, psf, 0.01225, pc_range=[6, 1, 1])  # first PC must be smaller
    with pytest.raises(ValueError):
        nasodinn(frames, pa, psf, 0.01225, snr_range=[4, 2])
    with pytest.raises(ValueError):
        nasodinn(frames, pa, psf, 0.01225, estimate_contrast=True)   # needs psf
    with pytest.raises(ValueError):
        nasodinn(frames, pa, psf, 0.01225, da_rot_rate=0.5, da_avg_rate=0.5, da_shf_rate=0.5)
