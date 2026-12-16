"""
Runs NA-SODINN on the EIDC sph2 sequence (SPHERE/IRDIS, no companion injected by the challenge),
cropped to a small field for speed, with three fake planets injected at known positions, and
keeps everything the README figures need:

- the cube that was processed (cropped + planets), angles, PSF, pixel scale, planet positions,
- the PCA-pmap, the rejection rates and the noise regimes estimated by NA-SODINN,
- a subset of the C+ / C- training samples of every regime,
- the weights after every training epoch (PyTorch backend) and the training history,
- the inference samples of every annulus (patch sequences, S/N curves, pixel coordinates),
- the confidence map, the F1 curves, the thresholds and the binary detection map.

The sequence is public (the first phase of the Exoplanet Imaging Data Challenge, folder
``without_injections``). The run takes about 80 minutes on a laptop CPU.

    python docs/make_readme_cache.py --eidc EIDC_FOLDER --out cache_sph2.pt

Output: the NA-SODINN folder run_sph2/ next to the cache, and the cache itself, read by
make_readme_figures.py (--cache) for Figures 4, 5 and 6.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import vip_hci as vip

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from nasodinn import nasodinn                      # noqa: E402
from nasodinn import trainer_torch, predictor      # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--eidc', required=True, help='folder with the sphere_irdis_*_2.fits files of the challenge')
ap.add_argument('--out', default='cache_sph2.pt')
args = ap.parse_args()
EIDC = args.eidc
HERE = os.path.dirname(os.path.abspath(args.out))
CROP = 80                                   # px, field of about 9 lambda/D
PLANETS = [(3, 45), (5, 165), (7, 285)]     # (separation lambda/D, angle deg) of the fake planets
TARGET_SNR = 6.0                            # S/N of each planet in annular PCA with k = 5

# --- hooks ---------------------------------------------------------------------------------
SNAPSHOTS = []          # weights after each training epoch of the current regime
_run_epoch = trainer_torch.train.run_epoch


def run_epoch(self, x, s, y, optimizer=None, scheduler=None):
    out = _run_epoch(self, x, s, y, optimizer, scheduler)
    if optimizer is not None:
        SNAPSHOTS.append({k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()})
    return out


trainer_torch.train.run_epoch = run_epoch

INFERENCE = {}          # sep [px] -> samples of the annulus (only the real cube, not the synthetic ones)
_c_inf = predictor.predict.c_inference_ann


def c_inference_ann(self, cube, sep=2, reverse_pa=False):
    mlar, snr = _c_inf(self, cube, sep, reverse_pa)
    if cube is self.cube and not reverse_pa and sep not in INFERENCE:
        INFERENCE[sep] = dict(mlar=mlar.astype(np.float32), snr=np.asarray(snr, np.float32),
                              x=self.x_inf.copy(), y=self.y_inf.copy())
    return mlar, snr


predictor.predict.c_inference_ann = c_inference_ann

# --- data ----------------------------------------------------------------------------------
def fits(name):
    return vip.fits.open_fits(os.path.join(EIDC, name), verbose=False)


cube = vip.preproc.cube_crop_frames(fits('sphere_irdis_cube_2.fits'), CROP, verbose=False, force=True)
angles = fits('sphere_irdis_pa_2.fits')
psf = fits('sphere_irdis_psf_2.fits')
pxscale = float(np.ravel(fits('sphere_irdis_pxscale_2.fits'))[0])
psfn, _, fwhm = vip.fm.normalize_psf(psf, size=19, full_output=True, verbose=False)
fwhm = float(fwhm)
cy, cx = vip.var.frame_center(cube[0])
print('cube', cube.shape, 'fwhm {:.3f}'.format(fwhm), flush=True)

# fake planets: for each one, the faintest flux of a geometric grid reaching TARGET_SNR
truth, fluxes = [], []
for sep_fd, theta in PLANETS:
    sep = sep_fd * fwhm
    x, y = cx + sep * np.cos(np.radians(theta)), cy + sep * np.sin(np.radians(theta))
    res0 = vip.psfsub.pca_annular(cube, angles, ncomp=5, fwhm=fwhm, verbose=False)
    std = np.std(res0[np.isfinite(res0) & (res0 != 0)])
    for flux in std * np.geomspace(1, 2000, 41):
        test = vip.fm.cube_inject_companions(cube, psfn, angles, flevel=flux, plsc=pxscale,
                                             rad_dists=[sep], theta=theta, verbose=False)
        r = vip.psfsub.pca_annulus(test, angles, 5, annulus_width=3 * fwhm, r_guess=sep)
        if vip.metrics.snr(r, (x, y), fwhm, exclude_negative_lobes=False) >= TARGET_SNR:
            break
    truth.append((float(x), float(y)))
    fluxes.append(float(flux))
    print('planet at {} lambda/D, flux {:.1f}'.format(sep_fd, flux), flush=True)
for (sep_fd, theta), flux in zip(PLANETS, fluxes):
    cube = vip.fm.cube_inject_companions(cube, psfn, angles, flevel=flux, plsc=pxscale,
                                         rad_dists=[sep_fd * fwhm], theta=theta, verbose=False)
cube = cube.astype(np.float32)

ns = nasodinn(cube, angles, psfn, pxscale, psf=psf, fwhm=fwhm,
              pc_range=[1, 17, 1], snr_range=[3, 6],
              nseq_ann=1000, train_size=0.8, batch_size=64, max_epochs=30, patience=30,
              thr_range=(0.01, 0.99, 0.01), thr_ninj_ann=20, apply_threshold=True,
              foldername=os.path.join(HERE, 'run_sph2'), backend='pytorch',
              seed=0, verbose=True, nproc=10)

t0 = time.time()
os.makedirs(ns.foldername, exist_ok=True)
for sub in ('Regimes', 'Injection_fluxes', 'Models', 'Detection_map'):
    os.makedirs(os.path.join(ns.foldername, sub), exist_ok=True)

ns.estimate_noise_regimes()
est = ns.estimate
regimes = [list(map(int, r)) for r in est.regimes]
print('regimes:', regimes, flush=True)

out = dict(cube=cube, angles=np.asarray(angles), psfn=psfn, pxscale=pxscale, fwhm=fwhm,
           truth=truth, planets=PLANETS, fluxes=fluxes,
           pmap=np.asarray(est.m[-1]), percent=np.asarray(est.percent),
           labels=list(est.rolling_annulus_labels), minsep=int(est.minsep), alpha=float(est.alpha),
           spk=[list(map(int, r)) for r in est.spk_regimes if r],
           regimes=regimes, per_regime=[])
detmap = np.zeros_like(cube[0])
thrmap = np.zeros_like(cube[0])
for regime in regimes:
    ns.regime = regime
    SNAPSHOTS.clear()
    ns.generate_training(debug=False)
    g = ns.generate
    k = 48
    samples = dict(cp=g.mlar_cp_train[:k].astype(np.float32), cm=g.mlar_cm_train[:k].astype(np.float32),
                   snr_cp=np.asarray(g.snr_cp_train[:k], np.float32),
                   snr_cm=np.asarray(g.snr_cm_train[:k], np.float32),
                   n_train=(len(g.mlar_cp_train), len(g.mlar_cm_train)),
                   n_valid=(len(g.mlar_cp_valid), len(g.mlar_cm_valid)),
                   franges=g.franges_regimes)
    ns.train_model()
    ns.predict_detmap()
    p = ns.predict
    detmap += p.detmap
    thrmap += p.thrmap_f1
    out['per_regime'].append(dict(
        regime=list(map(int, regime)), samples=samples, hist=ns.train.hist,
        snapshots=list(SNAPSHOTS), npcs=int(ns.train.npcs), patch=int(ns.patch_size),
        f1_curves=[np.asarray(c) for c in p.f1_curves], thresholds=list(p.optimal_threshold_list),
        list_thr=np.asarray(p.list_thr), detmap=p.detmap.copy(), thrmap=p.thrmap_f1.copy()))
    out['inference'] = INFERENCE
    out['detmap'] = detmap
    out['thrmap'] = thrmap
    torch.save(out, args.out)     # saved after every regime
    print('regime {} done, {:.1f} min'.format(regime, (time.time() - t0) / 60), flush=True)

print('total {:.1f} min'.format((time.time() - t0) / 60))
