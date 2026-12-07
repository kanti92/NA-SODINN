"""
Launch NA-SODINN on SPHERE data (IRDIS H2-H3 or IFS) as SLURM jobs through DAWGZ.

One job is submitted per spectral band. The settings below are those of the F150
reprocessing (Cantero et al. 2026, A&A 714, A259): frames cropped to 190 px, frames
with a Pearson correlation below 0.8 with the median frame discarded, injections with
S/N between 2 and 4, principal components from 2 to 30 in steps of two, batches of 64,
90 % of the samples for training, F1 thresholds from 50 synthetic cubes per annulus and
95 % completeness contrast curves from 20 injections per annulus.

Example:
    python launch_nasodinn.py --dir-cube /path/to/target --save-dir /path/to/results \
        --partition batch --cpus 12 --ram 32GB --time-limit 36:00:00

Add --gpus 1 (and a GPU partition) to train and predict on a GPU, and --backend pytorch to
use the PyTorch trainer instead of the TensorFlow one.
"""

__author__ = "Carles Cantero Mitjans"

import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')  # non-interactive backend, needed on a cluster (no display)
from pathlib import Path
import vip_hci as vip
from dawgz import job, schedule

# Folder of this file, so that the jobs can import the package without installing it
REPO = str(Path(__file__).resolve().parent)

# Pre-processing of the F150 reprocessing
CROP_SIZE = 190        # px, field of view of ~1.2 arcsec in radius
BADFR_DIST = "pearson"
BADFR_THRESHOLD = 0.8



def _find_one(folder, pattern):
    """Return the only file in `folder` that matches `pattern` (glob).
    It fails if there is none or more than one."""
    matches = sorted(folder.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No file matches '{pattern}' in {folder}")
    if len(matches) > 1:
        raise RuntimeError(f"Several files match '{pattern}' in {folder}: {matches}")
    return matches[0]


def load(folder, reverse_angles=False, instrument="IRDIS_H23"):
    """Load and pre-process the SPHERE data (HC-DC products) of one folder."""

    folder = Path(folder)

    if instrument == "IRDIS_H23":
        cube   = vip.fits.open_fits(_find_one(folder, "ird_convert_recenter_dc*-IRD_SCIENCE_REDUCED_MASTER_CUBE-center_im*"), verbose=False)
        psf    = vip.fits.open_fits(_find_one(folder, "ird_convert_recenter_dc*-IRD_SCIENCE_PSF_MASTER_CUBE-median_unsat*"), verbose=False)
        angles = vip.fits.open_fits(_find_one(folder, "ird_convert_recenter_dc*-IRD_SCIENCE_PARA_ROTATION_CUBE-rotnth*"), verbose=False)
 
        if reverse_angles:
            angles = angles * (-1)

        cube_H2 = cube[0]
        cube_H3 = cube[1]

        if len(psf.shape)==4:
            psf_H2 = psf[:, 0, :, :].mean(axis=0)
            psf_H3 = psf[:, 1, :, :].mean(axis=0)
        if len(psf.shape)==3:
            psf_H2 = psf[0]
            psf_H3 = psf[1]

        psfn_H2, flux_H2, fwhm_H2 = vip.fm.normalize_psf(psf_H2, size=17, full_output=True, verbose=False)
        psfn_H3, flux_H3, fwhm_H3 = vip.fm.normalize_psf(psf_H3, size=17, full_output=True, verbose=False)

        pxscale = vip.config.VLT_SPHERE_IRDIS["plsc"]

        # Discard bad frames in H2
        idx_good_H2, _ = vip.preproc.cube_detect_badfr_correlation(
            cube_H2,
            frame_ref=np.median(cube_H2, axis=0),
            plot=False,
            threshold=BADFR_THRESHOLD,
            dist=BADFR_DIST,
            verbose=False,
        )
        cube_H2   = cube_H2[idx_good_H2]
        angles_H2 = angles[idx_good_H2]

        # Discard bad frames in H3
        idx_good_H3, _ = vip.preproc.cube_detect_badfr_correlation(
            cube_H3,
            frame_ref=np.median(cube_H3, axis=0),
            plot=False,
            threshold=BADFR_THRESHOLD,
            dist=BADFR_DIST,
            verbose=False,
        )
        cube_H3   = cube_H3[idx_good_H3]
        angles_H3 = angles[idx_good_H3]

        cube_H2 = vip.preproc.cube_crop_frames(cube_H2, size=CROP_SIZE, verbose=False)
        cube_H3 = vip.preproc.cube_crop_frames(cube_H3, size=CROP_SIZE, verbose=False)

        data_H2 = (cube_H2, angles_H2, psf_H2, psfn_H2, fwhm_H2)
        data_H3 = (cube_H3, angles_H3, psf_H3, psfn_H3, fwhm_H3)

        return data_H2, data_H3, pxscale
    
    if instrument == "IFS":
        cubes    = vip.fits.open_fits(_find_one(folder, "ifs_convert_dc*-IFS_SCIENCE_REDUCED_SPECTRAL_MASTER_CUBE-center_im*"), verbose=False)
        psfs     = vip.fits.open_fits(_find_one(folder, "ifs_convert_dc*-IFS_SCIENCE_PSF_MASTER_CUBE-median_unsat*"), verbose=False)
        spectras = vip.fits.open_fits(_find_one(folder, "ifs_convert_dc*-IFS_SCIENCE_LAMBDA_INFO-lam*"), verbose=False)
        angles   = vip.fits.open_fits(_find_one(folder, "ifs_convert_dc*-IFS_SCIENCE_PARA_ROTATION_CUBE-rotnth*"), verbose=False)
        pxscale  = vip.config.VLT_SPHERE_IFS["plsc"]

        cubes_final_list = []
        psfs_final_list = []
        psfsn_final_list = []
        angles_final_list = []
        fwhm_list = []
        for i in range(cubes.shape[0]):
            cube = cubes[i]
            psf = psfs[i]

            # There are  2 realizations of the PSF per band, so we take the mean of them
            if len(psf.shape)==4:
                psf_final = psf[:, 0, :, :].mean(axis=0)
            if len(psf.shape)==3:
                psf_final = psf[:, :, :].mean(axis=0)

            psfn, flux, fwhm = vip.fm.normalize_psf(psf_final, size=17, full_output=True, verbose = False)

            idx_good, _ = vip.preproc.cube_detect_badfr_correlation(
                            cube,
                            frame_ref=np.median(cube, axis=0),
                            plot=False,
                            threshold=BADFR_THRESHOLD,
                            dist=BADFR_DIST,
                            verbose=False,
                        )
            cube_final = cube[idx_good]
            angles_final = angles[idx_good]

            cube_final = vip.preproc.cube_crop_frames(cube_final, size=CROP_SIZE, verbose=False)

            cubes_final_list.append(cube_final)
            psfs_final_list.append(psf_final)
            psfsn_final_list.append(psfn)
            angles_final_list.append(angles_final)
            fwhm_list.append(fwhm)

        return cubes_final_list, angles_final_list, psfs_final_list, psfsn_final_list, fwhm_list, spectras, pxscale



def build_nasodinn_job(cube, angles, psfn, pxscale, psf, fwhm, foldername, args):
    """
    Build and return a DAWGZ job that runs NA-SODINN on SLURM.
    The job is defined inside this function so that its arguments are captured
    in the closure, which is what DAWGZ serializes.
    """

    # Resources of the job. The GPU, if requested, is used by the deep learning backend for 
    # the training and the inference; everything else runs on the CPUs.
    resources = dict(cpus=args.cpus, ram=args.ram, time=args.time_limit, partition=args.partition)
    if args.gpus > 0:
        resources["gpus"] = args.gpus

    @job(
        output="%x-%j.out",
        error="%x-%j.err",
        name=f"nasodinn_{foldername.split('/')[-1]}",
        **resources,
    )
    def slurm_job():
        import sys
        sys.path.insert(0, REPO)
        import matplotlib
        matplotlib.use('Agg')
        from nasodinn import nasodinn

        ns = nasodinn(
            cube, angles, psfn, pxscale,
            psf=psf,
            patch_size=2,
            pc_range=[2, 32, 2],     # k = 2, 4, ..., 30 (15 levels)
            snr_range=[2, 4],        # S/N of the injections, measured with k = pceval
            pceval=1,
            nseq_ann=5000,
            ninj=400,
            train_size=0.9,
            batch_size=64,
            max_epochs=20,
            patience=3,
            mindelta=0.001,
            lrate=0.003,
            maxvar=0.90,
            nfr_seq=12,
            da_rot_rate=0.3,
            da_avg_rate=0.5,
            da_shf_rate=0.2,
            niter=100,
            minsep=3,
            add_snr=True,
            min_aper_rollann=100,
            alpha=0.01,
            thr_range=(0.005, 1, 0.001),
            thr_ninj_ann=50,         # synthetic cubes per annulus, two injections each
            foldername=foldername,
            fwhm=fwhm,
            thr_cc=0.85,
            save_gif=False,
            eval_mode='pca',
            completeness=0.95,
            n_fc=20,
            estimate_contrast=args.contrast,
            npix_eval=1,
            max_npeaks=4,
            apply_threshold=True,
            imlib='opencv',
            interpolation='lanczos4',
            svd_mode='lapack',
            filename='Unknown',
            targetname='Unknown',
            filter='Unknown',
            instrument='Sphere',
            obsdate='Unknown',
            backend=args.backend,
            seed=0,
            verbose=True,
            nproc=args.cpus,  # all the CPUs requested for the job
        )
        ns.run()

    return slurm_job


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Launch NA-SODINN on SLURM through DAWGZ.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dir-cube",       type=str, required=True,            help="Folder with the input FITS files")
    parser.add_argument("--save-dir",       type=str, required=True,            help="Root folder for the results")
    parser.add_argument("--instrument",     type=str, default="IRDIS_H23",
                        choices=["IRDIS_H23", "IFS"],                           help="SPHERE instrument (default: IRDIS_H23)")
    parser.add_argument("--account",        type=str, default=None,             help="SLURM account")
    parser.add_argument("--partition",      type=str, default=None,             help="SLURM partition")
    parser.add_argument("--cpus",           type=int, default=12,               help="CPUs per job")
    parser.add_argument("--gpus",           type=int, default=0,                help="GPUs per job (0 = CPU only)")
    parser.add_argument("--backend",        type=str, default="tensorflow",
                        choices=["tensorflow", "pytorch"],                      help="Deep learning library for the model (default: tensorflow)")
    parser.add_argument("--ram",            type=str, default="32GB",           help="RAM per job (e.g. '32GB')")
    parser.add_argument("--time-limit",     type=str, default="36:00:00",       help="Time limit per job")
    parser.add_argument("--reverse-angles", action="store_true", default=False, help="Reverse the sign of the parallactic angles")
    parser.add_argument("--no-contrast",    dest="contrast", action="store_false",
                        help="Skip the 95%% completeness contrast curve (the slowest step)")
    args = parser.parse_args()

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    jobs = {}

    # ------------------------------------------------------------------ IRDIS
    if args.instrument == "IRDIS_H23":
        print("Loading IRDIS_H23 data...", flush=True)
        data_H2, data_H3, pxscale = load(
            args.dir_cube, reverse_angles=args.reverse_angles, instrument="IRDIS_H23"
        )
        cube_H2, angles_H2, psf_H2, psfn_H2, fwhm_H2 = data_H2
        cube_H3, angles_H3, psf_H3, psfn_H3, fwhm_H3 = data_H3

        jobs["nasodinn_H2"] = build_nasodinn_job(
            cube_H2, angles_H2, psfn_H2, pxscale, psf_H2, fwhm_H2,
            str(save_dir / "nasodinn_H2"), args,
        )
        jobs["nasodinn_H3"] = build_nasodinn_job(
            cube_H3, angles_H3, psfn_H3, pxscale, psf_H3, fwhm_H3,
            str(save_dir / "nasodinn_H3"), args,
        )

    # -------------------------------------------------------------------- IFS
    elif args.instrument == "IFS":
        print("Loading IFS data...", flush=True)
        cubes_list, angles_list, psfs_list, psfsn_list, fwhm_list, spectras, pxscale = load(
            args.dir_cube, reverse_angles=args.reverse_angles, instrument="IFS"
        )

        n_channels = len(cubes_list)
        print(f"  → {n_channels} spectral channels found.", flush=True)

        for ch in range(n_channels):
            lam_um     = float(spectras[ch])
            job_name   = f"nasodinn_IFS_ch{ch:02d}"
            foldername = str(save_dir / f"nasodinn_IFS_ch{ch:02d}_lam{lam_um:.4f}um")

            jobs[job_name] = build_nasodinn_job(
                cubes_list[ch], angles_list[ch], psfsn_list[ch], pxscale,
                psfs_list[ch], fwhm_list[ch], foldername, args,
            )

    # --------------------------------------------------------- Submit to SLURM
    print(f"Submitting {len(jobs)} jobs to SLURM...", flush=True)
    for job_name, slurm_job in jobs.items():
        print(f"  → {job_name}", flush=True)
        schedule(
            slurm_job,
            account=args.account,
            name=job_name,
            backend="slurm",
            export="ALL",
        )

    print(f"All jobs submitted ({len(jobs)} in total).", flush=True)