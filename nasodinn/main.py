#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"
__all__ = ['nasodinn']

import random
import vip_hci as vip
from hciplot import plot_frames
import numpy as np 
from .estimator_regimes import estimate_regimes
from .generator import generate
from .predictor import predict 
from .contrast import contrast_curve
from .thresholder import detection_threshold
from .utils import (compute_fwhm, newfolder, ensure_folders, print_system_info, save_parameters_to_file)
import warnings
warnings.filterwarnings("ignore")


class nasodinn:

    """
        The NA-SODINN algorithm (Cantero et al., 2023) represents a cutting-edge 
        technique for exoplanet imaging, tailored specifically for angular differential 
        imaging. What distinguishes NA-SODINN from other image post-processing methods is 
        its estimation of image noise regimes to execute the detection task through deep 
        learning. This distinctive approach empowers the model to capture robust correlations 
        within the data, thereby facilitating the training of the model to better separate 
        between image noise and the exoplanet signature.

        This module is dedicated to the execution of NA-SODINN. It creates  a folder containing 
        all pertinent results, encompassing the detection map and the analysis of noise regimes.


        Parameters
        ----------
        cube : numpy 3D array
            ADI image sequence. It must be pre-processed (no bad frames, no bad pixels, 
            proper frame alignment,...).
        pa : list of floats
            List of parallactic angles associated with the ADI sequence.
        psfn : numpy 2D array
            Instrumental Point Spread Function (PSF). It must be normalized.
        pxscale : float
            Pixel scale (in arcseconds) of the instrument.
        psf : numpy 2D array
            Non-normalized PSF. Needed for the contrast curve (estimate_contrast=True).
        pc_range : list
            List of three integers defining the PCA space. The first integer is the first 
            principal component (PC), the second integer the last PC (excluded), and the third 
            integer the spacing between PCs. If False, the PCs are chosen from the variance 
            explained in each regime (maxvar, nfr_seq).
        snr_range : list
            List of two integers defining the desired S/N range of injections. 
            Default is S/N=[1,3].
        pceval : integer
            [When eval_mode="pca"] Principal component at which S/N values of injections are 
            computed for flux estimation. Default is pceval=1.
        ninj : integer
            Number of companions to be injected per annulus for flux range estimation. 
            Default is ninj=400.
        niter : integer
            Number of different arrangements of circular apertures in each individual 
            annulus within a rolling annulus. Default is niter=300.
        min_aper_rollann : integer
            Minimum number of independent pixels to be considered to produce the rolling 
            annulus pavement along the PCA processed frame FoV. Default is min_aper_rollann=100.
        alpha : float
            Significance threshold to reject the null hypothesis (data is normally distributed).
        train_size : float
            Rate of generated samples assigned to the training set. The rest will be for 
            the validation set. The split is done before the data augmentation. Default is 0.7.
        max_epochs : integer
            Maximum number of epochs for the training. Default is 15.
        batch_size : integer
            Batch size for training. Default is 120.
        mindelta : float
            Threshold for a significant improvement in the validation accuracy to avoid 
            early stopping. Default is 0.001.
        patience : integer
            Number of epochs with no improvement in the validation accuracy beyond 
            'mindelta' before triggering early stopping. Default is 3.
        lrate : float
            Step size at which the optimizer adjusts model weights during each epoch to 
            minimize the loss function. Default is 0.003.
        nseq_ann : integer
            Number of training samples per individual annulus.
        da_rot_rate : float
            Rate of augmented samples by rotation. It should be between 0 and 1. 
            Default is da_rot_rate=0.3.
        da_avg_rate : float
            Rate of augmented samples by averages. It should be between 0 and 1. 
            Default is da_rot_rate=0.5.
        da_shf_rate : float
            Rate of augmented samples by shifts. It should be between 0 and 1. 
            Default is da_rot_rate=0.2.
        foldername : string
            Folder where results will be saved.
        thr_range : tuple
            (first, last, step) of the grid of thresholds for the F1 analysis.
        thr_ninj_ann : integer
            Number of synthetic cubes per annulus for the F1 analysis.
        apply_threshold : boolean
            If True, the predictor also estimates the F1 thresholds and the binary maps.
        estimate_contrast : boolean
            If True, run() ends with the completeness-based contrast curve (slow).
        backend : string
            Deep learning library for the training and the inference of the ConvLSTM model, 
            'tensorflow' (Keras, trainer_tf.py) or 'pytorch' (trainer_torch.py). Both have 
            the same architecture and training settings. Default is 'tensorflow'.
        seed : integer
            Seed of the random generators (numpy, Python and the deep learning backend), set 
            once at the construction. With the same seed and the same sequence of calls the 
            results are reproducible. Default is None (no seed).
    """

    def __init__(self, cube, pa, psfn, pxscale, psf=None, patch_size=2, pc_range=False, 
                 snr_range=(1,3), pceval=1, nseq_ann=100, ninj=300, train_size=0.7, 
                 batch_size=120, max_epochs=20, patience=3, mindelta=0.001, lrate=0.003, 
                 maxvar=0.95, nfr_seq=12, da_rot_rate = 0.3, da_avg_rate = 0.5, da_shf_rate = 0.2, 
                 niter=200, minsep=2, add_snr=True, min_aper_rollann=100, alpha=0.01, thr_range=(0.05,1,0.01),
                 thr_ninj_ann=20, foldername=False, fwhm=False, thr_cc=0.85, npix_eval=1, save_gif=False, 
                 eval_mode='pca', completeness=0.9, n_fc=20, estimate_contrast=False, max_npeaks=4, apply_threshold=False,
                 imlib='opencv', interpolation='lanczos4', svd_mode='lapack', filename='Unknown',
                 targetname='Unknown', filter='Unknown', instrument='Unknown', obsdate='Unknown', 
                 backend='tensorflow', seed=None, verbose=False, nproc=8):

        # Checking the deep learning backend
        if backend not in ('tensorflow', 'pytorch'):
            raise ValueError("Invalid backend: It must be 'tensorflow' or 'pytorch'")
        else:
            self.backend = backend

        # Seed of the random generators
        self.seed = seed
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            if self.backend == 'tensorflow':
                import tensorflow as tf
                tf.random.set_seed(seed)
            else:
                import torch
                torch.manual_seed(seed)
    

        # Checking ADI cube
        if not isinstance(cube, np.ndarray):
            raise ValueError("Invalid cube: It is not a numpy array")
        elif cube.ndim != 3:
            raise ValueError("Invalid cube: It is not a 3D array")
        elif np.isnan(cube).any():
            raise ValueError("Invalid cube: It contains NaN values")
        else:
            self.cube = cube

        # Checking derotation angles
        if not isinstance(pa, np.ndarray):
            raise ValueError("Invalid pa: Input is not a numpy array")
        elif pa.ndim != 1:
            raise ValueError("Invalid pa: It is not a 1D array")
        elif np.isnan(pa).any():
            raise ValueError("Invalid pa: It contains NaN values")
        else:
            self.pa = pa
            rotation = np.round(np.abs(self.pa[-1] - self.pa[0]),1)
            if rotation<10:
                self.drot=(0.001, 0.1)
            elif rotation<30:
                self.drot=(0.1, 0.5)
            else:
                self.drot=(0.1, 1)


        # Checking normalized PSF
        if not isinstance(psfn, np.ndarray):
            raise ValueError("Invalid psf: It is not a numpy array")
        elif psfn.ndim != 2:
            raise ValueError("Invalid psf: It is not a 2D array")
        elif np.isnan(psfn).any():
            raise ValueError("Invalid psf: It contains NaN values")
        else:
            self.psfn = psfn
            if fwhm:
                self.fwhm = fwhm
                print('FWHM set manually to '+str(fwhm)+' pxs')
            else:
                self.fwhm = compute_fwhm(self.psfn)

        # Checking non-normalized PSF
        self.psf = psf
        if psf is None:
            pass
        else:
            if not isinstance(psf, np.ndarray):
                raise ValueError("Invalid psf: It is not a numpy array")
            if psf.ndim != 2:
                raise ValueError("Invalid psf: It is not a 2D array")
            if np.isnan(psf).any():
                raise ValueError("Invalid psf: It contains NaN values")
        if estimate_contrast and psf is None:
            raise ValueError("The contrast curve needs the non-normalized PSF (psf)")

        # Checking pixel-scale
        if not isinstance(pxscale, (float, np.floating)):
            raise ValueError("Invalid pxscale: It is not a float")
        else:
            self.pxscale = pxscale

        # Checking patch size
        self.patch_size = int(round(patch_size*self.fwhm))

        # Checking number of sequences to be generated per annulus
        if not isinstance(nseq_ann, int) and not isinstance(nseq_ann, str):
                raise ValueError("Invalid nseq_ann: It is not an integer or 'auto'")
        else:
            self.nseq_ann = nseq_ann

        # Checking data augmentation rates
        da = [da_rot_rate, da_avg_rate, da_shf_rate]
        if not all(isinstance(val, (float, np.floating)) for val in da):
            raise ValueError("Invalid values: One or more inputs are not floats")
        elif not all(0 <= val <= 1 for val in da):
            raise ValueError("Invalid values: One or more inputs are not in the range [0, 1]")
        elif not np.isclose(da_rot_rate + da_avg_rate + da_shf_rate, 1.0):
            raise ValueError("Invalid values: The sum of x, y, and z is not equal to 1")
        else:
            self.da_rot_rate = da_rot_rate
            self.da_avg_rate = da_avg_rate
            self.da_shf_rate = da_shf_rate

        # Checking range of PCs to use to generate the training set
        if pc_range:
            if not isinstance(pc_range, list):
                raise ValueError("Invalid pc_range: It is not a list")
            elif len(pc_range) != 3: 
                raise ValueError("Invalid pc_range: It does not contain three values")
            elif not all(isinstance(val, int) for val in pc_range):
                raise ValueError("Invalid pc_range: All its values are not integers")
            else:
                if not pc_range[0] < pc_range[1]:
                    raise ValueError("Invalid pc_range: The first value is not smaller")
                elif not pc_range[2] < pc_range[1]:
                    raise ValueError("Invalid pc_range: The third value is not smaller")
                else:
                    self.pc_range = pc_range
        else:
            self.pc_range=False

        # Checking the number of injections when estimating flux ranges
        if not isinstance(ninj, int):
            raise ValueError("Invalid ninj: It is not an integer")
        else:      
            self.ninj = ninj

        # Checking the S/N range
        if not isinstance(snr_range, (list, tuple)): 
            raise ValueError("Invalid snr_range: It is not a list of two non-negative integers")
        elif len(snr_range) != 2:
            raise ValueError("Invalid snr_range: It is not a list of two non-negative integers")
        elif not all(val >= 0 for val in snr_range):
            raise ValueError("Invalid snr_range: It is not a list of two non-negative integers")
        else:
            if not snr_range[0] < snr_range[1]:
                raise ValueError("Invalid snr_range: The first element is not smaller")
            else:    
                self.snr_range = list(snr_range)

        # Checking the PC at which the S/Ns are computed when estimating flux ranges
        if not isinstance(pceval, int) or pceval <= 0:
            raise ValueError("Invalid pceval: It is not a positive integer")
        else:
            self.pceval = pceval

        # Checking the size of the training set
        if not isinstance(train_size, (float, np.floating)):
            raise ValueError("Invalid train_size: It is not a float")
        elif not 0 < train_size < 1:
            raise ValueError("Invalid train_size: It is not in the range (0, 1)")
        else:
            self.train_size = train_size

        # Checking the number of epochs for training
        if not isinstance(max_epochs, int) or max_epochs <= 0:
            raise ValueError("Invalid max_epochs: It is not a positive integer")
        else:
            if max_epochs < 5:
                print("Warning: You are considering a low number of epochs.")
            self.max_epochs = max_epochs

        # Checking the sixe of the batch for training
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("Invalid batch_size: It is not a positive integer")
        else:
            self.batch_size = batch_size

        # Checking the min_aper_rollann for training
        if not isinstance(min_aper_rollann, int):
            raise ValueError("Invalid min_aper_rollann: It is not a positive integer")
        else:
            self.min_aper_rollann = min_aper_rollann

        # Checking the alpha for training
        if not isinstance(alpha, float):
            raise ValueError("Invalid alpha: It is not a float")
        else:
            self.alpha = alpha

        # Checking the patience for training
        if not isinstance(patience, int) or patience < 0:
            raise ValueError("Invalid patience: It is not a positive integer")
        else:
            self.patience = patience

        # Checking the patience for training
        if not isinstance(niter, int):
            raise ValueError("Invalid niter: It is not a positive integer")
        else:
            self.niter = niter

        # Checking the minimum delta for training
        if not isinstance(mindelta, float) or mindelta < 0:
            raise ValueError("Invalid mindelta: It is not a positive float")
        else:
            self.mindelta = mindelta

        # Checking the foldername 
        self.foldername = foldername
        if self.foldername is not False:
            if not isinstance(foldername, str):
                raise ValueError("Invalid foldername: It is not a string")
            # The step-by-step routines write in these subfolders, so they must
            # exist even when .run() (which starts from a clean folder) is not used
            ensure_folders(self.foldername)
        else:
            pass

        # Checking the learning rate for training
        if not isinstance(lrate, float) or lrate < 0:
            raise ValueError("Invalid lrate: It is not a positive float")
        else:
            self.lrate = lrate

        # Checking the number of CPU cores to use
        if not isinstance(nproc, int) or nproc <= 0:
            raise ValueError("Invalid nproc: It is not a positive integer")
        else:
            self.nproc = nproc

        self.minsep         = minsep
        self.gif            = save_gif
        self.eval_mode      = eval_mode
        self.svd_mode       = svd_mode
        self.imlib          = imlib
        self.interpolation  = interpolation
        self.max_npeaks     = max_npeaks
        self.targetname     = targetname
        self.filter         = filter
        self.instrument     = instrument
        self.obsdate        = obsdate
        self.filename       = filename
        self.maxvar         = maxvar
        self.nfr_seq        = nfr_seq
        self.completeness   = completeness
        self.n_fc           = n_fc
        self.thr_cc         = thr_cc
        self.estimate_contrast = estimate_contrast
        self.npix_eval      = npix_eval
        self.add_snr        = add_snr
        self.verbose        = verbose
        self.thr_range      = thr_range
        self.thr_ninj_ann   = thr_ninj_ann
        self.apply_threshold = apply_threshold
     

        if self.verbose:
            print_system_info(self.backend)


    def estimate_noise_regimes(self):
        if self.foldername is False:
            self.estimate = estimate_regimes(self.cube, self.pa, self.psfn, self.pc_range, 
                                             self.maxvar, self.nfr_seq, self.min_aper_rollann, 
                                             self.alpha, self.niter, self.gif, self.foldername, 
                                             self.fwhm, self.minsep,self.drot, self.verbose, self.nproc)
            
        else:
            self.estimate = estimate_regimes(self.cube, self.pa, self.psfn, self.pc_range, 
                                             self.maxvar, self.nfr_seq, self.min_aper_rollann, 
                                             self.alpha, self.niter, self.gif, 
                                             self.foldername+'/Regimes', self.fwhm, self.minsep, 
                                             self.drot, self.verbose, self.nproc)
            
        self.estimate.run()
        



    def generate_training(self, debug=False):
        if not hasattr(self, 'regime'):
            raise AttributeError(
        'nasodinn works on noise regimes, and it currently lacks the attribute "regime". '
        'You can manually set this attribute or first run the "estimate_noise_regimes" routine.'
         )
        else:
            self.generate = generate(self.cube, self.pa, self.psfn, self.pxscale, self.regime, 
                                     patch_size=self.patch_size, pc_range=self.pc_range, 
                                     variance=self.maxvar, nframes=self.nfr_seq, 
                                     snr_range=self.snr_range, pceval=self.pceval, 
                                     nseq_ann=self.nseq_ann, ninj=self.ninj, 
                                     da_rot_rate=self.da_rot_rate, da_avg_rate=self.da_avg_rate, 
                                     da_shf_rate=self.da_shf_rate, train_size=self.train_size, 
                                     fwhm=self.fwhm, save=self.foldername, eval_mode=self.eval_mode, 
                                     minsep=self.minsep, debug=debug, verbose=self.verbose, 
                                     nproc=self.nproc)
        
        self.generate.run()
        
        if self.generate.mlar_cp.shape[2] != self.patch_size:
            self.patch_size = self.generate.mlar_cp.shape[2]
            print('Patch size has been changed to '+str(self.generate.mlar_cp.shape[2]))
    




    def train_model(self):
        # The two trainers share the same interface, only the library changes
        if self.backend == 'tensorflow':
            from .trainer_tf import train
        else:
            from .trainer_torch import train

        savemodel = self.foldername+'/Models' if self.foldername else False
        self.train = train(self.pc_range, self.patch_size, max_epochs=self.max_epochs, 
                           batch_size=self.batch_size, patience=self.patience, 
                           mindelta=self.mindelta, lrate=self.lrate, add_snr=self.add_snr, 
                           savemodel=savemodel, regime=self.regime, 
                           mlar_cp_train=self.generate.mlar_cp_train, 
                           mlar_cm_train=self.generate.mlar_cm_train, 
                           snr_cp_train=self.generate.snr_cp_train, 
                           snr_cm_train=self.generate.snr_cm_train, 
                           mlar_cp_valid=self.generate.mlar_cp_valid, 
                           mlar_cm_valid=self.generate.mlar_cm_valid, 
                           snr_cp_valid=self.generate.snr_cp_valid, 
                           snr_cm_valid=self.generate.snr_cm_valid, 
                           verbose=self.verbose)
        self.train.run()
        self.model = self.train.model

       




    def predict_detmap(self):
        self.predict = predict(self.cube, self.pa, self.psfn, self.pxscale, self.regime, 
                               self.patch_size, self.pc_range, self.model, self.foldername, 
                               self.maxvar, self.nfr_seq, self.generate.franges_regimes, 
                               self.add_snr, self.fwhm, self.nproc,
                               self.apply_threshold, self.thr_range, self.thr_ninj_ann, 
                               self.verbose)
        self.predict.run()
        self.detmap = self.predict.detmap

   
            

        

    def threshold_detmap(self, regime=None):

        # Step-by-step use: the flux ranges are those of the regime that was last generated
        if regime is None:
            regime = self.regime
        franges = self.generate.franges_regimes

        self.threshold = detection_threshold(self.cube, self.pa, self.psfn, self.pxscale, 
                                             regime, self.patch_size, self.pc_range, 
                                             self.model, self.detmap, franges, 
                                             self.foldername, self.maxvar, self.nfr_seq, 
                                             self.npix_eval, self.thr_range, self.thr_ninj_ann, 
                                             self.add_snr, self.fwhm, 
                                             self.nproc, self.verbose)
        self.threshold.run()
        self.thresholded_map = self.threshold.thresholded_map





    def compute_contrast_curve(self):
      
        self.contrast = contrast_curve(self.cube, (-1)*self.pa, self.psf, self.psfn, self.model, 
                                       self.ini_flux , self.common_annulus_regime, self.fwhm, self.pxscale, 
                                       self.detmap, self.patch_size, self.maxvar, self.nfr_seq, 
                                       self.pc_range, self.completeness, self.n_fc, self.optthr, 
                                       self.foldername, self.nproc)
        self.contrast.run()
    



    def run(self):

        # Create folder to store results
        if self.foldername is not False:
            newfolder(self.foldername)
        else:
            print('For the .run routine, you need to specify "foldername" first.')


        parameters = {
                      'Filename': self.filename,
                      'Target': self.targetname,
                      'Instrument': self.instrument,
                      'Filter (band)': self.filter,
                      'Observation date': self.obsdate,
                      'Pixel-scale': self.pxscale,
                      'Number of frames in the cube': self.cube.shape[0],
                      'Frame size [px]': self.cube.shape[1],
                      'Field rotation [deg]': np.round((np.abs(self.pa[-1]-self.pa[0])),2),
                      'FWHM [px]': self.fwhm,
                      'Max. variance in PCA': self.maxvar,
                      'Nframes in per sequence': self.nfr_seq,
                      'Minimum samples in rolling annulus': self.min_aper_rollann,
                      'Significance threshold': self.alpha,
                      'Number of different resel arrangements per rolling annulus': self.niter,
                      'Save PCA-pmap gif': self.gif,
                      'Seed': self.seed,
                      'Deep learning backend': self.backend,
                      'Number of injection/ann at estimating fluxes': self.ninj,
                      'S/N of injection computed through': self.eval_mode,
                      'S/N range of injections': self.snr_range,
                      'PCA range (first mode, last mode, spacing)': self.pc_range,
                      'Number of sequences/ann to generate': self.nseq_ann,
                      'Patch size [px]': self.patch_size,
                      'Inner working angle [px]': self.minsep,
                      'Augmentation rate for average': self.da_avg_rate,
                      'Augmentation rate for rotation': self.da_rot_rate,
                      'Augmentation rate for shift': self.da_shf_rate,
                      'Train size rate': self.train_size,
                      'Batch size': self.batch_size,
                      'Maximum number of training epochs': self.max_epochs,
                      'Patience': self.patience,
                      'Minimum delta': self.mindelta,
                      'Learning rate': self.lrate,
                    }
        save_parameters_to_file(parameters, self.foldername+'/report.txt')

        # Estimate noise regimes across the FoV
        self.estimate_noise_regimes()

    
        # Train a detection model per regime
        self.separated_maps=[]
        self.separated_thrmaps_f1=[]
        self.separated_thrmaps_fdr=[]
        self.trained_models=[]
        self.ini_fluxes_contrast=[]
        self.franges=[]
        self.f1=[]
        self.detections_mlar_data=[]
        self.detections_snr_data=[]
        self.detections_xy_data=[]
        self.opt_thr=[]
        for self.regime in self.estimate.regimes:

            # Generate training set
            self.generate_training(debug=True)
            self.ini_fluxes_contrast.append(self.generate.contrast_fluxes)
            self.franges.append(self.generate.franges_regimes)

            # Train model
            self.train_model()
            self.trained_models.append(self.model)
            
            # Predict detmap and thrmap (annulus)
            self.predict_detmap()
            self.separated_maps.append(self.predict.detmap)
            self.separated_thrmaps_f1.append(self.predict.thrmap_f1)
            self.separated_thrmaps_fdr.append(self.predict.thrmap_fdr)

            self.f1.append(self.predict.f1_curves)

            self.detections_mlar_data.append(self.predict.detections_mlar)
            self.detections_snr_data.append(self.predict.detections_snr)
            self.detections_xy_data.append(self.predict.detections_xy)

            self.opt_thr.append(self.predict.optimal_threshold_list)

        # Accumulate maps in just one
        self.detmap = sum(self.separated_maps)
        self.thrmap_f1 = sum(self.separated_thrmaps_f1)
        self.thrmap_fdr = sum(self.separated_thrmaps_fdr)

 
        # Mask IWA 
        self.detmap_masked = vip.var.mask_circle(self.detmap, radius=self.detmap.shape[0]/2, 
                                                 fillwith=np.nan, mode='out')
        self.detmap_masked = vip.var.mask_circle(self.detmap_masked, radius=self.minsep*self.fwhm-1, 
                                                 fillwith=np.nan, mode='in')
        self.thrmap_masked = vip.var.mask_circle(self.thrmap_f1, radius=self.thrmap_f1.shape[0]/2, 
                                                 fillwith=np.nan, mode='out')
        self.thrmap_masked = vip.var.mask_circle(self.thrmap_masked, radius=self.minsep*self.fwhm-1, 
                                                 fillwith=np.nan, mode='in')
    

        # Save results 
        if self.foldername:
            vip.fits.write_fits(self.foldername+'/Detection_map/detmap.fits', self.detmap)
            print('Detection map FITS saved!')
            vip.fits.write_fits(self.foldername+'/Detection_map/thrmap_f1.fits', self.thrmap_f1)
            print('Threshold F1 map FITS saved!')
            vip.fits.write_fits(self.foldername+'/Detection_map/thrmap_fdr.fits', self.thrmap_fdr)
            print('Threshold FDR map FITS saved!')
    

            plot_frames(self.detmap_masked, cmap='viridis', vmin=0, vmax=1, top_colorbar=True, 
                        colorbar_label='Exoplanet detection confidence', colorbar_label_size=11, 
                        pxscale=self.pxscale,colorbar_ticksize=10, show_center=True, 
                        ang_legend=False, ang_scale=True, transparent=False, 
                        label='NA-SODINN\ndetection map', label_pad=10, 
                        label_size=10, dpi=300, 
                        save=self.foldername+'/Detection_map/detmap.png')
            print('Detection map PNG saved!')
            
            plot_frames(self.thrmap_masked, cmap='gray', vmin=0, vmax=1, top_colorbar=True, 
                        colorbar_label='Exoplanet detection confidence', colorbar_label_size=11, 
                        pxscale=self.pxscale,colorbar_ticksize=10, show_center=True, colorbar=False,
                        ang_legend=False, ang_scale=True, transparent=False,
                        label='NA-SODINN\nthreshold F1 map', label_pad=10, 
                        label_size=10, dpi=300, 
                        save=self.foldername+'/Detection_map/thrmap_f1.png')
            print('Threshold F1 map PNG saved!')

            
            np.save(self.foldername+'/Detection_map/f1_curves.npy', np.concatenate(self.f1))
            print('F1 curves NPY saved!')

            np.save(self.foldername+'/Detection_map/opt_thresholds.npy', np.concatenate(self.opt_thr))
            print('Optimal thresholds NPY saved!')



            # Compute annular PCA snrmaps and save them in the folder
            print('Computing annular-PCA frames')
            frames = vip.psfsub.pca_annular(self.cube, self.pa, radius_int=round(self.fwhm/2), 
                                            delta_rot=self.drot,fwhm=self.fwhm, asize=self.fwhm, 
                                            ncomp=[4,6,8,10,12,14,16,18,20, 25, 30, 35], 
                                            imlib='opencv', interpolation='lanczos4', 
                                            verbose=False, nproc=self.nproc)

            ls = ['4 PCs', '6 PCs', '8 PCs',
                '10 PCs', '12 PCs', '14 PCs',
                '16 PCs', '18 PCs', '20 PCs',
                '25 PCs', '30 PCs', '35 PCs']

            detmaps=[]
            for i, frame in enumerate(frames):
                print('Computing SNRMAPS: '+str(ls[i]))
                snrmap = vip.metrics.snrmap(frame, self.fwhm, verbose=False)
                snrmap = vip.var.mask_circle(snrmap, radius=(frame.shape[0]/2)-1, 
                                            fillwith=np.nan, mode='out')
                snrmap = vip.var.mask_circle(snrmap, radius=self.minsep*self.fwhm-1, 
                                            fillwith=np.nan, mode='in')
                detmaps.append(snrmap)

            np.save(self.foldername+'/Detection_map/snrmaps.npy', np.array(detmaps))
            plot_frames(detmaps,  pxscale=self.pxscale, ang_scale=True, top_colorbar=True, 
                        label=tuple(ls), rows=3, colorbar_label='S/N', show_center=True, 
                        label_color='k', cmap='viridis', 
                        save=self.foldername+'/Detection_map/grid_snrmaps.png', dpi=300)
            
        
            # In case of detections, save them
             
            # Clean empty sublists
            self.detections_mlar_data = [sublist for sublist in self.detections_mlar_data if sublist]
            self.detections_snr_data = [sublist for sublist in self.detections_snr_data if sublist]
            self.detections_xy_data = [sublist for sublist in self.detections_xy_data if sublist]

            if len(self.detections_mlar_data)>0:

                
                self.detections_mlar_data = np.concatenate(self.detections_mlar_data)
                
                self.detections_snr_data = np.concatenate(self.detections_snr_data)
                
                self.detections_xy_data = np.concatenate(self.detections_xy_data)

                np.save(self.foldername+'/Detection_map/detections_mlar.npy', 
                        self.detections_mlar_data)
                np.save(self.foldername+'/Detection_map/detections_snr.npy', 
                        self.detections_snr_data)
                np.save(self.foldername+'/Detection_map/detections_xy.npy', 
                        self.detections_xy_data)


        # Compute completeness curve
        if self.estimate_contrast:  
            print("")

            annulus = np.concatenate(self.estimate.regimes)
           
            k = max(2, round(len(annulus) * 50 / 100))
            indices = [round(i * (len(annulus) - 1) / (k - 1)) for i in range(k)]

            self.reduced_annulus = [annulus[i] for i in indices]
        
            self.annulus_lambdaOverD = np.sort(self.reduced_annulus)

            self.annulus_pixels = self.annulus_lambdaOverD*self.fwhm 

            self.annulus_mas = self.annulus_pixels*self.pxscale*1000


            np.save(self.foldername+'/Detection_map/annulus_mas.npy', self.annulus_mas)
            np.save(self.foldername+'/Detection_map/annulus_lambdaOverD.npy', self.annulus_lambdaOverD)


            print('All Annulus: ', str(annulus))
            print('Reduced annulus: ', str(self.reduced_annulus))

            

            self.contrast_curve=[]
            print('Computing contrast curves')
            for i in range(len(self.estimate.regimes)):
                self.model = self.trained_models[i]
                self.regime = self.estimate.regimes[i]
                self.fluxes_regime = np.array(self.ini_fluxes_contrast[i])
                self.optthr_regime = np.array(self.opt_thr[i])
                
                self.common_annulus_regime = [elem for _, elem in enumerate(self.regime) if elem in self.reduced_annulus]
                self.common_index_regime = [j for j, elem in enumerate(self.regime) if elem in self.reduced_annulus]
                print('Common annulus: ', str(self.common_annulus_regime))
                print('Common index: ', str(self.common_index_regime))


                self.ini_flux = self.fluxes_regime[self.common_index_regime]
                print('Selected flux: ', str(self.ini_flux))

                self.optthr = self.optthr_regime[self.common_index_regime]
                print('Selected thresholds: ', str(self.optthr))

                self.compute_contrast_curve()
                self.contrast_curve.append(self.contrast.ccurve)
                

            self.contrast_curve = np.concatenate(self.contrast_curve)
            np.save(self.foldername+'/Detection_map/computed_contrasts.npy', self.contrast_curve)
