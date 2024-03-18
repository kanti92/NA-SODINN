#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"
__all__ = ['nasodinn']

import vip_hci as vip
from hciplot import plot_frames
import numpy as np 
from .estimator_regimes import estimate_regimes
from .generator import generate
from .trainer import train
from .predictor import predict 
from skimage.feature import peak_local_max
from .utils import compute_fwhm, newfolder, print_system_info, binary_maps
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
        psf : numpy 2D array
            Instrumental Point Spread Function (PSF).
        pxscale : float
            Pixel scale (in arcseconds) of the instrument.
        pc_range : list
            List of three integers defining the PCA space. The first integer is the first 
            principal component (PC), the second integer the last PC, and the third integer the 
            spacing between PCs. Default is pc_range=[1, 12, 1].
        snr_range : list
            List of two integers defining the desired S/N range of injections. 
            Default is S/N=[1,3].
        pceval : integer
            Principal component at which S/N values of injections are computed for flux estimation. 
            Default is pceval=1.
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
            the validation set. Default is 0.7.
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
    """

    def __init__(self, cube, pa, psf, pxscale, patch_size=2, pc_range=[1,12,1], 
                 snr_range=[1,3], pceval=1, nseq_ann=100, ninj=400, train_size=0.7, 
                 batch_size=120, max_epochs=20, patience=3, mindelta=0.001, lrate=0.003, 
                 da_rot_rate = 0.3, da_avg_rate = 0.5, da_shf_rate = 0.2, niter=200, minsep=False,
                 min_aper_rollann=100, alpha=0.05, foldername=False, h5file=False,
                 save_gif=False, eval_mode='pca', characterize=False, nproc=8):
    

        # Checking ADI cube
        if not isinstance(cube, np.ndarray):
            raise ValueError("Invalid cube: It is not a numpy array")
        elif cube.ndim != 3:
            raise ValueError("Invalid cube: It is not a 3D array")
        elif np.isnan(cube).any():
            raise ValueError("Invalid cube: It contains NaN values")
        else:
            self.cube = cube

        # Checking parallactic angles
        if not isinstance(pa, np.ndarray):
            raise ValueError("Invalid pa: Input is not a numpy array")
        elif pa.ndim != 1:
            raise ValueError("Invalid pa: It is not a 1D array")
        elif np.isnan(pa).any():
            raise ValueError("Invalid pa: It contains NaN values")
        else:
            self.pa   = pa

        # Checking PSF
        if not isinstance(psf, np.ndarray):
            raise ValueError("Invalid psf: It is not a numpy array")
        elif psf.ndim != 2:
            raise ValueError("Invalid psf: It is not a 2D array")
        elif np.isnan(psf).any():
            raise ValueError("Invalid psf: It contains NaN values")
        else:
            self.psf  = psf
            self.fwhm = compute_fwhm(self.psf)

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
        if not isinstance(pc_range, list):
            raise ValueError("Invalid pc_range: It is not a list")
        elif len(pc_range) != 3: 
            raise ValueError("Invalid pc_range: It does not contain three values")
        elif not all(isinstance(val, int) for val in pc_range):
            raise ValueError("Invalid pc_range: All its values are not integers")
        else:
            if not pc_range[0] < pc_range[1]:
                raise ValueError("Invalid pc_range: The first value is not smaller than the second")
            elif not pc_range[2] < pc_range[1]:
                raise ValueError("Invalid pc_range: The third value is not smaller than the second")
            else:
                self.pc_range = pc_range

        # Checking the number of injections when estimating flux ranges
        if not isinstance(ninj, int):
            raise ValueError("Invalid ninj: It is not an integer")
        else:      
            self.ninj = ninj

        # Checking the S/N range
        if not isinstance(snr_range, list): 
            raise ValueError("Invalid snr_range: It is not a list of two non-negative integers")
        elif len(snr_range) != 2:
            raise ValueError("Invalid snr_range: It is not a list of two non-negative integers")
        elif not all(isinstance(val, int) and val >= 0 for val in snr_range):
            raise ValueError("Invalid snr_range: It is not a list of two non-negative integers")
        else:
            if not snr_range[0] < snr_range[1]:
                raise ValueError("Invalid snr_range: The first element is not smaller than the second element")
            else:    
                self.snr_range = snr_range

        # Checking the PC at which the S/Ns are computed when estimating flux ranges
        if not isinstance(pceval, int) or pceval <= 0:
            raise ValueError("Invalid pceval: It is not a positive integer")
        elif pceval > 10:
            raise ValueError("Warning: You are considering a very high PC to estimate flux ranges.")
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
        elif max_epochs < 5:
            raise ValueError("Warning: You are considering a low number of epochs to train the model.")
        else:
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

        # Checking the foldername for training
        if foldername is not False:
            if not isinstance(foldername, str):
                raise ValueError("Invalid foldername: It is not a string")
            else:
                self.foldername = foldername
                newfolder(self.foldername)
        else:
            self.foldername = foldername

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

        self.minsep=minsep
        self.gif = save_gif
        self.h5file = h5file
        self.eval_mode = eval_mode
        self.characterize = characterize
        
        print_system_info()


    def estimate_noise_regimes(self):
        self.estimate = estimate_regimes(self.cube, self.pa, self.psf, self.pc_range, 
                                         self.min_aper_rollann, self.alpha, self.niter, self.gif, 
                                         self.foldername, self.minsep, self.nproc)
        self.estimate.run()


    def generate_training(self):
        self.generate = generate(self.cube, self.pa, self.psf, self.pxscale, 
                                 self.regime, self.patch_size, self.pc_range, 
                                 self.snr_range, self.pceval, self.nseq_ann, 
                                 self.ninj, self.da_rot_rate, self.da_avg_rate, 
                                 self.da_shf_rate, self.foldername, self.h5file, 
                                 self.eval_mode,
                                 self.nproc)
        self.generate.run()
    

    def train_model(self):
        if self.h5file:
            self.train = train(self.pc_range, self.patch_size, self.train_size, 
                               self.max_epochs, self.batch_size, self.patience, 
                               self.mindelta, self.lrate, self.h5file, self.foldername, 
                               self.regime)
        else:
            self.train = train(self.pc_range, self.patch_size, self.train_size, 
                               self.max_epochs, self.batch_size, self.patience, 
                               self.mindelta, self.lrate, self.h5file, self.foldername, 
                               self.regime, self.generate.mlar_cp, self.generate.mlar_cm,
                               self.generate.snr_cp, self.generate.snr_cm)
        self.train.run()
    

    def predict_detmap(self):
        self.predict = predict(self.cube, self.pa, self.psf, self.pxscale, 
                               self.regime, self.patch_size, self.pc_range, 
                               self.train.model, self.nproc)
        self.predict.run()
        self.detmap = self.predict.detmap
        



    def run(self):
            
        print('ADI cube    = ', str(self.cube.shape))
        print('FWHM [px]   = ', str(self.fwhm))
        print('PCA-space   = ', str(self.pc_range))
        print('S/N range   = ', str(self.snr_range))
        print('Samples/ann = ', str(self.nseq_ann)+'\n')

        # Estimate noise regimes across the FoV
        self.estimate_noise_regimes()

        first_sep_px = (self.minsep*self.fwhm)-self.fwhm/2
        last_sep_px  = np.max([i for regs in self.estimate.regimes for i in regs])
        last_sep_px  = (last_sep_px*self.fwhm)+self.fwhm/2

        # Train a detection model per regime
        self.separated_maps=[]
        for self.regime in self.estimate.regimes:

            self.generate_training()
            self.train_model()
            self.predict_detmap()

            self.separated_maps.append(self.predict.detmap)

        self.detmap = sum(self.separated_maps)
        
        # Save final detection map
        if self.foldername:
            vip.fits.write_fits(self.foldername+'/detmap.fits', self.detmap)
            centre = (self.detmap.shape[1]/2,self.detmap.shape[1]/2)
            plot_frames(self.detmap, cmap='ds9cool', vmin=0, vmax=1, top_colorbar=True, 
                        colorbar_label='Exoplanet detection confidence', colorbar_label_size=11, 
                        pxscale=self.pxscale,colorbar_ticksize=10, show_center=True, 
                        ang_legend=False, au_legend=True, ang_scale=True, transparent=False, 
                        label='NA-SODINN\ndetection map', label_pad=10, circle=(centre,centre), 
                        circle_radius=(first_sep_px,last_sep_px), circle_alpha=0.3, label_size=10, dpi=500, 
                        save=self.foldername+'/detmap.png')
            
            binmap1, l1, xy1 = binary_maps(self.detmap, 0.5)
            binmap2, l2, xy2 = binary_maps(self.detmap, 0.7)
            binmap3, l3, xy3 = binary_maps(self.detmap, 0.9)
            binmap4, l4, xy4 = binary_maps(self.detmap, 0.99)

            plot_frames((binmap1, binmap2, binmap3, binmap4), colorbar=False, cmap='ds9cool', show_center=True, 
                        ang_scale=True, label=(l1,l2,l3,l4), au_legend=True, pxscale=self.pxscale, label_size=13, 
                        horsp=0.01, save=self.foldername+'/binary_maps.png')
            

        if self.characterize:

            candidate_coords = peak_local_max(self.detmap, threshold_abs=0.9,
                                              min_distance=int(self.fwhm), num_peaks=5)
            ndet = len(candidate_coords)

            if ndet>0:
                print('Number of detections: ', ndet)
                self.candidates_sep_err=[]
                self.candidates_theta_err=[]
                self.candidates_flux_err=[]
                self.candidates_sep=[]
                self.candidates_theta=[]
                self.candidates_flux=[]
                for i in range(ndet):
                    
                    xy = candidate_coords[i][::-1]
                    print('Characterizing candidate at coordinates XY=', xy)

                    print('start pca grid')
                    res_ann_opt = vip.psfsub.pca_grid(self.cube, self.pa, fwhm=self.fwhm, range_pcs=(1,30,1), 
                                                    source_xy=xy, mode='annular', annulus_width=3*self.fwhm, 
                                                    imlib='opencv', interpolation='lanczos4', 
                                                    full_output=True, plot=True, verbose=False)

                    ncomp_opt = res_ann_opt[3]

                    # Estimate a first guest for the parameters r, PA, and flux
                    print('start firstguess')
                    r, theta, f = vip.fm.firstguess(self.cube, self.pa, self.psf, 
                                                    ncomp=ncomp_opt, planets_xy_coord=[xy], 
                                                    fwhm=self.fwhm, f_range=None, 
                                                    annulus_width=3*self.fwhm, aperture_radius=2, 
                                                    simplex=True, imlib='opencv', interpolation='lanczos4', 
                                                    plot=False, verbose=False)
                    
                    # Configure the MCMC chain using the first guess estimation
                    obs_params    = {'psfn': self.psf,'fwhm': self.fwhm}
                    algo_params   = {'algo': vip.psfsub.pca_annulus,'ncomp': ncomp_opt,
                                     'annulus_width': 3*self.fwhm,'svd_mode': 'lapack',
                                     'imlib': 'opencv', 'interpolation': 'lanczos4'}
                    negfc_params  = {'mu_sigma': True,'aperture_radius': 2}
                    initial_state = np.array([r[0], theta[0], f[0]])
                    mcmc_params   = {'nwalkers': 100,'niteration_min': 200,'niteration_limit': 3000,
                                   'bounds': None, 'nproc': int(self.nproc/2)}
                    conv_params   = {'conv_test': 'ac', 'ac_c': 50,'ac_count_thr': 1,'check_maxgap': 50}

                    # Start the sampler
                    print('start chain')
                    self.chain = vip.fm.mcmc_negfc_sampling(self.cube, self.pa, **obs_params, **algo_params, 
                                                            **negfc_params, initial_state=initial_state, 
                                                            **mcmc_params, **conv_params, display=False, 
                                                            verbosity=False, save=False, 
                                                            output_dir=self.foldername+'/MCMC.png')
                    
                    # Corner plot
                    burnin = 0.3
                    burned_chain = self.chain[:, int(self.chain.shape[1]//(1/burnin)):, :]
                    vip.fm.show_corner_plot(burned_chain, save=True, output_dir='self.foldername/')

                    # Compute uncertanties
                    print('start uncertainties')
                    isamples_flat = self.chain[:, int(self.chain.shape[1]//(1/burnin)):, :].reshape((-1,3))
                    val_max, conf = vip.fm.confidence(isamples_flat, cfd=68, gaussian_fit=False, verbose=True, 
                                                      save=False, ndig=1, title=True)
                    mu, sigma = vip.fm.confidence(isamples_flat, cfd=68, gaussian_fit=True, verbose=False, 
                                                      save=True, ndig=1, title=True, output_dir='self.foldername/')
                    
                    # stellar centering uncertainty
                    cen_unc_indiv = 0.3 #px
                    autocorr_timescale = 5 #n frames
                    nframes = self.cube.shape[0]
                    cen_unc = cen_unc_indiv/np.sqrt(nframes/autocorr_timescale) #px
                    star_unc = np.array([cen_unc*self.pxscale, np.rad2deg(cen_unc/val_max['r']), 0])

                    # Systematic uncertainty
                    dr_unc = 0.00004 # plate scale uncertainty in arcsec per px
                    tn_unc = 0.09    # deg
                    syst_unc = np.array([val_max['r']*dr_unc, tn_unc, 0])

                    # Final uncertainty
                    final_unc = np.sqrt(np.power(sigma,2) + np.power(star_unc,2) + np.power(syst_unc,2))
                    
                    # Final estimations
                    self.candidates_sep_err.append(final_unc[0]*1000) # in mas
                    self.candidates_theta_err.append(final_unc[1])
                    self.candidates_flux_err.append(final_unc[2])
                    self.candidates_sep.append(mu[0]*self.pxscale*1000) # in mas
                    self.candidates_theta.append(mu[1])
                    self.candidates_flux.append(mu[2])

                    
            else:
                print('No candidates detected at 0.9 threshold')