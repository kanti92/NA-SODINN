#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"
__all__ = ['characterize']

import numpy as np 
import vip_hci as vip
from skimage.feature import peak_local_max
from .utils import compute_fwhm
import time
import datetime
import os


class characterize():

    """
        Python object for the NA-SODINN exoplanet detection algorithm (Cantero et al. 2023). 
        
        Description
        -----------
        This class is designed to estimate the astrometry and photometry of all detected candidates 
        over a detection threshold in the final NA-SODINN detection map. This estimation is performed 
        through the Negative Fake Companion (NEGFC) algorithm. Note that this characterization module 
        is not implemented in the published article of NA-SODINN.
        

        Parameters
        ----------
        cube : numpy 3D array
            ADI image sequence. Must be pre-processed (no bad frames, no bad pixels, etc.).
        pa : list of floats
            List of parallactic angles associated with the ADI sequence.
        psf : numpy 2D array
            Instrumental Point Spread Function (PSF) associated with the ADI sequence.
        pxscale : float
            Pixel scale (in arcseconds) of the instrument.
        detmap : numpy 2D array
            NA-SODINN detection map generated through the predictor class.
        threshold : float
            Detection threshold over which candidates will be characterized.
        max_npeaks : integer
            Maximum number of 
        foldername : string
            Folder where results will be saved.
        mcmc_nwalkers : integer
            Number of
        mcmc_miniter : integer
            Minimum number of
        mcmc_iterlimit : integer
            Maximum number of
        burnin : float
            Rate of 
        conv_test : string
            Convergence test for 
        imlib : string
            Image library for
        interpolation : string
            Interpolation mode for 
        svd_mode : string
            Mode for
        pc_range : list
            List of three integers defining the PCA space. The first integer is the first principal component (PC), 
            the second integer the last PC, and the thrird integer the spacing between PCs.
        nproc : integer
            Number of CPU cores for multiprocessing. Default is nproc=1.
        """


    def __init__(self, cube, pa, psf, pxscale, detmap, threshold, max_npeaks, 
                 pc_range, foldername, mcmc_nwalkers=100, mcmc_miniter=200, 
                 mcmc_iterlimit=2000, burnin=0.3, conv_test='ac', imlib='opencv', 
                 interpolation='lanczos4', svd_mode='lapack', nproc=1):

        self.cube           = cube
        self.pa             = pa
        self.psf            = psf
        self.fwhm           = compute_fwhm(self.psf)
        self.pxscale        = pxscale
        self.detmap         = detmap
        self.threshold      = threshold
        self.max_npeaks     = max_npeaks
        self.pc_range       = pc_range
        self.mcmc_nwalkers  = mcmc_nwalkers
        self.mcmc_miniter   = mcmc_miniter
        self.mcmc_iterlimit = mcmc_iterlimit
        self.svd_mode       = svd_mode
        self.imlib          = imlib
        self.interpolation  = interpolation
        self.conv_test      = conv_test
        self.burnin         = burnin
        self.foldername     = foldername
        self.nproc          = nproc


    def firtguess(self):

        res = vip.fm.firstguess(self.cube, self.pa, self.psf, 
                                ncomp=self.pc_opt, planets_xy_coord=[self.xy], 
                                fwhm=self.fwhm, f_range=None, 
                                annulus_width=3*self.fwhm, aperture_radius=2, 
                                simplex=True, imlib=self.imlib, 
                                interpolation=self.interpolation, 
                                plot=False, verbose=False)
        
        self.sep_init, self.theta_init, self.flux_init = res

    def mcmc(self):

        obs_params    = {'psfn': self.psf,'fwhm': self.fwhm}
        algo_params   = {'algo': vip.psfsub.pca_annulus,'ncomp': self.pc_opt,
                         'annulus_width': 3*self.fwhm,'svd_mode': self.svd_mode,
                         'imlib': self.imlib, 'interpolation': self.interpolation}
        negfc_params  = {'mu_sigma': True,'aperture_radius': 2}
        initial_state = np.array([self.sep_init[0], self.theta_init[0], self.flux_init[0]])
        mcmc_params   = {'nwalkers': self.mcmc_nwalkers,
                         'niteration_min': self.mcmc_miniter,
                         'niteration_limit': self.mcmc_iterlimit,
                         'bounds': None, 'nproc': int(self.nproc/2)}
        conv_params   = {'conv_test': self.conv_test, 'ac_c': 50,'ac_count_thr': 1,'check_maxgap': 50}

        # Start the sampler
        self.chain = vip.fm.mcmc_negfc_sampling(self.cube, self.pa, **obs_params, **algo_params, 
                                                **negfc_params, initial_state=initial_state, 
                                                **mcmc_params, **conv_params, display=False, 
                                                verbosity=False, save=False, 
                                                output_dir=self.foldername+'/MCMC.png')
        
        # Corner plot
        burned_chain = self.chain[:, int(self.chain.shape[1]//(1/self.burnin)):, :]
        vip.fm.show_corner_plot(burned_chain, save=True, output_dir=self.foldername+'/')
        os.rename(self.foldername+'/corner_plot.pdf', self.foldername+'/cand_'+str(self.xy[0])+'_'+str(self.xy[1])+'_corner_plot.pdf')


    def compute_uncertainties(self):
        # Compute uncertanties
        isamples_flat = self.chain[:, int(self.chain.shape[1]//(1/self.burnin)):, :].reshape((-1,3))
        val_max, conf = vip.fm.confidence(isamples_flat, cfd=68, gaussian_fit=False, verbose=False, 
                                          save=False, ndig=1, title=True, plsc=self.pxscale)

        self.mu, self.sigma = vip.fm.confidence(isamples_flat, cfd=68, gaussian_fit=True, verbose=False, 
                                                save=True, ndig=1, title=True,plsc=self.pxscale, 
                                                output_dir=self.foldername+'/')
        os.rename(self.foldername+'/confidence.txt', self.foldername+'/cand_'+str(self.xy[0])+'_'+str(self.xy[1])+'_confidence.txt')
        os.rename(self.foldername+'/confi_hist_gaussfit.pdf', self.foldername+'/cand_'+str(self.xy[0])+'_'+str(self.xy[1])+'gaussfit.pdf')
        
        # stellar centering uncertainty
        cen_unc_indiv = 0.3 #px
        autocorr_timescale = 5 #n frames
        nframes = self.cube.shape[0]
        cen_unc = cen_unc_indiv/np.sqrt(nframes/autocorr_timescale) #px
        self.star_unc = np.array([cen_unc*self.pxscale, np.rad2deg(cen_unc/val_max['r']), 0])

        # Systematic uncertainty
        dr_unc = 0.00004 # plate scale uncertainty in arcsec per px
        tn_unc = 0.09    # deg
        self.syst_unc = np.array([val_max['r']*dr_unc, tn_unc, 0])

        self.final_unc = np.sqrt(np.power(self.sigma,2) + np.power(self.star_unc,2) + np.power(self.syst_unc,2))


    def run(self):

        ctime   = datetime.datetime.now()
        timenow = ctime.strftime("%H:%M:%S")
        datenow = ctime.strftime("%Y-%m-%d")

        print(19*'--')
        msg = '\033[1mCharaterizer\033[0m running'
        print(msg)
        print('Starting time: '+str(datenow)+' ('+str(timenow)+')')
        print(19*'--')

        # Detect first the candidates in the detection map
        candidate_coords = peak_local_max(self.detmap, threshold_abs=self.threshold,
                                          min_distance=int(self.fwhm), 
                                          num_peaks=self.max_npeaks)
        ndet = len(candidate_coords)

        # If there are candidates...
        if ndet>0:
            print('Number of detections: ', ndet)

            self.candidates_sep_err=[]
            self.candidates_theta_err=[]
            self.candidates_flux_err=[]
            self.candidates_sep=[]
            self.candidates_theta=[]
            self.candidates_flux=[]
            self.candidates_coordinates=[]

            # For each candidate...
            for i in range(ndet):
                start   = time.time()
                self.xy = candidate_coords[i][::-1]

                # Compute the optimal PC where S/N is maximized
                res = vip.psfsub.pca_grid(self.cube, self.pa, fwhm=self.fwhm, 
                                          range_pcs=(self.pc_range[0],self.pc_range[1],self.pc_range[2]), 
                                          source_xy=self.xy, mode='annular', annulus_width=3*self.fwhm, 
                                          imlib=self.imlib , interpolation=self.interpolation, full_output=True, 
                                          plot=False, verbose=False)
                self.pc_opt = res[3]
                
                # Apply NEGFC and compute associated uncertainties to each estimate
                self.firtguess()
                self.mcmc()
                self.compute_uncertainties()

                # Append results
                self.candidates_coordinates.append(self.xy)
                self.candidates_sep_err.append(self.final_unc[0]*1000) # in mas
                self.candidates_theta_err.append(self.final_unc[1])
                self.candidates_flux_err.append(self.final_unc[2])
                self.candidates_sep.append(self.mu[0]*self.pxscale*1000) # in mas
                self.candidates_theta.append(self.mu[1])
                self.candidates_flux.append(self.mu[2])

                end = time.time()
                proc_time = np.round(int(end-start)/60, 2)

                msg = '\tAngular sep., angle, and flux estimated for candidate at xy= {}  t={}'.format(tuple(self.xy),
                                                                                                           proc_time)
                print(msg)


        else:
            print('No candidates detected at '+str(self.threshold)+' detection threshold')