#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"
__all__ = ['estimate_fluxes']

import numpy as np
import pandas as pd
import vip_hci as vip
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from .utils import (compute_fwhm, mproc_compute_snr)



class estimate_fluxes:

    """
        Python object for the NA-SODINN exoplanet detection algorithm (Cantero et al. 2023). 
        
        Description
        -----------
        This class facilitates the estimation of injection flux ranges for a given angular 
        separation (annuli) in an ADI image sequence, as part of the NA-SODINN exoplanet detection 
        algorithm. The algorithm computes the Signal-to-Noise (S/N) ratio of a fake companion 
        injected at a specified pixel coordinate, using the t-test PDF (Mawet et al. 2014).
        The S/N value is calculated in the post-processed frame, i.e., after ADI-PCA processing. 
        The data-driven process employed by this class helps estimate the injection flux range 
        corresponding to a desired S/N range of injections in the ADI-PCA post-processed frame. 

        In NA-SODINN, the estimated flux range is crucial for randomly sampling the injection flux. 
        This is used to generate a C+ class sample in the generator object. Ensuring that all C+ 
        class samples have S/N values within the user's specified range.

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
        snr_range : list
            List of two integers defining the S/N range. Default is S/N=[1,3].
        regime : list
            List of two integers defining the angular separations (in lambda/D units) for 
            flux estimation.
        pceval : integer
            Principal component used in ADI-PCA post-processing to compute S/N values. 
            Default is pceval=1.
        ninj : integer
            Number of companions to be injected per annulus for flux range estimation. 
            Default is ninj=400.
        nproc : integer
            Number of CPU cores for multiprocessing. Default is nproc=1.
        save : string
            Path to save outputs
    """

    def __init__(self, cube, pa, psf, pxscale, snr_range, regime, fwhm=False, pceval=1, ninj=50, 
                 save=False, plot=False, eval_mode='pca', verbose=True, nproc=1):

        self.cube      = cube
        self.pa        = pa
        self.pa_rev    = np.array([-1 * x for x in self.pa])
        self.psf       = psf
        if fwhm:
            self.fwhm = fwhm
        else:
            self.fwhm = compute_fwhm(self.psf)
        self.pxscale   = pxscale
        self.nproc     = nproc
        if len(regime)==1:
            self.regime = regime
        else:
            self.regime = np.arange(regime[0],regime[-1],1)
        self.snr_range = snr_range
        self.pceval    = pceval
        self.ninj      = ninj
        self.save      = save
        self.plot      = plot
        self.eval_mode = eval_mode
        self.verbose   = verbose


    def test_frange(self, sep, ninj, plot=True, eval_mode='pca'):

        '''
            Routine that evaluates a given flux range of injections in an annulus, and fits better 
            the range according to the S/N distribution obtained in the data driven process. 
            The range that is injected is kept in self.frange_tested, and the new proposal 
            in self.frange.
        '''

        # Flux range that is actually evaluated in this call
        self.frange_tested = np.copy(self.frange)

        # Randomly select the distance (in pxs), angle (in degrees), and the flux (within the 
        # tested flux range)
        fl_th_dis_ann = []
        for i in range(int(ninj)):
            d = np.random.randint(sep-self.fwhm/2,sep+self.fwhm/2,1)[0]
            t = np.random.choice(360,1)[0]
            f = np.random.uniform(self.frange[0], self.frange[1])
            fl_th_dis_ann.append([d,t,f])

        # Multiprocessing: Compute S/N values for all injections
        res = Parallel(n_jobs=self.nproc, verbose=0)(
            delayed(mproc_compute_snr)(self.cube, self.psf, self.pa_rev, self.pxscale,
                                    self.fwhm, self.pceval, inj, eval_mode)
            for inj in fl_th_dis_ann
        )

        
        # Produce a different DataFrames with the results of this injection process
        self.table = pd.DataFrame(res, columns=['X','Y', 'Radius','Angle', 'Flux', 'SNR'])
        self.table_range = self.table[(self.table['SNR']>self.snr_range[0]) & (self.table['SNR']<self.snr_range[1])].reset_index()
        self.table_lower = self.table[self.table['SNR']<self.snr_range[0]].reset_index()
        self.table_upper = self.table[self.table['SNR']>self.snr_range[1]].reset_index()
        
        # Compute metrics through the new DataFrames
        self.rate             = len(self.table_range)/len(self.table)
        self.rate_lower       = len(self.table_lower)/len(self.table)
        self.rate_upper       = len(self.table_upper)/len(self.table)
        self.desired_mean     = (self.snr_range[1]+self.snr_range[0])/2
        hist_values, x_values = np.histogram(self.table['SNR'], bins=30)
        self.max_snr_bin      = x_values[np.argmax(hist_values)]
        self.diff_peak        = self.max_snr_bin-self.desired_mean


        # Compute the curve fit between the injected fluxes and their S/N values 
        p = np.polyfit(self.table['Flux'], self.table['SNR'], 2)
        f = np.poly1d(p)
        xnew = np.linspace(np.min(self.table['Flux']), np.max(self.table['Flux']), 1000)
        ynew = f(xnew) 


        # In case a minimum number of injections lies within the S/N range, a new range is proposed.
        if len(self.table_range)>20:

            # Most injections below the S/N range: double the fluxes
            if self.rate_upper<0.1 and self.rate_lower>0.5:
                self.frange = [self.frange[0]*2, self.frange[1]*2]
                self.n=0
                self.m+=1

            # Most injections above the S/N range: halve the fluxes
            elif self.rate_lower<0.1 and self.rate_upper>0.5:
                self.frange = [self.frange[0]/2, self.frange[1]/2]
                self.n=0
                self.m+=1

            # Otherwise, read the fluxes of the S/N limits on the curve fit
            else:
                closest_index_to_low  = min(range(len(ynew)), 
                                            key=lambda i: abs(ynew[i] - self.snr_range[0]))
                closest_index_to_high = min(range(len(ynew)), 
                                            key=lambda i: abs(ynew[i] - self.snr_range[1]))

                if closest_index_to_low != closest_index_to_high:
                    self.frange = [np.round(xnew[closest_index_to_low],2), 
                                   np.round(xnew[closest_index_to_high],2)]
                else:
                    self.frange = [np.min(self.table_range['Flux'])/2, 
                                   np.max(self.table_range['Flux'])*2]
            
        else:
            if self.rate_upper > self.rate_lower:
                self.frange = [self.frange[0]-(self.frange[0]/2), self.frange[1]-(self.frange[1]/2)]
            if self.rate_upper < self.rate_lower:
                self.frange = [self.frange[0]+(self.frange[0]/2), self.frange[1]+(self.frange[1]/2)]


        if plot:
            fig, axs = plt.subplots(1, 3, figsize=(12, 4))

            axs[0].set_title('S/N distributions of injections')
            axs[0].hist(self.table['SNR'], bins=30, color='cyan', edgecolor='black', 
                        label='All injections')
            axs[0].hist(self.table_range['SNR'], bins=30, color='r', edgecolor='black', 
                        label='Within S/N')
            if self.eval_mode == 'pca':
                axs[0].set_xlabel('Retrieved S/N over ADI-PCA frame (pc='+str(self.pceval)+')')
            if self.eval_mode =='mean':
                axs[0].set_xlabel('Retrieved S/N over ADI-Median frame')
            axs[0].set_ylabel('# injections')
            axs[0].set_xlim(np.min(self.table['SNR']),np.max(self.table['SNR']))
            axs[0].set_ylim(0,np.max(hist_values)+3)
            axs[0].vlines(x=self.snr_range[0], ymin=0, ymax=np.max(hist_values)+3, color='k', 
                          linestyle='--', label='S/N range')
            axs[0].vlines(x=self.snr_range[1], ymin=0, ymax=np.max(hist_values)+3, color='k', 
                          linestyle='--')
            axs[0].legend()

            axs[1].set_title('Injection coordinates')
            axs[1].imshow(self.cube[0], cmap='gray', alpha=0.6)
            axs[1].scatter(self.table['X'], self.table['Y'], c='cyan', s=6, edgecolors='black', 
                           linewidth=1, alpha=0.7, label='All injections')
            axs[1].scatter(self.table_range['X'], self.table_range['Y'], c='r', s=6, 
                           edgecolors='black', linewidth=1, alpha=0.7, label='Within S/N')
            axs[1].set_xlabel('x (px)')
            axs[1].set_ylabel('y (px)')
            axs[1].text(self.cube[0].shape[0]*0.05, self.cube[0].shape[0]*0.95, 
                        'Inclusion rate = '+str(np.round(self.rate*100,1))+'%', 
                        color='white', fontsize=11)
            axs[1].legend()

            axs[2].set_title('S/N - Flux relation')
            axs[2].scatter(self.table['Flux'], self.table['SNR'], c='cyan', s=6, edgecolors='black', 
                           linewidth=1, alpha=0.7, label='All injections')
            axs[2].scatter(self.table_range['Flux'], self.table_range['SNR'], c='r', s=6, 
                           edgecolors='black', linewidth=1, alpha=0.7, label='Within S/N')
            axs[2].plot(xnew,ynew, color='k', linewidth=2, alpha=0.8, zorder=0, label='Curve fit')
            axs[2].set_xlabel('Flux (ADU)')
            if self.eval_mode == 'pca':
                axs[2].set_ylabel('Retrieved S/N over ADI-PCA frame (pc='+str(self.pceval)+')')
            if self.eval_mode =='mean':
                axs[2].set_ylabel('Retrieved S/N over ADI-Median frame')
            axs[2].legend()

            plt.tight_layout()

            if self.save:
                plt.savefig(self.save+'/flux_range_'+str(int(sep/self.fwhm))+'lambdaD.png', dpi=300)
                plt.close()
            else:
                plt.show()
                plt.close()

   
        

    def run(self, sep=2):

        '''
            The main routine. It executes the working flow of the class and returns the 
            last flux range that was evaluated (the one whose inclusion rate and S/N peak 
            satisfied the stopping criteria, or the last one tried if the iteration limit 
            is reached).
        '''

        # Compute initial range
        self.cx, self.cy = vip.var.frame_center(self.cube[0])
        mean,std,_,_ = vip.stats.cube_basic_stats(self.cube, region='annulus', radius=self.fwhm/2, 
                                                  xy=(self.cx,self.cy), 
                                                  inner_radius=sep-(self.fwhm/2), 
                                                  size=self.fwhm, plot=False, full_output=True)
        init_flux  = np.round(np.mean(mean),2)
        self.sigma = np.round(np.mean(std),2)

        x = self.snr_range[1]/self.snr_range[0]

        fluxmin = self.snr_range[0]*init_flux-7*self.sigma
        fluxmax = x*self.snr_range[0]*init_flux+15*self.sigma

        if fluxmin<0:
            fluxmin=0

        r = [fluxmin, fluxmax]
        self.frange = np.copy(r)

        self.diff_peak, self.rate = 1, 0
        self.n=0
        self.m=0
 
        # Correct bias: n counts the refinements of the current range and m the times 
        # the range has been doubled or halved
        self.diff_peaks, self.rates, self.uprates, self.lowrates= [],[],[],[]
        while np.abs(self.diff_peak)>0.7 or self.rate<0.5:

            if self.n>5 or self.m>4:
                break

            if self.n ==0:
                self.test_frange(sep, 3*self.ninj, plot=self.plot, eval_mode=self.eval_mode)
            else:
                self.test_frange(sep, self.ninj, plot=self.plot, eval_mode=self.eval_mode)
     
            
            self.rates.append(np.round(np.abs(self.rate),2))
            self.uprates.append(np.round(np.abs(self.rate_upper),2))
            self.lowrates.append(np.round(np.abs(self.rate_lower),2))
            self.diff_peaks.append(np.round(self.diff_peak,2))
            self.n+=1

        return self.frange_tested
