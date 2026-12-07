#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"
__all__ = ['detection_threshold']


import time
import datetime
import numpy as np 
import vip_hci as vip
from hciplot import plot_frames
from .utils import (compute_fwhm, normalize, pca_space, residual_cube, annulus_samples, 
                    patch_fits)


class detection_threshold:

    """
        Python object for the NA-SODINN exoplanet detection algorithm (Cantero et al. 2026).

        Description
        -----------
        This class estimates the F1-score detection threshold of each annulus of a noise 
        regime from the confidence map already computed by the predictor, and produces 
        the binary detection map of the regime. For each annulus, synthetic cubes with one 
        injected companion of random flux and position are scored by the model, and the 
        F1-score curve over a grid of thresholds is averaged over the synthetic cubes. The 
        threshold at the maximum of the mean curve is the one of the annulus.

        It is the step-by-step version of the analysis done by the predictor with 
        'threshold=True' (which uses two companions per synthetic cube).

        Parameters
        ----------
        detmap : numpy 2D array
            Confidence map of the regime.
        fluxes : list
            Flux range of the injections of each annulus of the regime, as estimated 
            by the generator.
        npix_eval : integer
            Minimum number of pixels of a blob to count as a detection.
        thr_range : tuple
            (first, last, step) of the grid of thresholds.
        thr_ninj_ann : integer
            Number of synthetic cubes per annulus.
    """

    # Number of companions injected in each synthetic cube
    ninj_cube = 1


    def __init__(self, cube, pa, psf, pxscale, regime, patch_size, pc_range, model, detmap,
                 fluxes, foldername, maxvar, nfr_seq, npix_eval=1, thr_range=(0.05,1,0.01),
                 thr_ninj_ann=20, add_snr=True, fwhm=False, nproc=6, verbose=True):
        
        self.model      = model
        self.regime     = regime
        self.cube       = cube
        self.pa         = pa
        self.pa_rev     = pa*(-1)
        self.psf        = psf
        if fwhm:
            self.fwhm = fwhm
        else:
            self.fwhm = compute_fwhm(self.psf)
        self.pxscale    = pxscale
        self.patch_size = patch_size
        self.pc_range   = pc_range
        self.foldername = foldername
        self.nproc      = nproc
        self.variance   = maxvar
        self.nfr_seq    = nfr_seq
        self.add_snr    = add_snr
        self.franges    = fluxes
        self.npix_eval  = npix_eval
        self.verbose    = verbose
        self.list_thr   = np.arange(thr_range[0],thr_range[1],thr_range[2])
        self.thr_ninj_ann = thr_ninj_ann
        self.detmap     = detmap

        if pc_range:
            self.pclist = np.arange(pc_range[0], pc_range[1], pc_range[2])
        else:
            if len(self.regime)>1:
                self.pclist = pca_space(self.cube, 
                                        self.regime[0]*self.fwhm, 
                                        self.regime[-1]*self.fwhm, 
                                        self.variance, self.nfr_seq)
            if len(self.regime)==1:
                self.pclist = pca_space(self.cube, 
                                        self.regime[0]*self.fwhm, 
                                        (self.regime[0]+1)*self.fwhm, 
                                        self.variance, self.nfr_seq)        

        if self.verbose:
            print('pclist = ', self.pclist)


    def f1_score(self):
        # Precision = TP / (TP + FP)
        precision = self.tps / (self.tps + self.fps)
        
        # Recall = TP / (TP + FN)
        recall = self.tps / (self.tps + self.fns)
        
        # F1 score = 2 * (Precision * Recall) / (Precision + Recall)
        f1_scores = 2 * (precision * recall) / (precision + recall)
        
        # Handle case where both precision and recall are zero to avoid division by zero
        f1_scores[np.isnan(f1_scores)] = 0
        
        return f1_scores


    def tps_comput(self, seq):
        # Number of detections along the grid of thresholds, forced not to increase with 
        # the threshold (a blob that splits at a higher threshold is not a new detection)
        result = [seq[0]]
        for i in range(1, len(seq)):
            result.append(min(result[i-1], seq[i]))
        return np.array(result)


    def apply_model(self, mlar_inf, snr_inf):

        '''
            Scores of the model for a set of inference samples.
        '''

        mlar_inf = mlar_inf.reshape(mlar_inf.shape + (1,))
        if self.add_snr:
            scores = self.model.predict([mlar_inf, snr_inf], verbose=False)
        else:
            scores = self.model.predict([mlar_inf], verbose=False)
        return np.array(scores).flatten()


    def f1_analysis(self):

        self.cx, self.cy = vip.var.frame_center(self.cube[0])
        self.thresholded_map = np.copy(self.detmap)

        self.f1s_curves_regime=[]
        self.opt_thr_annulus=[]
        self.scores_regime=[]
        self.injection_fluxes_regime=[]
        self.scores_injections_regime=[]

        for k in range(len(self.regime)): 

            sep = self.regime[k]
            frange = self.franges[k]
            if self.verbose:
                print('Annulus: ', str(sep))
                print('Flux range: ', str(frange))
            
            theta = np.random.choice(359,self.thr_ninj_ann)
            rad   = np.random.choice(np.arange(sep*self.fwhm-self.fwhm/2,
                                               sep*self.fwhm+self.fwhm/2,1),self.thr_ninj_ann)
            flux  = np.random.uniform(frange[0], frange[1], self.thr_ninj_ann)

            self.f1s_annulus=[]
            self.scores_ann=[]
            self.injection_fluxes=[]
            self.scores_injections=[]
            for t, r, f in zip(theta, rad, flux):

                self.injection_fluxes.append(f)

                if self.verbose:
                    print('\t (sep, theta, rad, flux) = ', (sep, t, r, np.round(f, 2)))
                cubefc, yx_fc = vip.fm.cube_inject_companions(self.cube, self.psf, self.pa_rev, 
                                                              flevel=f, rad_dists=r, 
                                                              plsc=self.pxscale, theta=t, 
                                                              n_branches=self.ninj_cube, 
                                                              verbose=False, full_output=True)
                xy_inj = [(y, x) for (x, y) in yx_fc][0]

                # Compute annular-PCA residual cube 
                res_cube = residual_cube(cubefc, self.pa_rev, self.fwhm, r, self.pclist, self.nproc)

                # Compute all pixels in the annulus whose patch fits inside the frame
                x_inf, y_inf = vip.var.get_annulus_segments(data= cubefc[0], 
                                                            inner_radius=r-self.fwhm/2, 
                                                            width=self.fwhm, nsegm=1, mode='ind')[0]
                mask = patch_fits(x_inf, y_inf, self.patch_size, cubefc[0].shape)
                x_inf, y_inf = x_inf[mask], y_inf[mask]
                
                # MLAR sequences and S/N curves, normalized and scored by the model
                mlar_inf, snr_inf = annulus_samples(res_cube, self.fwhm, self.pclist, 
                                                    self.patch_size, x_inf, y_inf, self.nproc)
                mlar_inf = normalize(mlar_inf, mode='slice')
                scores = self.apply_model(mlar_inf, snr_inf)
                self.scores_ann.append(scores)

                # Fill the map with inference values
                detmap = np.zeros_like(self.cube[0])
                for i in range(len(scores)):
                    x = x_inf[i]
                    y = y_inf[i]
                    detmap[y][x] = scores[i]
                    if x==int(xy_inj[0]) and y==int(xy_inj[1]):
                        self.scores_injections.append(scores[i])

                detections, fps, binmaps = vip.metrics.compute_binary_map(detmap, self.list_thr, 
                                                                          tuple(xy_inj), self.fwhm, 
                                                                          npix=self.npix_eval, 
                                                                          overlap_threshold=0.1,
                                                                          max_blob_fact=2,
                                                                          plot=False, debug=False)

                self.tps = self.tps_comput(detections)
                self.fns = self.ninj_cube - self.tps
                self.fps = np.array(fps)

                self.f1s_annulus.append(self.f1_score())

            self.injection_fluxes_regime.append(self.injection_fluxes)
            self.scores_injections_regime.append(self.scores_injections)
            self.scores_regime.append(self.scores_ann)

            # Threshold of the annulus: the highest threshold at the maximum of the mean F1 curve
            mean_f1_curve = np.mean(self.f1s_annulus,axis=0)
            indices = np.where(mean_f1_curve == np.max(mean_f1_curve))[0]
            opt_threshold = self.list_thr[indices[-1]]
            if self.verbose:
                print('\t Optimal threshold = ', np.round(opt_threshold, 4))

            # Binary map of the annulus
            x_ann, y_ann = vip.var.get_annulus_segments(data= self.cube[0], 
                                                        inner_radius=sep*self.fwhm-self.fwhm/2, 
                                                        width=self.fwhm, nsegm=1, 
                                                        mode='ind')[0]
            for (i,j) in zip(x_ann, y_ann):
                px_confidence = self.detmap[i][j]
                self.thresholded_map[i][j] = 1 if px_confidence>=opt_threshold else 0

            if self.verbose:
                plot_frames((self.detmap,self.thresholded_map), cmap=('ds9cool', 'gray'), 
                            vmin=(0,0), vmax=(1,1), colorbar=(True, False), 
                            circle=((self.cx,self.cy),(self.cx,self.cy)), 
                            circle_radius=(sep*self.fwhm-self.fwhm/2,sep*self.fwhm+self.fwhm/2), 
                            label=('Confidence map', 'Threshold map'))
            
            self.f1s_curves_regime.append(mean_f1_curve)
            self.opt_thr_annulus.append(opt_threshold)


    def run(self):

        start = time.time()
        ctime = datetime.datetime.now()
        timenow = ctime.strftime("%H:%M:%S")
        datenow = ctime.strftime("%Y-%m-%d")

        self.regname = 'reg_'+str(self.regime[0])+'_'+str(self.regime[-1])

        if self.verbose:
            print(19*'--')
            msg = '\033[1mThresholder\033[0m running ({}-{} λ/D regime)'.format(self.regime[0], 
                                                                                    self.regime[-1])
            print(msg)
            print('Starting time: '+str(datenow)+' ('+str(timenow)+')')
            print(19*'--')

        self.f1_analysis()

        end = time.time()
        proc_time = np.round(int(end-start)/60, 2)
        if self.verbose:
            print('Execution time: '+str(proc_time)+' min.\n')
