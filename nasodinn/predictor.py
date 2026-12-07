#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"
__all__ = ['predict']

import time
import datetime
import numpy as np 
import pandas as pd
import vip_hci as vip
import matplotlib.pyplot as plt 
from .utils import (compute_fwhm, normalize, pca_space, residual_cube, annulus_samples, 
                    patch_fits)


class predict:

    """
        Python object for the NA-SODINN exoplanet detection algorithm (Cantero et al. 2023). 
        
        Description
        -----------
        This class is designed to accomplish the inference process of NA-SODINN. Given a 
        noise regime and its associated NA-SODINN trained model, the class generates the 
        data according to the training standards, and applies the trained model. This
        generates a detection map only for this noise regime in which each pixel indicates 
        the model confidence of detection. This confidence value ranges 
        from 0 (no confidence) to 1 (maximum confidence).

        If 'threshold' is True, the F1-score detection threshold of each annulus is also 
        estimated from synthetic cubes with two injected companions (Cantero et al. 2026), 
        and the binary detection maps are produced.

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
        model : Keras model
            NA-SODINN trained model of the regime.
        pc_range : list
            List of three integers defining the PCA space. The first integer is the first 
            principal component (PC), the second integer the last PC (excluded), and the 
            third integer the spacing between PCs.
        regime : list
            List of integers defining the angular separations (in lambda/D units) of the 
            noise regime.
        patch_size : integer
            Size of the square patch to crop in pixels.
        franges : list
            Flux range of the injections of each annulus of the regime, as estimated 
            by the generator.
        thr_range : tuple
            (first, last, step) of the grid of thresholds for the F1 analysis.
        thr_ninj_ann : integer
            Number of synthetic cubes per annulus for the F1 analysis.
        nproc : integer
            Number of CPU cores for multiprocessing. Default is nproc=1.
        
    """

    # Number of companions injected in each synthetic cube of the F1 analysis
    ninj_cube = 2


    def __init__(self, cube, pa, psf, pxscale, regime, patch_size, pc_range, model, foldername, 
                 maxvar, nfr_seq, franges, add_snr=True, fwhm=False, nproc=2, threshold=False, 
                 thr_range=(0.05,1,0.01), thr_ninj_ann=20, verbose=True):

        self.model      = model
        self.regime     = regime
        self.cube       = cube
        self.pa         = pa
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
        self.verbose    = verbose
        self.threshold  = threshold
        self.list_thr   = np.arange(thr_range[0],thr_range[1],thr_range[2])
        self.thr_ninj_ann = thr_ninj_ann
        self.franges    = franges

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
            print('Regime: ', str(regime))
            print('Flux ranges: ', str(franges))
            print('pclist = ', self.pclist)


    def f1_score(self):
        # Precision and recall
        precision = self.tps / (self.tps + self.fps)
        recall = self.tps / (self.tps + self.fns)

        # F1-score
        f1_scores = 2 * (precision * recall) / (precision + recall)

        # Handle divisions by zero
        f1_scores[np.isnan(f1_scores)] = 0
        
        return f1_scores


    def c_inference_ann(self, cube, sep=2, reverse_pa=False):
    
        '''
        Function that is used to generate C- sequences (noise) given an annulus and PC range. 
        Here, we do not used data augmentation techniques. This method is basically used to 
        produce C- sequences at inference time. It sets self.x_inf and self.y_inf with the 
        coordinates of the pixels of the annulus whose patch fits inside the frame.
        '''

        # Compute annular-PCA residual cube
        pa = self.pa*(-1) if reverse_pa else self.pa
        res_cube = residual_cube(cube, pa, self.fwhm, sep, self.pclist, self.nproc)
        
        # Compute all pixels in the annulus
        self.x_inf, self.y_inf = vip.var.get_annulus_segments(data= cube[0], 
                                                              inner_radius=sep-self.fwhm/2, 
                                                              width=self.fwhm, nsegm=1, 
                                                              mode='ind')[0]
        
        # Filter out pixels too close to the frame border to fit a patch
        mask = patch_fits(self.x_inf, self.y_inf, self.patch_size, cube[0].shape)
        self.x_inf = self.x_inf[mask]
        self.y_inf = self.y_inf[mask]

        # Multiprocessing: MLAR sequences and S/N curves of all the pixels
        mlar_inf, snr_inf = annulus_samples(res_cube, self.fwhm, self.pclist, self.patch_size, 
                                            self.x_inf, self.y_inf, self.nproc)

        # Normalize all patch sequences for inference
        mlar_inf = normalize(mlar_inf, mode='slice')

        return mlar_inf, snr_inf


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


    def tps_comput(self, seq):
        # Number of detections along the grid of thresholds, forced not to increase with 
        # the threshold (a blob that splits at a higher threshold is not a new detection)
        result = [seq[0]]
        for i in range(1, len(seq)):
            result.append(min(result[i-1], seq[i]))
        return np.array(result)


    def f1_injections(self, sep, ninj, flux_range, reverse_pa):

        '''
            F1-score and FDR curves of 'ninj' synthetic cubes of the annulus 'sep' (lambda/D), 
            each with two companions of random flux (within 'flux_range') and position.
        '''

        theta = np.random.choice(359, ninj)
        rad   = np.random.choice(np.arange(sep*self.fwhm-self.fwhm/2,
                                           sep*self.fwhm+self.fwhm/2,1), ninj)
        flux  = np.random.uniform(flux_range[0], flux_range[1], ninj)
        pa    = self.pa*(-1) if reverse_pa else self.pa

        f1s, fdrs = [], []
        for t, r, f in zip(theta, rad, flux):
            cubefc, yx_fc = vip.fm.cube_inject_companions(self.cube, self.psf, pa, 
                                                          flevel=f, rad_dists=r, 
                                                          plsc=self.pxscale, theta=t, 
                                                          n_branches=self.ninj_cube, 
                                                          verbose=False, full_output=True)
            xy_inj = [(y, x) for (x, y) in yx_fc]

            # Produce inference samples for that annulus and score them
            mlar_inf_inj, snr_inf_inj = self.c_inference_ann(cubefc, r, reverse_pa)
            scores = self.apply_model(mlar_inf_inj, snr_inf_inj)

            # Fill the detection map of the synthetic cube with the scores
            detmap_injections = np.zeros_like(self.cube[0])
            for score_idx in range(len(scores)):
                x = self.x_inf[score_idx]
                y = self.y_inf[score_idx]
                detmap_injections[y][x] = scores[score_idx]

            # Compute TPs, FPs, and FNs
            detections, fps, binmaps = vip.metrics.compute_binary_map(detmap_injections, 
                                                                      self.list_thr, 
                                                                      xy_inj, 
                                                                      self.fwhm, 
                                                                      npix=1, 
                                                                      overlap_threshold=0.1,
                                                                      max_blob_fact=2,
                                                                      plot=False, 
                                                                      debug=False)
            self.tps = self.tps_comput(detections)
            self.fns = self.ninj_cube - self.tps
            self.fps = np.array(fps)

            # Compute F1 score and FDR
            f1  = self.f1_score()
            fdr = self.fps / (self.fps + self.tps)
            fdr = np.nan_to_num(fdr, nan=0)

            f1s.append(f1)
            fdrs.append(fdr)

        return f1s, fdrs


    def run(self):

        start = time.time()
        ctime = datetime.datetime.now()
        timenow = ctime.strftime("%H:%M:%S")
        datenow = ctime.strftime("%Y-%m-%d")

        self.regname = 'reg_'+str(self.regime[0])+'_'+str(self.regime[-1])

        if self.verbose:
            print(19*'--')
            msg = '\033[1mPredictor\033[0m running ({}-{} λ/D regime)'.format(self.regime[0], 
                                                                                    self.regime[-1])
            print(msg)
            print('Starting time: '+str(datenow)+' ('+str(timenow)+')')
            print(19*'--')

        self.detmap = np.zeros_like(self.cube[0])
        self.thrmap_f1 = np.zeros_like(self.cube[0])
        self.thrmap_fdr = np.zeros_like(self.cube[0])
        
        self.detections_mlar=[]
        self.detections_snr =[]
        self.detections_xy=[]
        self.f1_curves=[]
        self.fdr_curves=[]
        self.optimal_threshold_list=[]

        for sep_idx, sep in enumerate(self.regime):

            # Generate MLAR structure per pixel and apply the model
            mlar_inf, snr_inf = self.c_inference_ann(self.cube, sep*self.fwhm)
            scores = self.apply_model(mlar_inf, snr_inf)
        
            self.predictions_list = []
            for i in range(len(scores)):
                x = self.x_inf[i]
                y = self.y_inf[i]
                self.detmap[y][x] = scores[i]
                self.predictions_list.append({'index':i, 'confidence':scores[i], 
                                              'xcoord':x, 'ycoord':y})
            self.predictions_df = pd.DataFrame(self.predictions_list)

            if self.verbose: 
                print(str(sep) + ' λ/D:')
                print('\t Pixels to predict: ', len(self.x_inf))
                print('\t Pixel >50% confidence: ', int(np.sum(scores>0.5)))

            if self.threshold:

                # Select flux range for the annulus
                frange = self.franges[sep_idx]
                flux_range = (frange[0]*0.5, frange[1])

                # Synthetic cubes with reversed and non-reversed parallactic angles
                f1s_annulus, fdrs_annulus = self.f1_injections(sep, self.thr_ninj_ann, 
                                                               flux_range, reverse_pa=True)
                f1s, fdrs = self.f1_injections(sep, int(self.thr_ninj_ann*0.5), 
                                               flux_range, reverse_pa=False)
                f1s_annulus += f1s
                fdrs_annulus += fdrs

                mean_f1_curve = np.mean(f1s_annulus, axis=0)
                mean_fdr_curve = np.mean(fdrs_annulus, axis=0)

                # If the companions are too easy to detect, add fainter injections
                prop_f1 = np.sum(mean_f1_curve == float(1)) / mean_f1_curve.size
                if prop_f1 > 0.9:
                    if self.verbose:
                        print('\t Proportion of F1=1: {}, adding fainter injections'.format(prop_f1))
                    f1s, fdrs = self.f1_injections(sep, int(self.thr_ninj_ann*0.5), 
                                                   (frange[0]*0.2, frange[1]*0.5), reverse_pa=True)
                    f1s_annulus += f1s
                    fdrs_annulus += fdrs
                    mean_f1_curve = np.mean(f1s_annulus, axis=0)
                    mean_fdr_curve = np.mean(fdrs_annulus, axis=0)

                if self.foldername:
                    plt.figure(figsize=(7, 5))  
                    plt.title(f'F-score Analysis for Annulus {sep} lambda/D')  
                    plt.plot(self.list_thr, mean_f1_curve, label='F1-score', linewidth=2)
                    plt.plot(self.list_thr, mean_fdr_curve, label='FDR', linewidth=2)
                    plt.xlabel('Confidence Threshold')
                    plt.ylabel('Metric score')
                    plt.ylim(0, 1.1)
                    plt.xlim(0, 1)
                    plt.legend(loc='lower right')
                    plt.savefig(self.foldername+'/Detection_map/f1analysis_ann'+str(sep)+'.png', 
                                dpi=300, bbox_inches='tight')
                    plt.close()
                
                self.f1_curves.append(mean_f1_curve)
                self.fdr_curves.append(mean_fdr_curve)

                # Optimal threshold: the highest threshold at the maximum of the mean F1 curve. 
                # The FDR map uses the first threshold at the minimum of the mean FDR curve.
                indices_f1  = np.where(mean_f1_curve == np.max(mean_f1_curve))[0]
                indices_fdr = np.where(mean_fdr_curve == np.min(mean_fdr_curve))[0]
                opt_threshold = np.round(self.list_thr[indices_f1[-1]], 4)
                min_fdr_threshold = self.list_thr[indices_fdr[0]]
                self.optimal_threshold_list.append(opt_threshold)

                self.predictions_df_f1 = self.predictions_df[self.predictions_df['confidence'] >= opt_threshold]
                self.ndet_thr_f1 = len(self.predictions_df_f1)

                if self.verbose:
                    print('\t Thr opt F1: ', str(opt_threshold))
                    print('\t Pixel detections with F1: ', self.ndet_thr_f1)

                # Binary maps of the annulus
                x_ann, y_ann = vip.var.get_annulus_segments(data= self.cube[0], 
                                                            inner_radius=sep*self.fwhm-self.fwhm/2, 
                                                            width=self.fwhm, nsegm=1, 
                                                            mode='ind')[0]
                for x, y in zip(x_ann, y_ann):
                    px_confidence = self.detmap[x][y]
                    self.thrmap_f1[x][y]  = 1 if px_confidence>=opt_threshold else 0
                    self.thrmap_fdr[x][y] = 1 if px_confidence>(min_fdr_threshold*1.2) else 0

                # Keep the samples of the detections
                for index, row in self.predictions_df_f1.iterrows():
                    self.detections_mlar.append(mlar_inf[int(row['index'])])
                    self.detections_snr.append(snr_inf[int(row['index'])])
                    self.detections_xy.append((row['ycoord'],row['xcoord']))

        end = time.time()
        proc_time = np.round(int(end-start)/60, 2)
        if self.verbose:
            print('Execution time: '+str(proc_time)+' min.\n')
