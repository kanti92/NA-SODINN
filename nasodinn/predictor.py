#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"
__all__ = ['predict']

import time
import datetime
import numpy as np 
import pandas as pd
import vip_hci as vip
import math
from scipy.stats import kurtosis, skew
import matplotlib.pyplot as plt 
from hciplot import plot_frames
from vip_hci.config.utils_conf import pool_map, iterable
from joblib import Parallel, delayed
from .utils import (compute_fwhm, mproc_crop_rescube, mproc_snr, mproc_crop, normalize, 
                    plot_random_sequences, pca_space)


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
        model : h5 file
            Keras trained model 
        pc_range : list
            List of three integers defining the PCA space. The first integer is the first 
            principal component (PC), 
            the second integer the last PC, and the thrird integer the spacing between PCs.
        regime : list
            List of integers defining the angular separations (in lambda/D units) for 
            flux estimation.
        patch_size : float
            Size of the square patch to crop in lambda/D units.
        nproc : integer
            Number of CPU cores for multiprocessing. Default is nproc=1.
        
    """

    def __init__(self, cube, pa, psf, pxscale, regime, patch_size, pc_range, model, foldername, 
                 maxvar, nfr_seq, franges, add_snr=True, fwhm=False, nproc=2, threshold=False, 
                 thr_range=(0.05,1,0.01), thr_ninj_ann=20, verbose=True):

        self.model      = model
        self.regime     = regime
        print('Regime: ', str(regime))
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
        self.threshold = threshold
        self.list_thr   = np.arange(thr_range[0],thr_range[1],thr_range[2])
        self.thr_ninj_ann = thr_ninj_ann
        self.franges    = franges
        print('Franges: ', str(franges))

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
        '''
        newvar = np.copy(self.variance)
        while len(self.pclist)<self.nfr_seq: 
            newvar = newvar+0.002
            self.pclist = pca_space(self.cube, 
                                    self.regime[0]*self.fwhm, 
                                    self.regime[-1]*self.fwhm, 
                                    newvar, self.nfr_seq)
        '''
            
        print('pclist = ', self.pclist)



    def f1_score(self):
        # Precision and recall
        precision = self.tps / (self.tps + self.fps)
        recall = self.tps / (self.tps + self.fns)

        # F1-score
        f1_scores = 2 * (precision * recall) / (precision + recall)

        # Manejar divisiones por cero
        f1_scores[np.isnan(f1_scores)] = 0
        
        return f1_scores

        

    def c_inference_ann(self, cube, sep=2, reverse_pa=None):
    
        '''
        Function that is used to generate C- sequences (noise) given an annulus and PC range. 
        Here, we do not used data augmentation techniques. This method is basically used to 
        produce C- sequences at inference time.
        '''
        
        #print('rescube')
        # Compute annular-PCA residual cube with non-reversed parallactic angles
        res_cube=[]
        for pc in self.pclist:
            if reverse_pa:
                ann  = vip.psfsub.pca_annulus(cube, self.pa*(-1), pc, annulus_width=3*self.fwhm, 
                                            r_guess=sep, imlib='opencv', interpolation='lanczos4', 
                                            nproc=1)
            else:
                ann  = vip.psfsub.pca_annulus(cube, self.pa, pc, annulus_width=3*self.fwhm, 
                                        r_guess=sep, imlib='opencv', interpolation='lanczos4', 
                                        nproc=1)
            res_cube.append(ann)
        res_cube = np.array(res_cube)
        
        # Compute all pixels in the annulus
        self.x_inf, self.y_inf = vip.var.get_annulus_segments(data= cube[0], 
                                                              inner_radius=sep-self.fwhm/2, 
                                                              width=self.fwhm, nsegm=1, 
                                                              mode='ind')[0]
        
        # Filter out pixels too close to the frame border to fit a patch
        frame_size = cube[0].shape[0]  # assumes square frame
        half = self.patch_size // 2
        mask = ((self.x_inf - half) >= 0) & ((self.x_inf + half) < frame_size) & \
            ((self.y_inf - half) >= 0) & ((self.y_inf + half) < frame_size)
        self.x_inf = self.x_inf[mask]
        self.y_inf = self.y_inf[mask]

        #print('mlar')
        # Multiprocessing: Compute MLAR sequences by cropping square patches
        # mlar_inf = pool_map(1, mproc_crop, res_cube, self.patch_size, iterable(self.x_inf), 
        #                          iterable(self.y_inf))
        mlar_inf = Parallel(n_jobs=1)(
            delayed(mproc_crop)(res_cube, self.patch_size, xi, yi)
            for xi, yi in zip(self.x_inf, self.y_inf)
        )

        #print('Snr curves')
        # Multiprocessing: Compute S/N curves by computing the S/N
        pcs=[]
        snr_inf =[]
        for pc in range(len(self.pclist)):
            #print(pc)
            # res = pool_map(1, mproc_snr, res_cube, self.fwhm, pc, iterable(self.x_inf), 
            #                iterable(self.y_inf))
            res = Parallel(n_jobs=1)(
                delayed(mproc_snr)(res_cube, self.fwhm, pc, xi, yi)
                for xi, yi in zip(self.x_inf, self.y_inf)
            )
            pcs.append(res)
        for i in range(len(pcs[0])):
            Bi = [sublist[i] for sublist in pcs]
            snr_inf.append(Bi)

        # Transform to numpy arrays
        mlar_inf = np.array(mlar_inf)
        snr_inf  = np.array(snr_inf)

        # Normalize all patch sequences for inference
        mlar_inf = normalize(np.array(mlar_inf), mode='slice')

        return mlar_inf, snr_inf


    def tps_comput(self, seq):
        result = [seq[0]]  # Mantener el primer valor
        for i in range(1, len(seq)):
            result.append(min(result[i-1], seq[i]))  # Asegurar que no aumente
        return np.array(result)



    def run(self):

        start = time.time()
        ctime = datetime.datetime.now()
        timenow = ctime.strftime("%H:%M:%S")
        datenow = ctime.strftime("%Y-%m-%d")

        self.regname = 'reg_'+str(self.regime[0])+'_'+str(self.regime[-1])

        if self.verbose:
            print(19*'--')
            msg = '\033[1mPredictor\033[0m running ({}-{} \u03BB/D regime)'.format(self.regime[0], 
                                                                                    self.regime[-1])
            print(msg)
            print('Starting time: '+str(datenow)+' ('+str(timenow)+')')
            print(19*'--')

        self.detmap = np.zeros_like(self.cube[0])
        self.thrmap_f1 = np.zeros_like(self.cube[0])
        self.thrmap_fdr = np.zeros_like(self.cube[0])
        self.thrmap = np.zeros_like(self.cube[0])
        
        self.detections_mlar=[]
        self.detections_snr =[]
        self.detections_xy=[]
        self.f1_curves=[]
        self.tpr_curves=[]
        self.fdr_curves=[]
        self.optimal_threshold_list=[]

        for sep_idx, sep in enumerate(self.regime):

            ann_det =0

            # Generate MLAR structure per pixel
            mlar_inf, snr_inf = self.c_inference_ann(self.cube, sep*self.fwhm, None)

            # Reshape
            mlar_inf = mlar_inf.reshape(mlar_inf.shape[0], mlar_inf.shape[1], 
                                                  mlar_inf.shape[2], mlar_inf.shape[3], 1)    
            snr_inf  = snr_inf.reshape(snr_inf.shape[0], snr_inf.shape[1])

            # Apply model
            if self.add_snr:
                scores = self.model.predict([mlar_inf, snr_inf], verbose=False)
            else:
                scores = self.model.predict([mlar_inf], verbose=False)
            scores = np.array(scores).flatten()
        
            columns = ['index', 'confidence', 'xcoord', 'ycoord']
            self.predictions_list = []
            for i in range(len(scores)):
                x = self.x_inf[i]
                y = self.y_inf[i]

                self.detmap[y][x] = scores[i]

                prediction = {'index':i,
                                'confidence':scores[i],
                                'xcoord':x,
                                'ycoord':y
                                }

                self.predictions_list.append(prediction)

                
                if scores[i]>0.5:
                    ann_det+=1
                

            self.predictions_df = pd.DataFrame(self.predictions_list)
            #print(self.predictions_df)
                    

            if self.verbose: 
                print(str(sep) + ' \u03BB/D:')
                print('\t Pixels to predict: ', len(self.x_inf))
                print('\t Pixel >50% confidence: ', ann_det)
    


            if self.threshold:

                def part(cubefc, r, xy_inj_1, xy_inj_2, reverse_pa=None):

                    # For each injection, we need to create a new detection map
                    detmap_injections = np.zeros_like(self.cube[0])

                    # Produce inference samples for that annulus
                    mlar_inf_inj, snr_inf_inj = self.c_inference_ann(cubefc, r, reverse_pa)
                    mlar_inf_inj = mlar_inf_inj.reshape(mlar_inf_inj.shape[0], mlar_inf_inj.shape[1], 
                                                        mlar_inf_inj.shape[2], mlar_inf_inj.shape[3], 1)    
                    snr_inf_inj  = snr_inf_inj.reshape(snr_inf_inj.shape[0], snr_inf_inj.shape[1])

                    # Inference
                    if self.add_snr:
                        scores = self.model.predict([mlar_inf_inj, snr_inf_inj], verbose=False)
                    else:
                        scores = self.model.predict([mlar_inf_inj], verbose=False)

                    scores = np.array(scores).flatten()

                    # Fill detetion map with the scores
                    for score_idx in range(len(scores)):
                        x = self.x_inf[score_idx]
                        y = self.y_inf[score_idx]
                        detmap_injections[y][x] = scores[score_idx]


                    # Compute TPs, FPs, and FNs
                    detections, fps, binmaps = vip.metrics.compute_binary_map(detmap_injections, 
                                                                              self.list_thr, 
                                                                              [xy_inj_1, xy_inj_2], 
                                                                              self.fwhm, 
                                                                              npix=1, 
                                                                              overlap_threshold=0.1,
                                                                              max_blob_fact=2,
                                                                              plot=False, 
                                                                              debug=False)
                    
                    self.tps = self.tps_comput(detections)
                    self.fns = np.array([2 - item for item in self.tps])
                    self.fps = np.array(fps)

                    # Compute F1 score, TPR, and FDR
                    f1 = self.f1_score()
    
                    tpr = np.array(self.tps) / (np.array(self.tps) + np.array(self.fns)) 
                    tpr = [0 if math.isnan(x) else x for x in tpr]

                    fdr = np.array(self.fps) / (np.array(self.fps) + np.array(self.tps))
                    fdr = [0 if math.isnan(x) else x for x in fdr]

                    return f1, tpr, fdr


                # Select flux range for the annulus
                frange = self.franges[sep_idx]

                # Generate lists of flux and position of injections for that annulus (Reversed PA)
                theta = np.random.choice(359,self.thr_ninj_ann)
                rad   = np.random.choice(np.arange(sep*self.fwhm-self.fwhm/2,
                                                  sep*self.fwhm+self.fwhm/2,1),
                                                  self.thr_ninj_ann)
                flux  = np.random.choice(np.arange(frange[0]-frange[0]*0.5,frange[1],0.03),
                                         self.thr_ninj_ann)
                
                # Generate lists of flux and position of injections for that annulus (Non-Reversed PA)
                theta_nr = np.random.choice(359,int(self.thr_ninj_ann*0.5))
                rad_nr   = np.random.choice(np.arange(sep*self.fwhm-self.fwhm/2,
                                                  sep*self.fwhm+self.fwhm/2,1),
                                                  int(self.thr_ninj_ann*0.5))
                flux_nr  = np.random.choice(np.arange(frange[0]-frange[0]*0.5,frange[1],0.03),
                                         int(self.thr_ninj_ann*0.5))

                f1s_annulus=[]
                fps_annulus=[]

                # Loop over the injections (Reversed PA)
                for t, r, f in zip(theta, rad, flux):
                    cubefc, yx_fc = vip.fm.cube_inject_companions(self.cube, self.psf, self.pa*(-1), 
                                                                  flevel=f, rad_dists=r, 
                                                                  plsc=self.pxscale, theta=t, 
                                                                  n_branches=2, verbose=False, 
                                                                  full_output=True)
                    xy_inj_1 = [(y, x) for (x, y) in yx_fc][0]
                    xy_inj_2 = [(y, x) for (x, y) in yx_fc][1]

                    f1, tpr, fdr = part(cubefc, r, xy_inj_1, xy_inj_2, reverse_pa=True)

                    f1s_annulus.append(f1)
                    fps_annulus.append(fdr)
                
                # Loop over the injections (Non-Reversed PA)
                for t, r, f in zip(theta_nr, rad_nr, flux_nr):
                    cubefc, yx_fc = vip.fm.cube_inject_companions(self.cube, self.psf, self.pa, 
                                                                  flevel=f, rad_dists=r, 
                                                                  plsc=self.pxscale, theta=t, 
                                                                  n_branches=2, verbose=False, 
                                                                  full_output=True)
                    xy_inj_1 = [(y, x) for (x, y) in yx_fc][0]
                    xy_inj_2 = [(y, x) for (x, y) in yx_fc][1]

                    f1, tpr, fdr = part(cubefc, r, xy_inj_1, xy_inj_2, reverse_pa=False)

                    f1s_annulus.append(f1)
                    fps_annulus.append(fdr)


                mean_f1_curve = np.mean(f1s_annulus, axis=0)
                mean_fps_curve = np.mean(fps_annulus, axis=0)

                prop_f1 = np.sum(mean_f1_curve == float(1)) / mean_f1_curve.size
                prop_fdr = np.sum(mean_fps_curve == float(0)) / mean_fps_curve.size
                if prop_f1 > 0.9:
                    print('Proportion of F1=1:', prop_f1)
                    print('Proportion of FDR=0:', prop_fdr)
                    theta = np.random.choice(359,int(self.thr_ninj_ann*0.5))
                    rad   = np.random.choice(np.arange(sep*self.fwhm-self.fwhm/2,
                                                    sep*self.fwhm+self.fwhm/2,1),
                                            int(self.thr_ninj_ann*0.5))
                    flux  = np.random.choice(np.arange(frange[0]-frange[0]*0.8,
                                                       frange[1]-frange[1]*0.5,
                                                       0.03),
                                            int(self.thr_ninj_ann*0.5))
                    for t, r, f in zip(theta, rad, flux):
                        cubefc, yx_fc = vip.fm.cube_inject_companions(self.cube, self.psf, self.pa*(-1), 
                                                                    flevel=f, rad_dists=r, 
                                                                    plsc=self.pxscale, theta=t, 
                                                                    n_branches=2, verbose=False, 
                                                                    full_output=True)
                        xy_inj_1 = [(y, x) for (x, y) in yx_fc][0]
                        xy_inj_2 = [(y, x) for (x, y) in yx_fc][1]

                        f1, tpr, fdr = part(cubefc, r, xy_inj_1, xy_inj_2, reverse_pa=True)

                        f1s_annulus.append(f1)
                        fps_annulus.append(fdr)

                    mean_f1_curve = np.mean(f1s_annulus, axis=0)
                    mean_fps_curve = np.mean(fps_annulus, axis=0)
    


                
                plt.figure(figsize=(7, 5))  
                plt.title(f'F-score Analysis for Annulus {sep} lambda/D')  
                plt.plot(self.list_thr, mean_f1_curve, label='F1-score', linewidth=2)
                plt.plot(self.list_thr, mean_fps_curve, label='FDR', linewidth=2)
                plt.xlabel('Confidence Threshold')
                plt.ylabel('Metric score')
                plt.ylim(0, 1.1)
                plt.xlim(0, 1)
                plt.legend(loc='lower right')
                plt.savefig(self.foldername+'/Detection_map/f1analysis_ann'+str(sep)+'.png', 
                            dpi=300, bbox_inches='tight')
                #plt.show()  
                
                self.f1_curves.append(mean_f1_curve)
                self.fdr_curves.append(mean_fps_curve)

             
                # Look for maximum and minimum indices for F1 and FDR curves respectively
                self.indices_f1  = np.where(mean_f1_curve == np.max(mean_f1_curve))[0]
                self.indices_fdr = np.where(mean_fps_curve == np.min(mean_fps_curve))[0]

                if isinstance(self.indices_f1, np.ndarray) and isinstance(self.indices_fdr, np.ndarray):
                    min_fdr_threshold = self.list_thr[self.indices_fdr[0]]
                    higher_f1_threshold = self.list_thr[self.indices_f1[-1]]
                    opt_threshold = higher_f1_threshold

                # if there is only one index
                else:
                    opt_threshold = self.list_thr[self.indices_f1]

                opt_threshold = np.round(opt_threshold,4)

                self.optimal_threshold_list.append(opt_threshold)


                

                self.predictions_df_f1 = self.predictions_df[self.predictions_df['confidence'] >= opt_threshold]

 

                self.ndet_thr_f1 = len(self.predictions_df_f1)


                if self.verbose:
                    print('\t Thr opt F1: ', str(opt_threshold))
                    print('\t Pixel detections with F1: ', self.ndet_thr_f1)

 
                x_ann, y_ann = vip.var.get_annulus_segments(data= self.cube[0], 
                                                            inner_radius=sep*self.fwhm-self.fwhm/2, 
                                                            width=self.fwhm, nsegm=1, 
                                                            mode='ind')[0]

                for idx in range(len(x_ann)):
                    x = x_ann[idx]
                    y = y_ann[idx]
                    px_confidence = self.detmap[x][y]

                    if px_confidence>opt_threshold:
                        self.thrmap[x][y]=1
                    else:
                        self.thrmap[x][y]=0

                    if px_confidence>(min_fdr_threshold+min_fdr_threshold*0.2):
                        self.thrmap_fdr[x][y]=1
                    else:
                        self.thrmap_fdr[x][y]=0

                    if px_confidence>higher_f1_threshold:
                        self.thrmap_f1[x][y]=1
                    else:
                        self.thrmap_f1[x][y]=0

                #plot_frames((self.detmap, self.thrmap_f1, self.thrmap_fdr), 
                #            label=('Detection map','F1 lower Map', 'FDR Map'), 
                #            vmin=0, vmax=1, cmap=('viridis','gray','gray'))

                for index, row in self.predictions_df_f1.iterrows():
                    mlar = mlar_inf[int(row['index'])].reshape(mlar_inf[int(row['index'])].shape[:-1])
                    self.detections_mlar.append(mlar)
                    snr = snr_inf[int(row['index'])]
                    self.detections_snr.append(snr)
                    xy=(row['ycoord'],row['xcoord'])
                    self.detections_xy.append(xy)

                    '''
                    print('Detection at XY='+str(xy)+':')
                    text= tuple(f'S/N={np.round(i,1)}' for i in snr)
                    plot_frames(mlar, label=text, axis=False, horsp=0.1, colorbar=False, 
                                vmin=0, vmax=1, label_size=35)
                    '''
            