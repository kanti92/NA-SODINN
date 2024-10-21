#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"
__all__ = ['detection_threshold']


import time
import datetime
import numpy as np 
import matplotlib.pyplot as plt 
import vip_hci as vip
from hciplot import plot_frames
from vip_hci.config.utils_conf import pool_map, iterable
from .utils import (compute_fwhm, mproc_crop_rescube, mproc_snr, 
                    mproc_crop, normalize, plot_random_sequences, mproc_compute_rescube_injection, 
                    pca_space)


class detection_threshold:

    def __init__(self, cube, pa, psf, pxscale, regime, patch_size, pc_range, model, 
                 fluxes, foldername, maxvar, nfr_seq, npix_eval=1, thr_range=(0.05,1,0.01),
                 thr_ninj_ann=20, add_snr=True, fwhm=False,nproc=2, verbose=True):
        
        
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

        newvar = np.copy(self.variance)
        while len(self.pclist)<self.nfr_seq: 
            newvar = newvar+0.002
            self.pclist = pca_space(self.cube, 
                                    self.regime[0]*self.fwhm, 
                                    self.regime[-1]*self.fwhm, 
                                    newvar, self.nfr_seq)
            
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




    def drop_real_companions(self, plot=True):

        '''
        This routine detects companions that are above 5-sigma and remove them 
        by estimating their flux.
        '''

        self.cube_free = np.copy(self.cube)

        frame = vip.psfsub.pca_annular(self.cube_free, self.pa, radius_int=0, fwhm=self.fwhm, 
                                       asize=self.fwhm, n_segments=1, ncomp=7, verbose=False, 
                                       nproc=self.nproc)
        
        yy, xx = vip.metrics.detection(frame,fwhm=self.fwhm, psf=self.psf, debug=False, mode='log', 
                                       bkg_sigma=5, matched_filter=False, verbose=False, plot=False)
        
        cx,cy = vip.var.frame_center(self.cube_free[0])

        print('Planets detected: ', str(len(yy)))


        if yy is not 0:

            for xp,yp in zip(xx,yy):

                print('\tRemoving planet at (x,y)=(',str(xp)+', '+str(yp)+')')
                r, _ = vip.var.cart_to_pol(x=xp, y=yp, cx=cx, cy=cy)

                # Compute maximum PC we can extract from the data
                svd = vip.psfsub.SVDecomposer(self.cube_free, mode='annular', inrad=r-1.5*self.fwhm, 
                                              outrad=r+1.5*self.fwhm, verbose=False)
                table = svd.get_cevr(plot=False)
                maxpc = np.max(table['ncomp'])

                # Compute optimal PC where the companion's S/N is maximum
                res = vip.psfsub.pca_grid(self.cube_free, self.pa, fwhm=self.fwhm, 
                                          range_pcs=(1,maxpc,1), source_xy=(xp, yp), 
                                          mode='annular', annulus_width=3*self.fwhm, imlib='opencv', 
                                          full_output=True, plot=False, verbose=False)
                _, _, _, pc_opt = res
                
                # Estimate astrometry and photometry of the companion using optimal PC
                rad, theta, flux = vip.fm.firstguess(self.cube_free, self.pa, self.psf, ncomp=pc_opt, 
                                                    planets_xy_coord=[(xp,yp)], fwhm=self.fwhm, 
                                                    f_range=None, annulus_width=3*self.fwhm, 
                                                    aperture_radius=2, imlib='opencv', simplex=True, 
                                                    plot=False, verbose=False, save=False)
                
                coordinates = [rad[0], theta[0], flux[0]]
                
                # Remove companion using estimates
                self.cube_free = vip.fm.cube_planet_free(coordinates, self.cube_free, self.pa, 
                                                         self.psf, imlib='opencv')
                
            # Compute again PCA residual frame for comparison
            frame_free = vip.psfsub.pca_annular(self.cube_free, self.pa, radius_int=0, 
                                                fwhm=self.fwhm, asize=self.fwhm, n_segments=1, 
                                                ncomp=pc_opt, verbose=False, nproc=self.nproc)

            if plot:
                plot_frames((frame, frame_free), colorbar_label='Flux (ADU)',
                            label=('Before removing companions', 'After removing companions'))
        else:
            if self.verbose:
                print('No companions detected.')




    def f1_analysis(self, plot=False):

        self.f1s_curves_regime=[]
        self.opt_thr_annulus=[]
        for i in range(len(self.regime)): 

            sep = self.regime[i]
            frange = self.franges[i]
            
            theta = np.random.choice(359,self.thr_ninj_ann)
            rad   = np.random.choice(np.arange(sep*self.fwhm-self.fwhm/2,
                                               sep*self.fwhm+self.fwhm/2,1),self.thr_ninj_ann)
            flux  = np.random.choice(np.arange(frange[0],frange[1],0.03),self.thr_ninj_ann)

            self.f1s_annulus=[]
            for t, r, f in zip(theta, rad, flux):

                detmap = np.zeros_like(self.cube_free[0])

                print('(sep, theta, rad, flux) = ', (sep, t,r,f))
                cubefc, yx_fc = vip.fm.cube_inject_companions(self.cube_free, self.psf, self.pa, 
                                                              flevel=f, rad_dists=r, 
                                                              plsc=self.pxscale, theta=t, 
                                                              n_branches=3, verbose=False, 
                                                              full_output=True)
                xy_inj = [(y, x) for (x, y) in yx_fc]


                # Compute annular-PCA residual cube 
                res_cube=[]
                for pc in self.pclist:
                    ann  = vip.psfsub.pca_annulus(cubefc, self.pa, pc, annulus_width=3*self.fwhm, 
                                                  r_guess=r, imlib='opencv', 
                                                  interpolation='lanczos4', nproc=7)
                    res_cube.append(ann)
                res_cube = np.array(res_cube)

                # Compute all pixels in the annulus
                x_inf, y_inf = vip.var.get_annulus_segments(data= cubefc[0], 
                                                            inner_radius=r-self.fwhm/2, 
                                                            width=self.fwhm, nsegm=1, mode='ind')[0]
                
                # Compute MLAR sequences by cropping square patches
                mlar_inf = pool_map(1, mproc_crop, res_cube, self.patch_size, 
                                    iterable(x_inf), iterable(y_inf))
                
                # Compute S/N curves by computing the S/N
                pcs=[]
                snr_inf =[]
                for pc in range(len(self.pclist)):
                    res = pool_map(1, mproc_snr, res_cube, self.fwhm, pc, iterable(x_inf), 
                                   iterable(y_inf))
                    pcs.append(res)
                for i in range(len(pcs[0])):
                    Bi = [sublist[i] for sublist in pcs]
                    snr_inf.append(Bi)

                # Transform to numpy arrays
                mlar_inf = np.array(mlar_inf)
                snr_inf  = np.array(snr_inf)

                # Normalize all patch sequences for inference
                mlar_inf = normalize(np.array(mlar_inf), mode='slice')

                # Reshaping data to model format
                mlar_inf = mlar_inf.reshape(mlar_inf.shape[0], mlar_inf.shape[1], 
                                            mlar_inf.shape[2], mlar_inf.shape[3], 1)    
                snr_inf  = snr_inf.reshape(snr_inf.shape[0], snr_inf.shape[1])

                # Predict class for all generated data
                scores = self.model.predict([mlar_inf, snr_inf], verbose=False)
                scores = np.array(scores).flatten()

                # Fill the map with inference values
                for i in range(len(scores)):
                    x = x_inf[i]
                    y = y_inf[i]
                    detmap[y][x] = scores[i]
            
                plot_frames(detmap, circle=tuple(xy_inj), circle_radius=self.fwhm)

                detections, fps, binmaps = vip.metrics.compute_binary_map(detmap, self.list_thr, 
                                                                          tuple(xy_inj), self.fwhm, 
                                                                          npix=self.npix_eval, 
                                                                          overlap_threshold=0.1,
                                                                          max_blob_fact=2,
                                                                          plot=False, debug=False)

                self.tps = np.array([min(item, 3) for item in detections])
                self.fns = np.array([3 - item for item in self.tps])
                self.fps = np.array(fps)

                f1 = self.f1_score()

                if plot:
                    plt.plot(self.list_thr, self.tps, label='TPs')
                    plt.plot(self.list_thr, self.fns, label='FNs')
                    plt.plot(self.list_thr, self.fps, label='FPs')
                    plt.plot(self.list_thr, f1, label='F1')
                    plt.legend()
                    plt.show()
                self.f1s_annulus.append(f1)

            mean_f1_curve = np.mean(self.f1s_annulus,axis=0)
            opt_threshold = self.list_thr[np.argmax(mean_f1_curve)]

            self.f1s_curves_regime.append(mean_f1_curve)
            self.opt_thr_annulus.append(opt_threshold)

            if plot:
                plt.plot(self.list_thr, mean_f1_curve, label=str(sep)+' \u03BB/D')
                plt.ylabel('Mean F1-score')
                plt.xlabel('Confidence threshold')
                plt.legend()
                plt.show()



        



    def run(self):

        start = time.time()
        ctime = datetime.datetime.now()
        timenow = ctime.strftime("%H:%M:%S")
        datenow = ctime.strftime("%Y-%m-%d")

        self.regname = 'reg_'+str(self.regime[0])+'_'+str(self.regime[-1])

        print(19*'--')
        msg = '\033[1mThresholder\033[0m running ({}-{} \u03BB/D regime)'.format(self.regime[0], 
                                                                                self.regime[-1])
        print(msg)
        print('Starting time: '+str(datenow)+' ('+str(timenow)+')')
        print(19*'--')


        self.drop_real_companions()

        self.f1_analysis()
   

        

           
                



