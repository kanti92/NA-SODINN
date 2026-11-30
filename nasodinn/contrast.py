#! /usr/bin/env python

__author__ = "Mariam Sabalbal, Carles Cantero Mitjans"
__all__ = ['contrast_curve']

import time
import datetime
from skimage.draw import disk
import math
import numpy as np 
import vip_hci as vip
from hciplot import plot_frames
from vip_hci.config.utils_conf import pool_map, iterable
from .utils import (compute_fwhm, mproc_snr, mproc_crop, normalize, plot_random_sequences, 
                    pca_space, mproc_rescube)
from .predictor import predict 


class contrast_curve:

    def __init__(self, cube, pa, psf, psfn, model, ini_flux, regime, fwhm, pxscale, detmap, 
                 patch_size, maxvar, nfr_seq, pc_range, completeness=0.9, n_fc=20, list_thr=0.9,  
                 foldername='./test', nproc=6):
        self.model    = model
        self.regime   = regime
        self.cube     = cube
        self.pa       = pa
        self.psf      = psf
        self.psfn     = psfn
        self.pxscale  = pxscale
        self.detmap   = detmap
        if fwhm:
            self.fwhm = fwhm
        else:
            self.fwhm = compute_fwhm(self.psf)
        self.patch_size = patch_size
        self.pc_range = pc_range
        self.maxvar    = maxvar
        self.nfr_seq   = nfr_seq
        self.foldername = foldername
        self.completeness = completeness
        self.n_fc = n_fc
        self.thresholds = np.concatenate(list_thr)
        self.ini_flux = ini_flux
        self.nproc = nproc
        if pc_range:
            self.pclist = np.arange(pc_range[0], pc_range[1], pc_range[2])
        else:
            if len(self.regime)>1:
                self.pclist = pca_space(self.cube, 
                                        self.regime[0]*self.fwhm, 
                                        self.regime[-1]*self.fwhm, 
                                        self.maxvar, self.nfr_seq)
            if len(self.regime)==1:
                self.pclist = pca_space(self.cube, 
                                        self.regime[0]*self.fwhm, 
                                        (self.regime[0]+1)*self.fwhm, 
                                        self.maxvar, self.nfr_seq)        

        """
        newvar = np.copy(self.maxvar)
        while len(self.pclist)<self.nfr_seq: 
            newvar = newvar+0.002
            self.pclist = pca_space(self.cube, 
                                    self.regime[0]*self.fwhm, 
                                    self.regime[-1]*self.fwhm, 
                                    newvar, self.nfr_seq)
        """    
        print('pclist = ', self.pclist)



    def mproc_inference(self, sep, az, flux, threshold=0.9, npixs=1):

        # Injection
        cubefc, yx_fc = vip.fm.cube_inject_companions(self.cube, self.psfn, self.pa, flevel=flux, 
                                                      rad_dists=sep, plsc=self.pxscale, 
                                                      theta=az/self.n_fc*360, n_branches=1,
                                                      verbose=False, full_output=True)
        # Coordinates of injection
        y_fc, x_fc = yx_fc[0]


        # Map to fill
        detmap = np.zeros_like(self.cube[0])

        m=True
        if m:
            #print('starting man')
            res = pool_map(7, mproc_rescube, cubefc, self.pa, self.fwhm, sep, iterable(self.pclist))
            #print('rescube = ', np.array(res).shape)
            res_cube = np.array(res)
        else:
            # Compute annular-PCA residual cube with non-reversed parallactic angles
            res_cube=[]
            for pc in self.pclist:
                ann  = vip.psfsub.pca_annulus(cubefc, self.pa, pc, annulus_width=3*self.fwhm, 
                                            r_guess=sep, imlib='opencv', interpolation='lanczos4', 
                                            nproc=7)
                res_cube.append(ann)
            res_cube = np.array(res_cube)


        # Compute all pixels in the annulus
        self.x_inf, self.y_inf = vip.var.get_annulus_segments(data= self.cube[0], 
                                                              inner_radius=sep-self.fwhm/2, 
                                                              width=self.fwhm, nsegm=1, 
                                                              mode='ind')[0]
        
        # Compute MLAR sequences by cropping square patches
        mlar_inf = pool_map(1, mproc_crop, res_cube, self.patch_size, iterable(self.x_inf), 
                            iterable(self.y_inf))

        # Compute S/N curves by computing the S/N
        pcs=[]
        snr_inf =[]
        for pc in range(len(self.pclist)):
            #print(pc)
            res = pool_map(1, mproc_snr, res_cube, self.fwhm, pc, iterable(self.x_inf), 
                           iterable(self.y_inf))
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
            x = self.x_inf[i]
            y = self.y_inf[i]
            detmap[y][x] = scores[i]

        #plot_frames((cubefc[0], detmap), show_center=True

   
        sodinn_binary=vip.metrics.compute_binary_map(detmap, [threshold], (x_fc, y_fc), self.fwhm, 
                                                     npix=npixs,overlap_threshold=0.7, 
                                                     max_blob_fact=2,plot=False,
                                                     debug=False)
            
            
        return sodinn_binary[0][0],sodinn_binary[1][0]
    

    def run(self):

        ctime = datetime.datetime.now()
        timenow = ctime.strftime("%H:%M:%S")
        datenow = ctime.strftime("%Y-%m-%d")

        self.regname = 'reg_'+str(self.regime[0])+'_'+str(self.regime[-1])

        print(19*'--')
        msg = '\033[1mContrast \033[0m running ({}-{} \u03BB/D regime)'.format(self.regime[0], 
                                                                                self.regime[-1])
        
        print(msg)
        print('Starting time: '+str(datenow)+' ('+str(timenow)+')')
        print(19*'--')

        


        ######################### START COMPUTATION #############################

        #if (100*self.completeness)%(100/self.n_fc)>0:
        #    self.n_fc=int(100/math.gcd(int(100*self.completeness), 100))

        print('Optimal detetion thresholds: ', self.thresholds)
        print('Number of azimuths: ', self.n_fc)
        print('Completeness: ', self.completeness)


        # Pixel indexes of PSF and PSFn
        idx_psfn = vip.var.get_annulus_segments(self.psfn,0,round((self.fwhm)/2),1)
        idx_psf  = vip.var.get_annulus_segments(self.psf,0,round((self.fwhm)/2),1)

        # Scaling factor to compute the final contrast
        sum_psf  = self.psf[idx_psf[0][0], idx_psf[0][1]].sum()
        sum_psfn = self.psfn[idx_psfn[0][0], idx_psfn[0][1]].sum()
        scaling_factor = sum_psf/sum_psfn
        print('Sum PSF = ', sum_psf)
        print('Sum PSFn = ', sum_psfn)
        print('Scaling factor = ', scaling_factor)
        print('')

        # Lists to fill
        self.ccurve = np.zeros((len(self.regime)))
        self.fcurve = np.zeros((len(self.regime)))

        print('Ini flux = ', self.ini_flux)
        ini_flux_in = np.copy(self.ini_flux)

        # Start the loop to compute contrast per annulus
        for k in range(0,len(self.regime)):

            sep   = self.regime[k]
            print('Annulus: ', sep)
            print('Optimal theshold: ', self.thresholds[k])
            print('Initial flux: ', self.ini_flux[k])

            # Updating flux
            if k ==0:
                level = self.ini_flux[k]
            else:
                level = level*0.95

            # List to save values
            pos_detect=[] 
            close=[]
            todetect = round(self.completeness*self.n_fc)
            it=1
            detected=0
            min_fluxes=[]
            max_fluxes=[]


            # Initial loop
            while detected!=todetect:

                pos_detect=[] 

                if it>10 and len(close)==0:
                    level = 0 
                    break

                if len(close)>0 and it>6:
                    level = np.min(close)
                    detected = todetect
                    break

                start = time.time()
                for az in range(0,self.n_fc):
                    detections, fps =  self.mproc_inference(sep*self.fwhm, az, level, 
                                                            self.thresholds[k], 1)
                    if detections>0 and fps==0:
                        pos_detect.append(az) 
                end = time.time()

                detected = len(pos_detect)

                diff = detected-todetect

                print(f"\tit: {it} Flux: {np.round(level, 3)} Time: {np.round((end-start)/60)} min. "
                      f"To detect: {todetect} / Detected: {detected} / Injections: {self.n_fc}")
                #print('Close: ', str(close))
                
                # If the flux is very close...
                if np.abs(diff)==1:
                    close.append(level)

                # If the flux is low
                if diff>0:
                    max_fluxes.append(level)
                    level=level*0.5
                    if it>2 and len(min_fluxes)!=0:
                        while level<=np.max(min_fluxes):
                            level= level*1.2
                        while level>=np.min(max_fluxes):
                            level= level*0.98
                if diff<0:
                    min_fluxes.append(level)
                    level=level*1.5
                    if it>2 and len(max_fluxes)!=0:
                        while level>=np.min(max_fluxes):
                            level= level*0.8
                        while level<=np.max(min_fluxes):
                            level= level*1.1

                if diff==0:
                    level= level*0.99
                    
                it+=1

            # Precision loop for positive differences
            if diff>0:
                todetect = round(self.completeness*self.n_fc)
                it=0
                while diff>0:
                    pos_detect=[] 
                    start = time.time()
                    for az in range(0,int(self.n_fc)):
                        detections, fps =  self.mproc_inference(sep*self.fwhm, az, level, 
                                                                self.thresholds[k], 1)
                        if detections>0 and fps==0:
                            pos_detect.append(az) 

                    end = time.time()
                    detected = len(pos_detect)
                    diff = len(pos_detect)-todetect
                    print(f"\tFlux**: {np.round(level, 3)} Diff: {diff} "
                      f"To detect: {todetect} / Detected: {detected} / Injections: {self.n_fc}")
                    if diff>0:
                        level = level*0.96
                    it+=1
                    if it>7:
                        break

            # Precision loop for negative differences
            if diff<0:
                todetect = round(self.completeness*self.n_fc)
                it=0
                while diff<0:
                    pos_detect=[] 
                    start = time.time()
                    for az in range(0,int(self.n_fc)):
                        detections, fps =  self.mproc_inference(sep*self.fwhm, az, level, 
                                                                self.thresholds[k], 1)
                        if detections>0 and fps==0:
                            pos_detect.append(az) 

                    end = time.time()
                    detected = len(pos_detect)
                    diff = len(pos_detect)-todetect
                    print(f"\tFlux***: {np.round(level, 3)} Diff: {diff} "
                      f"To detect: {todetect} / Detected: {detected} / Injections: {self.n_fc}")
                    if diff<0:
                        level = level*1.05
                    it+=1
                    if it>7:
                        break

            # Precision loop for NO differences
            if diff==0:
                todetect = round(self.completeness*self.n_fc)
                it=0
                while diff==0:
                    pos_detect=[] 
                    start = time.time()
                    for az in range(0,int(self.n_fc)):
                        detections, fps =  self.mproc_inference(sep*self.fwhm, az, level, 
                                                                self.thresholds[k], 1)
                        if detections>0 and fps==0:
                            pos_detect.append(az) 

                    end = time.time()
                    detected = len(pos_detect)
                    diff = len(pos_detect)-todetect
                    print(f"\tFlux*: {np.round(level, 2)} Diff: {diff} "
                      f"To detect: {todetect} / Detected: {detected} / Injections: {self.n_fc}")
                    if diff==0:
                        level = level*0.98
                    it+=1
                    if it>7:
                        break


            print('\tContrast: ', level/scaling_factor)
            self.ccurve[k]=float(level/scaling_factor)
            self.fcurve[k]=level
            np.save(self.foldername+'/Detection_map/contrast_ann_'+str(sep)+'_.npy', float(level/scaling_factor))

        

