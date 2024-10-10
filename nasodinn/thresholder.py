#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"
__all__ = ['threshold']


import time
import datetime
import numpy as np 
import vip_hci as vip
from vip_hci.config.utils_conf import pool_map, iterable
from .utils import (compute_fwhm, mproc_crop_rescube, mproc_snr, 
                    mproc_crop, normalize, plot_random_sequences, mproc_compute_rescube_injection, 
                    pca_space)


class threshold:

    def __init__(self, cube, pa, psf, pxscale, model, regime, patch_size, pc_range, foldername, 
                 maxvar, nfr_seq, add_snr=True, fluxes, fwhm=False,nproc=2):
        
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
        self.frange     = fluxes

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


    def compute_detmap(self, sep, az, flux):

        # Injection
        cubefc, yx_fc = vip.fm.cube_inject_companions(self.cube, self.psfn, self.pa, flevel=flux, 
                                                      rad_dists=sep, plsc=self.pxscale, 
                                                      theta=az/self.n_fc*360, n_branches=1,
                                                      verbose=False, full_output=True)
        # Coordinates of injection
        self.y_fc, self.x_fc = yx_fc[0]


        # Map to fill
        self.detmap = np.zeros_like(self.cube[0])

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
        self.x_inf, self.y_inf = vip.var.get_annulus_segments(data= self.cube[0], inner_radius=sep-self.fwhm/2, 
                                                              width=self.fwhm, nsegm=1, mode='ind')[0]
        
        # Compute MLAR sequences by cropping square patches
        mlar_inf = pool_map(1, mproc_crop, res_cube, self.patch_size, iterable(self.x_inf), iterable(self.y_inf))

        # Compute S/N curves by computing the S/N
        pcs=[]
        snr_inf =[]
        for pc in range(len(self.pclist)):
            #print(pc)
            res = pool_map(1, mproc_snr, res_cube, self.fwhm, pc, iterable(self.x_inf), iterable(self.y_inf))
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
            self.detmap[y][x] = scores[i]




        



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

        self.detmaps=[]
        for sep in self.regime:
            for i in range(n):
                self.compute_detmap()
                self.detmaps.append(self.detmap)
        for map in self.detmaps:
            bmap=vip.metrics.compute_binary_map(map, [threshold], (self.x_fc, self.y_fc), 
                                                self.fwhm, npix=1, overlap_threshold=0.7, 
                                                max_blob_fact=2,plot=False, debug=False)



