#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"
__all__ = ['predict']

import time
import datetime
import numpy as np 
import vip_hci as vip
from vip_hci.config.utils_conf import pool_map, iterable
from .utils import (compute_fwhm, mproc_crop_rescube, mproc_snr, mproc_crop, normalize, plot_random_sequences, pca_space)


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
                 maxvar, nfr_seq, add_snr=True, fwhm=False,nproc=2):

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



 

        

    def c_inference_ann(self, sep=2):
    
        '''
        Function that is used to generate C- sequences (noise) given an annulus and PC range. 
        Here, we do not used data augmentation techniques. This method is basically used to 
        produce C- sequences at inference time.
        '''
        
        #print('rescube')
        # Compute annular-PCA residual cube with non-reversed parallactic angles
        res_cube=[]
        for pc in self.pclist:
            ann  = vip.psfsub.pca_annulus(self.cube, self.pa, pc, annulus_width=3*self.fwhm, 
                                          r_guess=sep, imlib='opencv', interpolation='lanczos4', 
                                          nproc=1)
            res_cube.append(ann)
        res_cube = np.array(res_cube)
        
        # Compute all pixels in the annulus
        self.x_inf, self.y_inf = vip.var.get_annulus_segments(data= self.cube[0], inner_radius=sep-self.fwhm/2, 
                                                              width=self.fwhm, nsegm=1, mode='ind')[0]

        #print('mlar')
        # Multiprocessing: Compute MLAR sequences by cropping square patches
        self.mlar_inf = pool_map(1, mproc_crop, res_cube, self.patch_size, iterable(self.x_inf), iterable(self.y_inf))

        #print('Snr curves')
        # Multiprocessing: Compute S/N curves by computing the S/N
        pcs=[]
        self.snr_inf =[]
        for pc in range(len(self.pclist)):
            #print(pc)
            res = pool_map(1, mproc_snr, res_cube, self.fwhm, pc, iterable(self.x_inf), iterable(self.y_inf))
            pcs.append(res)
        for i in range(len(pcs[0])):
            Bi = [sublist[i] for sublist in pcs]
            self.snr_inf.append(Bi)

        # Transform to numpy arrays
        self.mlar_inf = np.array(self.mlar_inf)
        self.snr_inf  = np.array(self.snr_inf)

        #plot_random_sequences(n=10, mlar=tuple(self.mlar_inf))

        #print(self.mlar_inf.shape)
        #print(self.snr_inf.shape)

        '''
        # Multiprocessing: For each pixel, crop a square patch  
        res = pool_map(1, mproc_crop_rescube, res_cube, self.fwhm, self.pclist, 
                       self.patch_size, iterable(self.x_inf), iterable(self.y_inf))

        self.mlar_inf = [row[0] for row in res]
        self.snr_inf  = np.array([row[1] for row in res])
        '''

        # Normalize all patch sequences for inference
        self.mlar_inf = normalize(np.array(self.mlar_inf), mode='slice')



    def run(self):

        start = time.time()
        ctime = datetime.datetime.now()
        timenow = ctime.strftime("%H:%M:%S")
        datenow = ctime.strftime("%Y-%m-%d")

        self.regname = 'reg_'+str(self.regime[0])+'_'+str(self.regime[-1])

        print(19*'--')
        msg = '\033[1mPredictor\033[0m running ({}-{} \u03BB/D regime)'.format(self.regime[0], 
                                                                                self.regime[-1])
        print(msg)
        print('Starting time: '+str(datenow)+' ('+str(timenow)+')')
        print(19*'--')

        self.detmap = np.zeros_like(self.cube[0])
        self.detections_mlar=[]
        self.detections_snr =[]
        self.detections_xy=[]
        for sep in self.regime:

            ann_det =0

            # Generate MLAR structure per pixel
            self.c_inference_ann(sep*self.fwhm)

            # Reshape
            self.mlar_inf = self.mlar_inf.reshape(self.mlar_inf.shape[0], self.mlar_inf.shape[1], 
                                                  self.mlar_inf.shape[2], self.mlar_inf.shape[3], 1)    
            self.snr_inf  = self.snr_inf.reshape(self.snr_inf.shape[0], self.snr_inf.shape[1])

            # Apply model
            if self.add_snr:
                scores = self.model.predict([self.mlar_inf, self.snr_inf], verbose=False)
            else:
                scores = self.model.predict([self.mlar_inf], verbose=False)
            scores = np.array(scores).flatten()
        
            for i in range(len(scores)):
                x = self.x_inf[i]
                y = self.y_inf[i]

                self.detmap[y][x] = scores[i]

                
                if scores[i]>0.5:
                    ann_det+=1
                    self.detections_mlar.append(self.mlar_inf[i].reshape(self.mlar_inf[i].shape[:-1]))
                    self.detections_snr.append(self.snr_inf[i])
                    self.detections_xy.append((y,x))

            print(str(sep) + ' \u03BB/D:')
            print('\t Pixels to predict: ', len(self.x_inf))
            print('\t Pixel >50% confidence: ', ann_det)

        vip.fits.write_fits(fitsfilename=self.foldername+'/Detection_map/mlar_detections_'+str(self.regname)+'.fits', array=np.array(self.detections_mlar))
        vip.fits.write_fits(fitsfilename=self.foldername+'/Detection_map/snr_detections_'+str(self.regname)+'.fits', array=np.array(self.detections_snr))
        vip.fits.write_fits(fitsfilename=self.foldername+'/Detection_map/xy_detections_'+str(self.regname)+'.fits', array=np.array(self.detections_xy))

        end = time.time()
        proc_time = np.round(int(end-start)/60, 2)
        print('Execution time: '+str(proc_time)+' min.\n')
                
