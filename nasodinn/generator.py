#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"
__all__ = ['generate']

import platform
import psutil
import vip_hci as vip
import numpy as np 
from vip_hci.config.utils_conf import pool_map, iterable
import time
from .estimator_fluxes import estimate_fluxes
from .utils import (compute_fwhm, mproc_compute_rescube_injection, 
                    normalize, mproc_crop_rescube, mproc_crop, mproc_snr, mproc_shift)


class generate():


    """
        Python object for the NA-SODINN exoplanet detection algorithm (Cantero et al. 2023). 
        
        Description
        -----------
        This class is designed to generate the two class samples C+ and C- in NA-SODINN.
        
        The C+ class is composed of image sequences that contains the planetary signal. A C+ image sequence is the result of: 
        (1) injecting the normalized and cropped PSF in a pixel with coordinates (x,y), 
        (2) applying ADI-PCA post-processing using a range of principal components (PCs) to the cube, which creates a residual 
        cube of PCA post-processed frames (each one with different variance), 
        (3) cropping a square patch around (x,y) in each frame of this residual cube.

        Instead, the C- class are image sequences that only contains residual noise. 
        A C- image sequence is generated as a C+ sequence, but this time without injecting any PSF signature to (x,y).

        For each image sequence, independently of the class, this code also generates the corresponding S/N curve, which is 
        also used for the training.

        The main objective of this class is to generate a highly representative training set for NA-SODINN in 
        the range of selected hyperparameter.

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
        pc_range : list
            List of three integers defining the PCA space. The first integer is the first principal component (PC), 
            the second integer the last PC, and the thrird integer the spacing between PCs.
        regime : list
            List of integers defining the angular separations (in lambda/D units) for flux estimation.
        snr_range : list
            List of two integers defining the S/N range. Default is S/N=[1,3].
        pceval : integer
            Principal component used in ADI-PCA post-processing to compute S/N values. Default is pceval=1.
        ninj : integer
            Number of companions to be injected per annulus for flux range estimation. Default is ninj=400.
        patch_size : float
            Size of the square patch to crop in lambda/D units.
        nseq_ann : integer
            Number of training samples per individual annulus.
        da_rot_rate : float
            Rate of augmented samples by rotation. It should be between 0 and 1. Default is da_rot_rate=0.3.
        da_avg_rate : float
            Rate of augmented samples by averages. It should be between 0 and 1. Default is da_rot_rate=0.5.
        da_shf_rate : float
            Rate of augmented samples by shifts. It should be between 0 and 1. Default is da_rot_rate=0.2.
        nproc : integer
            Number of CPU cores for multiprocessing. Default is nproc=1.
        save : string
            Path to save outputs
        """


    def __init__(self, cube, pa, psf, pxscale, regime, patch_size=2, pc_range=[1,12,1], snr_range=[1,3], 
                 pceval=1, nseq_ann=100, ninj=400, da_rot_rate = 0.3, da_avg_rate = 0.5, da_shf_rate = 0.2, 
                 save=False, nproc=8):


        self.cube        = cube
        self.pa          = pa
        self.pa_rev      = np.array([-1 * x for x in self.pa])
        self.psf         = psf
        self.fwhm        = compute_fwhm(self.psf)
        self.pxscale     = pxscale
        self.patch_size  = patch_size
        self.nproc       = nproc
        self.nseq_ann    = nseq_ann
        self.da_rot_rate = da_rot_rate
        self.da_avg_rate = da_avg_rate
        self.da_shf_rate = da_shf_rate
        self.pc_range    = pc_range
        self.pclist      = np.arange(pc_range[0], pc_range[1], pc_range[2])
        self.regime      = regime
        self.snr_range   = snr_range
        self.pceval      = pceval
        self.ninj        = ninj
        self.save        = save



    def cplus_ann(self, sep=2, frange=None):
    
        '''
            Function that is used to generate C+ sequences (exoplanet) given an annulus, 
            PC range and flux range (previously estimated).
        '''

        # Estimate flux range for this annulus
        if frange:
            self.frange = frange
        else:
            self.frange = estimate_fluxes(self.cube, self.pa, self.psf, self.pxscale, 
                                          self.snr_range, self.regime, self.pceval, 
                                          self.ninj,self.save, self.nproc).run(sep)

        # Compute all pixel coordinates in the annulus
        cx,cy = vip.var.frame_center(self.cube[0])
        x,y = vip.var.get_annulus_segments(data= self.cube[0], inner_radius=sep-self.fwhm/2, 
                                           width=self.fwhm, nsegm=1, mode='ind')[0] 
        
        if self.nseq_ann=='auto':
            nseq_ann = int(len(x)*2)
        else:
            nseq_ann = self.nseq_ann

        # Randomly select pixels 
        xnew, ynew = [],[]
        for i in range(nseq_ann):
            ind = np.random.choice(len(x),1)[0]
            xnew.append(x[ind])
            ynew.append(y[ind])

        # Multiprocessing: For each pixel, inject companion + compute annular-PCA residual cube
        res = pool_map(self.nproc, mproc_compute_rescube_injection, self.cube, self.pa, 
                    self.psf, self.pxscale, self.fwhm, self.pclist, sep, 
                    self.frange, iterable(xnew), iterable(ynew), cx, cy)

        # Multiprocessing: For each residual cube, crop square patch around the injection 
        res = pool_map(self.nproc, mproc_crop_rescube, iterable(res), self.fwhm, self.pclist, 
                       self.patch_size, iterable(xnew), iterable(ynew))
        mlar_ann_cplus = [row[0] for row in res]
        snr_ann_cplus  = [row[1] for row in res]
        
        # Normalize all C+ patch sequences 
        mlar_ann_cplus = normalize(np.array(mlar_ann_cplus), mode='slice')

        return mlar_ann_cplus, snr_ann_cplus
        
        

    def cminus_ann(self, sep=2, original_samples_rate = 0.1, flip_samples_rate=1):

        '''
            Function that is used to generate C- sequences (noise) given an annulus and PC range. 
            Then, the same data augmentation techniques of SODINN paper are used to produce the final 
            data set we will use.
        '''
    
        # Compute all pixels in the annulus
        x,y = vip.var.get_annulus_segments(data= self.cube[0], inner_radius=sep-self.fwhm/2, 
                                           width=self.fwhm, nsegm=1, mode='ind')[0]

        if self.nseq_ann=='auto':
            nseq_ann = int(len(x)*2)
        else:
            nseq_ann = self.nseq_ann


        # SUBGROUP-1 ============================================================================
        # Compute annular-PCA residual cube with non-reversed parallactic angles
        res_cube=[]
        for pc in self.pclist:
            ann  = vip.psfsub.pca_annulus(self.cube, self.pa, pc, annulus_width=3*self.fwhm, 
                                        r_guess=sep, imlib='opencv',interpolation='lanczos4', 
                                        nproc=1)
            res_cube.append(ann)
        res_cube = np.array(res_cube)

        # Randomly grab 10% of pixels in the annulus         
        subset_1_ind = np.random.choice(len(x),int(len(x)*original_samples_rate), replace=False)


        # New method 
        mlar_s1 = pool_map(1, mproc_crop, res_cube, self.patch_size, iterable(x[subset_1_ind]), iterable(y[subset_1_ind]))
        #print(np.array(mlar_s1).shape)
        pcs=[]
        snr_s1 =[]
        for pc in range(len(self.pclist)):
            #print(pc)
            res = pool_map(1, mproc_snr, res_cube, self.fwhm, pc, iterable(x[subset_1_ind]), iterable(y[subset_1_ind]))
            pcs.append(res)
        for i in range(len(pcs[0])):
            Bi = [sublist[i] for sublist in pcs]
            snr_s1.append(Bi)



        '''
        # Multiprocessing: For each pixel, crop a square patch 
        res_subset_1 = pool_map(5, mproc_crop_rescube, res_cube, self.fwhm, self.pclist, 
                                self.patch_size, iterable(x[subset_1_ind]), iterable(y[subset_1_ind]))
        mlar_s1 = [row[0] for row in res_subset_1]
        snr_s1  = [row[1] for row in res_subset_1]
        '''


        # SUBGROUP-2 ============================================================================
        # Compute annular-PCA residual cube with reversed parallactic angles
        res_cube=[]
        for pc in self.pclist:
            ann  = vip.psfsub.pca_annulus(self.cube, self.pa_rev, pc, annulus_width=3*self.fwhm, 
                                        r_guess=sep, imlib='opencv',interpolation='lanczos4', 
                                        nproc=1)
            res_cube.append(ann)
        res_cube = np.array(res_cube)


        # Grab 100% of pixels in the annulus
        subset_2_ind = np.random.choice(len(x),int(len(x)*flip_samples_rate), replace=False)


        # New method 
        mlar_s2 = pool_map(1, mproc_crop, res_cube, self.patch_size, iterable(x[subset_2_ind]), iterable(y[subset_2_ind]))
        #print(np.array(mlar_s2).shape)
        pcs=[]
        snr_s2 =[]
        for pc in range(len(self.pclist)):
            #print(pc)
            res = pool_map(1, mproc_snr, res_cube, self.fwhm, pc, iterable(x[subset_2_ind]), iterable(y[subset_2_ind]))
            pcs.append(res)
        for i in range(len(pcs[0])):
            Bi = [sublist[i] for sublist in pcs]
            snr_s2.append(Bi)

        '''
        # Multiprocessing: For each pixel, crop a square patch 
        res_subset_2 = pool_map(5, mproc_crop_rescube, res_cube, self.fwhm, self.pclist, 
                                self.patch_size, iterable(x[subset_2_ind]), iterable(y[subset_2_ind]))
        mlar_s2 = [row[0] for row in res_subset_2]
        snr_s2  = [row[1] for row in res_subset_2]
        '''

        #print('start augmentation')
        # DATA AUGMENTATION =====================================================================
        # Compute averages of sequences
        mlar_ann_cminus, snr_ann_cminus = [],[]
        for i in range(int(np.round(nseq_ann*self.da_avg_rate))):
            ind_s1 = np.random.choice(len(mlar_s1),1)[0]
            ind_s2 = np.random.choice(len(mlar_s2),2, replace=False)
            mlar_ann_cminus.append(np.mean((mlar_s1[ind_s1], 
                                            mlar_s2[ind_s2[0]], 
                                            mlar_s2[ind_s2[1]]), axis=0))
            snr_ann_cminus.append(np.mean((snr_s1[ind_s1], 
                                           snr_s2[ind_s2[0]], 
                                           snr_s2[ind_s2[1]]), axis=0))

        # Compute rotations of sequences
        for i in range(int(np.round(nseq_ann*self.da_rot_rate))):
            ind = np.random.choice(len(mlar_ann_cminus), 1)[0]
            angle = np.random.choice(360, 1)[0]
            ang_rot  = angle*np.ones(len(mlar_ann_cminus[ind]))
            mlar_rot = vip.preproc.cube_derotate(mlar_ann_cminus[ind], ang_rot, 
                                                 border_mode='reflect', imlib='opencv')
            mlar_ann_cminus.append(mlar_rot)
            snr_ann_cminus.append(snr_ann_cminus[ind])

        # Compute shifts of sequences
        #l=[]
        for i in range(int(np.round(nseq_ann*self.da_shf_rate))):
            ind = np.random.choice(len(mlar_ann_cminus), 1)[0]
            sx, sy = np.random.uniform(low=-(self.fwhm/3), high=self.fwhm/3, size=2)

            '''
            l.append([mlar_ann_cminus[ind], sx, sy])
            snr_ann_cminus.append(snr_ann_cminus[ind])
            '''

            mlar_shift =vip.preproc.cube_shift(cube=mlar_ann_cminus[ind], shift_x=sx, shift_y=sy,
                                            imlib='opencv', border_mode='reflect', nproc=1)

            mlar_ann_cminus.append(mlar_shift)
            snr_ann_cminus.append(snr_ann_cminus[ind])
            

        #mlar_shift = pool_map(10, mproc_shift, iterable(l))
        #print(np.array(mlar_shift).shape)
        #mlar_ann_cminus = np.concatenate([mlar_ann_cminus, np.array(mlar_shift)])

        # Normalize all C- patch sequences
        mlar_ann_cminus = normalize(np.array(mlar_ann_cminus),'slice')
        
        return mlar_ann_cminus, snr_ann_cminus


    def run(self):

        print(20*'--')
        print('Generation process running (regime='+str(self.regime)+')')
        print(20*'--')

        start = time.time()

        self.mlar_cp, self.mlar_cm =[],[]
        self.snr_cp, self.snr_cm =[],[]
        for sep in self.regime:
            print(str(sep) + ' \u03BB/D:')
            t_cminus = time.time()
            res_cm = self.cminus_ann(sep*self.fwhm)
            end = time.time()
            proc_time = np.round(int(end-t_cminus)/60, 3)
            print('\t C- samples: '+str(proc_time)+' min.')
            t_cplus = time.time()
            res_cp = self.cplus_ann(sep*self.fwhm)
            end = time.time()
            proc_time = np.round(int(end-t_cplus)/60, 3)
            print('\t C+ samples: flux range='+str(self.frange)+', '+str(proc_time)+' min.\n')

            self.mlar_cm.append(res_cm[0])
            self.mlar_cp.append(res_cp[0])
            self.snr_cm.append(res_cm[1])
            self.snr_cp.append(res_cp[1])

        
        self.mlar_cm = np.concatenate(self.mlar_cm)
        self.mlar_cp = np.concatenate(self.mlar_cp)
        self.snr_cm  = np.concatenate(self.snr_cm)
        self.snr_cp  = np.concatenate(self.snr_cp)
    
        end = time.time()
        proc_time = np.round(int(end-start)/60, 2)
        print('Total execution time: '+str(proc_time)+' min.\n')

