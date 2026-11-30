#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"
__all__ = ['generate']

import vip_hci as vip
import numpy as np 
from vip_hci.config.utils_conf import pool_map, iterable
from joblib import Parallel, delayed
import time
import h5py
import matplotlib.pyplot as plt 
from hciplot import plot_frames
from sklearn.utils import shuffle
import datetime
from .estimator_fluxes import estimate_fluxes
from .utils import (compute_fwhm, mproc_compute_rescube_injection,
                    normalize, mproc_crop_rescube, mproc_crop, mproc_snr,
                    h5_create_file, h5_create_group, h5_create_dataset, 
                    h5_fill_dataset, pca_space)




class generate():


    """
        Python object for the NA-SODINN exoplanet detection algorithm (Cantero et al. 2023). 
        
        Description
        -----------
        This class is designed to generate the two class samples C+ and C- in NA-SODINN.
        
        The C+ class is composed of image sequences that contains the planetary signal. A C+ image 
        sequence is the result of: 
        (1) injecting the normalized and cropped PSF in a pixel with coordinates (x,y), 
        (2) applying ADI-PCA post-processing using a range of principal components (PCs) to the 
        cube, which creates a residual cube of PCA post-processed frames (each one with different 
        variance), 
        (3) cropping a square patch around (x,y) in each frame of this residual cube.

        Instead, the C- class are image sequences that only contains residual noise. 
        A C- image sequence is generated as a C+ sequence, but this time without injecting any PSF 
        signature to (x,y).

        For each image sequence, independently of the class, this code also generates the 
        corresponding S/N curve, which is also used for the training.

        The main objective of this class is to generate a highly representative training set for 
        NA-SODINN in the range of selected hyperparameter.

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
            List of three integers defining the PCA space. The first integer is the first principal 
            component (PC), the second integer the last PC, and the thrird integer the spacing 
            between PCs.
        regime : list
            List of integers defining the angular separations (in lambda/D units) for flux 
            estimation.
        snr_range : list
            List of two integers defining the S/N range. Default is S/N=[1,3].
        pceval : integer
            Principal component used in ADI-PCA post-processing to compute S/N values. 
            Default is pceval=1.
        ninj : integer
            Number of companions to be injected per annulus for flux range estimation. 
            Default is ninj=400.
        patch_size : float
            Size of the square patch to crop in lambda/D units.
        nseq_ann : integer
            Number of training samples per individual annulus.
        da_rot_rate : float
            Rate of augmented samples by rotation. It should be between 0 and 1. 
            Default is da_rot_rate=0.3.
        da_avg_rate : float
            Rate of augmented samples by averages. It should be between 0 and 1. 
            Default is da_rot_rate=0.5.
        da_shf_rate : float
            Rate of augmented samples by shifts. It should be between 0 and 1. 
            Default is da_rot_rate=0.2.
        nproc : integer
            Number of CPU cores for multiprocessing. Default is nproc=1.
        save : string
            Path to save outputs
        """


    def __init__(self, cube, pa, psf, pxscale, regime, patch_size=2, pc_range=False, variance=0.95, 
                 nframes=12, snr_range=[1,3], pceval=1, nseq_ann=100, ninj=400, da_rot_rate = 0.3, 
                 da_avg_rate = 0.5, da_shf_rate = 0.2, fwhm=False, save=False, h5file=False, 
                 eval_mode='pca', minsep=4, debug=False, verbose=True, nproc=8):


        self.cube        = cube
        self.pa          = pa
        self.pa_rev      = np.array([-1 * x for x in self.pa])
        self.psf         = psf
        if fwhm:
            self.fwhm = fwhm
        else:
            self.fwhm = compute_fwhm(self.psf)
        self.pxscale     = pxscale
        self.patch_size  = patch_size
        self.nproc       = nproc
        self.nseq_ann    = nseq_ann
        self.da_rot_rate = da_rot_rate
        self.da_avg_rate = da_avg_rate
        self.da_shf_rate = da_shf_rate
        self.pc_range    = pc_range
        self.variance    = variance
        self.nfr_seq     = nframes
        self.regime      = regime
        self.snr_range   = snr_range
        self.pceval      = pceval
        self.ninj        = ninj
        self.save        = save
        self.h5file      = h5file
        self.eval_mode   = eval_mode
        self.minsep      = minsep
        self.verbose     = verbose
        self.debug       = debug
        print('debug: ', self.debug)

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
            
       



    

    def cplus_ann(self, sep=2, frange=None, snr_range = [1,3], debug=False, augmentation=False):
    
        '''
            Function that is used to generate C+ sequences (exoplanet) given an annulus, 
            PC range and flux range (previously estimated).
        '''

        # Estimate flux range for this annulus
        if frange:
            self.frange = frange
        else:
            if self.save:
                self.frange = estimate_fluxes(self.cube, self.pa, self.psf, self.pxscale, 
                                            snr_range, self.regime, self.fwhm, self.pceval, 
                                            self.ninj,self.save+'/Injection_fluxes', debug, 
                                            self.eval_mode, self.verbose, self.nproc).run(sep)
            else:
                self.frange = estimate_fluxes(self.cube, self.pa, self.psf, self.pxscale, 
                                            snr_range, self.regime, self.fwhm, self.pceval, 
                                            self.ninj,self.save, debug, self.eval_mode, 
                                            self.verbose, self.nproc).run(sep)
  

        # Used for contrast module   
        self.ini_flux = self.frange[0]

        # Compute all pixel coordinates in the annulus
        cx,cy = vip.var.frame_center(self.cube[0])
        x,y = vip.var.get_annulus_segments(data= self.cube[0], inner_radius=sep-self.fwhm/2, 
                                           width=self.fwhm, nsegm=1, mode='ind')[0] 
        
        # Check generation mode
        if self.nseq_ann=='auto':
            if int(len(x))>2000:
                nseq_ann = int(len(x)*1.5)
            else:
                nseq_ann = int(len(x)*2)
        else:
            nseq_ann = self.nseq_ann

        # Check augmentation 
        if augmentation:
            nseq_ann_noaug = int(np.round(int(nseq_ann)*0.6))


        # Randomly select pixels 
        xnew, ynew = [],[]
        for i in range(nseq_ann_noaug):
            ind = np.random.choice(len(x),1)[0]
            xnew.append(x[ind])
            ynew.append(y[ind])

        # Multiprocessing: For each pixel, inject companion + compute annular-PCA residual cube
        # res = pool_map(self.nproc, mproc_compute_rescube_injection, self.cube, self.pa, 
        #             self.psf, self.pxscale, self.fwhm, self.pclist, sep, 
        #             self.frange, iterable(xnew), iterable(ynew), cx, cy)
        res = Parallel(n_jobs=self.nproc, verbose=0)(
            delayed(mproc_compute_rescube_injection)(self.cube, self.pa, self.psf, self.pxscale,
                                                    self.fwhm, self.pclist, sep, self.frange, 
                                                    x, y, cx, cy)
            for x, y in zip(xnew, ynew)
        )

        # Multiprocessing: For each residual cube, crop square patch around the injection 
        # res = pool_map(self.nproc, mproc_crop_rescube, iterable(res), self.fwhm, self.pclist, 
        #                self.patch_size, iterable(xnew), iterable(ynew))
        res = Parallel(n_jobs=self.nproc, verbose=0)(
            delayed(mproc_crop_rescube)(r, self.fwhm, self.pclist, self.patch_size, x, y)
            for r, x, y in zip(res, xnew, ynew)
        )
        
        mlar_ann_cplus = [row[0] for row in res]
        snr_ann_cplus  = [row[1] for row in res]
        
        # Data augmentation
        if augmentation:

            rate_averages  = 0.3
            rate_rotations = 0.1

            for i in range(int(np.round(int(nseq_ann)*rate_averages))):
                ind_s1, ind_s2 = np.random.choice(len(mlar_ann_cplus),2)
                mlar_ann_cplus.append(np.mean((mlar_ann_cplus[ind_s1], mlar_ann_cplus[ind_s2]), 
                                              axis=0))
                snr_ann_cplus.append(np.mean((snr_ann_cplus[ind_s1], snr_ann_cplus[ind_s2]), 
                                             axis=0))

            for i in range(int(np.round(int(nseq_ann)*rate_rotations))):
                ind = np.random.choice(len(mlar_ann_cplus), 1)[0]
                angle = np.random.choice(360,1)[0]
                ang_rot = angle*np.ones(len(mlar_ann_cplus))
                mlar_rot = vip.preproc.cube_derotate(mlar_ann_cplus[ind], ang_rot, 
                                                     border_mode='reflect', imlib='opencv')
                mlar_ann_cplus.append(mlar_rot)
                snr_ann_cplus.append(snr_ann_cplus[ind])


        # Normalize all C+ patch sequences 
        mlar_ann_cplus = normalize(np.array(mlar_ann_cplus), mode='slice')

        labels = np.ones(len(mlar_ann_cplus))

        return mlar_ann_cplus, snr_ann_cplus, labels
        
        

    def cminus_ann(self, sep=2, original_samples_rate = 0.5, flip_samples_rate=1):

        '''
            Function that is used to generate C- sequences (noise) given an annulus and PC range. 
            Then, the same data augmentation techniques of SODINN paper are used to produce 
            the final data set we will use.
        '''
    
        # Compute all pixels in the annulus
        x,y = vip.var.get_annulus_segments(data= self.cube[0], inner_radius=sep-self.fwhm/2, 
                                           width=self.fwhm, nsegm=1, mode='ind')[0]

        if self.nseq_ann=='auto':
            if int(len(x))>2000:
                nseq_ann = int(len(x)*1.5)
            else:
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
        # mlar_s1 = pool_map(1, mproc_crop, res_cube, self.patch_size, iterable(x[subset_1_ind]), 
        #                    iterable(y[subset_1_ind]))
        mlar_s1 = Parallel(n_jobs=1, verbose=0)(
            delayed(mproc_crop)(res_cube, self.patch_size, xi, yi)
            for xi, yi in zip(x[subset_1_ind], y[subset_1_ind])
        )

        pcs=[]
        snr_s1 =[]
        for pc in range(len(self.pclist)):
            # res = pool_map(1, mproc_snr, res_cube, self.fwhm, pc, iterable(x[subset_1_ind]), 
            #                iterable(y[subset_1_ind]))
            res = Parallel(n_jobs=1, verbose=0)(
                delayed(mproc_snr)(res_cube, self.fwhm, pc, xi, yi)
                for xi, yi in zip(x[subset_1_ind], y[subset_1_ind])
            )
            pcs.append(res)
        for i in range(len(pcs[0])):
            Bi = [sublist[i] for sublist in pcs]
            snr_s1.append(Bi)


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
        # mlar_s2 = pool_map(1, mproc_crop, res_cube, self.patch_size, iterable(x[subset_2_ind]), 
        #                    iterable(y[subset_2_ind]))
        mlar_s2 = Parallel(n_jobs=1, verbose=0)(
            delayed(mproc_crop)(res_cube, self.patch_size, xi, yi)
            for xi, yi in zip(x[subset_2_ind], y[subset_2_ind])
        )
                           
        pcs=[]
        snr_s2 =[]
        for pc in range(len(self.pclist)):
            # res = pool_map(1, mproc_snr, res_cube, self.fwhm, pc, iterable(x[subset_2_ind]), 
            #                iterable(y[subset_2_ind]))
            res = Parallel(n_jobs=1, verbose=0)(
                delayed(mproc_snr)(res_cube, self.fwhm, pc, xi, yi)
                for xi, yi in zip(x[subset_2_ind], y[subset_2_ind])
            )
            pcs.append(res)
        for i in range(len(pcs[0])):
            Bi = [sublist[i] for sublist in pcs]
            snr_s2.append(Bi)


        # DATA AUGMENTATION =====================================================================
        # Compute averages of sequences
        mlar_ann_cminus, snr_ann_cminus = [],[]
        for i in range(int(np.round(int(nseq_ann)*self.da_avg_rate))):
            ind_s1 = np.random.choice(len(mlar_s1),1)[0]
            ind_s2 = np.random.choice(len(mlar_s2),2, replace=False)
            mlar_ann_cminus.append(np.mean((mlar_s1[ind_s1], 
                                            mlar_s2[ind_s2[0]], 
                                            mlar_s2[ind_s2[1]]), axis=0))
            snr_ann_cminus.append(np.mean((snr_s1[ind_s1], 
                                           snr_s2[ind_s2[0]], 
                                           snr_s2[ind_s2[1]]), axis=0))

        # Compute rotations of sequences
        for i in range(int(np.round(int(nseq_ann)*self.da_rot_rate))):
            ind = np.random.choice(len(mlar_ann_cminus), 1)[0]
            angle = np.random.choice(360, 1)[0]
            ang_rot  = angle*np.ones(len(mlar_ann_cminus[ind]))
            mlar_rot = vip.preproc.cube_derotate(mlar_ann_cminus[ind], ang_rot, 
                                                 border_mode='reflect', imlib='opencv')
            mlar_ann_cminus.append(mlar_rot)
            snr_ann_cminus.append(snr_ann_cminus[ind])

        # Compute shifts of sequences
        #l=[]
        for i in range(int(np.round(int(nseq_ann)*self.da_shf_rate))):
            ind = np.random.choice(len(mlar_ann_cminus), 1)[0]
            sx, sy = np.random.uniform(low=-(self.fwhm/3), high=self.fwhm/3, size=2)

            mlar_shift =vip.preproc.cube_shift(cube=mlar_ann_cminus[ind], shift_x=sx, shift_y=sy,
                                            imlib='opencv', border_mode='reflect', nproc=1)

            mlar_ann_cminus.append(mlar_shift)
            snr_ann_cminus.append(snr_ann_cminus[ind])
            

        #mlar_shift = pool_map(10, mproc_shift, iterable(l))
        #print(np.array(mlar_shift).shape)
        #mlar_ann_cminus = np.concatenate([mlar_ann_cminus, np.array(mlar_shift)])

        # Normalize all C- patch sequences
        mlar_ann_cminus = normalize(np.array(mlar_ann_cminus),'slice')

        labels = np.zeros(len(mlar_ann_cminus))
        
        return mlar_ann_cminus, snr_ann_cminus, labels
    






    def run(self):

        start = time.time()
        self.regname = 'reg_'+str(self.regime[0])+'_'+str(self.regime[-1])

        self.first_sep_px = np.round((self.minsep*self.fwhm)-self.fwhm/2)

        # Set the H5 file where training data will be saved
        if self.h5file:
            
            if self.save:
                h5path = self.save+'/Models/data.h5'
                h5_create_file(h5path)
            else:
                h5path = 'data.h5'
                h5_create_file(h5path)
                            
            h5_create_group(h5path, name=self.regname)
            h5_create_dataset(h5path, where=self.regname+'/', name='mlar_train', 
                                shape=(0, len(self.pclist), self.patch_size, self.patch_size), 
                                maxshape=(None, len(self.pclist), self.patch_size, self.patch_size))
            h5_create_dataset(h5path, where=self.regname+'/', name='snr_train', 
                                shape=(0, len(self.pclist)), 
                                maxshape=(None, len(self.pclist)))
            h5_create_dataset(h5path, where=self.regname+'/', name='mlar_valid', 
                                shape=(0, len(self.pclist), self.patch_size, self.patch_size), 
                                maxshape=(None, len(self.pclist), self.patch_size, self.patch_size))
            h5_create_dataset(h5path, where=self.regname+'/', name='snr_valid', 
                                shape=(0, len(self.pclist)), 
                                maxshape=(None, len(self.pclist)))
            h5_create_dataset(h5path, where=self.regname+'/', name='labels_train', 
                                shape=(0,), 
                                maxshape=(None,))
            h5_create_dataset(h5path, where=self.regname+'/', name='labels_valid', 
                                shape=(0,), 
                                maxshape=(None,))
        else:
            self.mlar_cp, self.mlar_cm =[],[]
            self.snr_cp, self.snr_cm =[],[]
        
        ctime = datetime.datetime.now()
        timenow = ctime.strftime("%H:%M:%S")
        datenow = ctime.strftime("%Y-%m-%d")

        if self.verbose:
            print(19*'--')
            msg = '\033[1mGenerator\033[0m running ({}-{} \u03BB/D regime)'.format(self.regime[0], 
                                                                                    self.regime[-1])
            print(msg)
            print('Starting time: '+str(datenow)+' ('+str(timenow)+')')
            print(19*'--')
            print('List of PCs = ', self.pclist)

        svd = vip.psfsub.SVDecomposer(self.cube, 'annular', self.first_sep_px, 
                                      self.first_sep_px+self.fwhm, verbose=False)
        variance_firstann = svd.get_cevr(plot=False).cevr[0]

        self.contrast_fluxes=[]
        self.franges_regimes=[]

        for sep in self.regime:

            # Copy initial S/N range
            srange = np.copy(self.snr_range)

            # Compute the variance of the annulus
            svd = vip.psfsub.SVDecomposer(self.cube, 'annular', sep*self.fwhm-self.fwhm/2, 
                                          sep*self.fwhm+self.fwhm/2, verbose=False)
            variance_ann = svd.get_cevr(plot=False).cevr[0]

            # Compute the variance factor
            self.variance_factor = np.round(variance_firstann/variance_ann,4)
            
            # Generate C- class ===================
            t_cminus = time.time()
            res_cm = self.cminus_ann(sep*self.fwhm)
            end = time.time()
            proc_time = np.round(int(end-t_cminus)/60, 2)
            if self.verbose:
                print(str(sep) + ' \u03BB/D:')
                msg = '\t C-: MLAR={} S/N={} t={} min.'.format(res_cm[0].shape, 
                                                            np.array(res_cm[1]).shape, 
                                                            proc_time)
                print(msg)
                idx = np.random.choice(np.arange(1, len(res_cm[0])), size=2, replace=False)
                text= tuple(f'S/N={np.round(i,1)}' for i in res_cm[1][idx[0]])
                plot_frames(tuple(res_cm[0][idx[0]]), label=text,  vmin=0, vmax=1, label_size=35)
                text= tuple(f'S/N={np.round(i,1)}' for i in res_cm[1][idx[1]])
                plot_frames(tuple(res_cm[0][idx[1]]), label=text,  vmin=0, vmax=1, label_size=35)

            # Generate C+ class ===================
            t_cplus = time.time()

            # Correct S/N range according to number of frames in the cube
            nframes = self.cube.shape[0]
            if nframes<80:
                if nframes>=50:
                    newrange = [srange[0]+1, srange[1]+1]
                else:
                    if nframes>=30:
                        newrange = [srange[0]+2, srange[1]+2]
                    else:
                        if nframes>=20:
                            newrange = [srange[0]+2.5, srange[1]+2.5]
                        else:
                            newrange = [srange[0]+3, srange[1]+3]
            else:
                newrange = srange


            # Correct S/N range according to the angular separation
            if sep>10:
                newrange = [newrange[0]+1, newrange[1]+1]
                if sep>16:
                    newrange = [newrange[0]+1, newrange[1]+1]


            res_cp = self.cplus_ann(sep*self.fwhm, snr_range = newrange, augmentation=True, 
                                    debug=self.debug)
            end = time.time()
            proc_time = np.round(int(end-t_cplus)/60, 2)
            if self.verbose:
                msg = '\t C+: MLAR={} S/N={} Fluxes={}  Corrected S/N range={} t={} min.'.format(res_cp[0].shape, 
                                                                np.array(res_cp[1]).shape, 
                                                                self.frange, newrange, proc_time)
                print(msg)
                idx = np.random.choice(np.arange(1, len(res_cp[0])), size=2, replace=False)
                text= tuple(f'S/N={np.round(i,1)}' for i in res_cp[1][idx[0]])
                plot_frames(tuple(res_cp[0][idx[0]]), label=text,  vmin=0, vmax=1, label_size=35)
                text= tuple(f'S/N={np.round(i,1)}' for i in res_cp[1][idx[1]])
                plot_frames(tuple(res_cp[0][idx[1]]), label=text,  vmin=0, vmax=1, label_size=35)

            self.contrast_fluxes.append(self.ini_flux)
            self.franges_regimes.append(self.frange)


            if self.h5file:
                # Split indices into train & validation
                ind = np.arange(0,len(res_cp[0]),1)
                split_index = int(0.7 * len(res_cp[0]))
                np.random.shuffle(ind)
                ind_train = ind[:split_index]
                ind_valid = ind[split_index:]

                # Fill the H5 file with the training samples
                for i in ind_train:
                    h5_fill_dataset(h5path, self.regname+'/', 'mlar_train', res_cp[0][i], 
                                    mode='mlar')
                    h5_fill_dataset(h5path, self.regname+'/', 'mlar_train', res_cm[0][i], 
                                    mode='mlar')
                    h5_fill_dataset(h5path, self.regname+'/', 'snr_train', np.array(res_cp[1][i]), 
                                    mode='snr')
                    h5_fill_dataset(h5path, self.regname+'/', 'snr_train', np.array(res_cm[1][i]), 
                                    mode='snr')
                    h5_fill_dataset(h5path, self.regname+'/', 'labels_train', res_cp[2][i], 
                                    mode='label')
                    h5_fill_dataset(h5path, self.regname+'/', 'labels_train', res_cm[2][i], 
                                    mode='label')

                # Fill the H5 file with the validation samples
                for j in ind_valid:
                    h5_fill_dataset(h5path, self.regname+'/', 'mlar_valid', res_cp[0][j], 
                                    mode='mlar')
                    h5_fill_dataset(h5path, self.regname+'/', 'mlar_valid', res_cm[0][j], 
                                    mode='mlar')
                    h5_fill_dataset(h5path, self.regname+'/', 'snr_valid', np.array(res_cp[1][j]), 
                                    mode='snr')
                    h5_fill_dataset(h5path, self.regname+'/', 'snr_valid', np.array(res_cm[1][j]), 
                                    mode='snr')
                    h5_fill_dataset(h5path, self.regname+'/', 'labels_valid', res_cp[2][j], 
                                    mode='label')
                    h5_fill_dataset(h5path, self.regname+'/', 'labels_valid', res_cm[2][j], 
                                    mode='label')

            else:          
                self.mlar_cm.append(res_cm[0])
                self.mlar_cp.append(res_cp[0])
                self.snr_cm.append(res_cm[1])
                self.snr_cp.append(res_cp[1])

                


        # Saving predicted fluxes for each regime.
        if self.save:
            np.save(self.save+'/Injection_fluxes/fluxes.npy', np.array(self.contrast_fluxes))

            

        if not self.h5file:
            self.mlar_cm = np.concatenate(self.mlar_cm)
            self.mlar_cp = np.concatenate(self.mlar_cp)
            self.snr_cm  = np.concatenate(self.snr_cm)
            self.snr_cp  = np.concatenate(self.snr_cp)


            print('mlar_cp antes de clean: ', str(np.array(self.mlar_cp).shape))
            # Clean C+ class
            idx_to_keep=[]
            removed=0
            for i in range(len(self.mlar_cp)):
                if np.max(self.snr_cp[i])>6 and self.snr_cp[i][0]>1:
                    idx_to_keep.append(i)
                else:
                    removed+=1
                    
            self.mlar_cp = self.mlar_cp[idx_to_keep]
            self.snr_cp = self.snr_cp[idx_to_keep]

            # Match C- sequences
            idx = np.random.choice(len(self.mlar_cm),len(self.mlar_cp), replace=False)
            self.mlar_cm = self.mlar_cm[idx]
            self.snr_cm = self.snr_cm[idx]

            print('mlar_cp despues de clean: ', str(np.array(self.mlar_cp).shape))

    
        end = time.time()
        proc_time = np.round(int(end-start)/60, 2)

        if self.verbose:
            print('Total execution time: '+str(proc_time)+' min.\n')




