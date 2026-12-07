#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"
__all__ = ['generate']

import vip_hci as vip
import numpy as np 
from joblib import Parallel, delayed
import time
from hciplot import plot_frames
import datetime
from .estimator_fluxes import estimate_fluxes
from .utils import (compute_fwhm, mproc_cplus_sample, normalize, annulus_samples, 
                    residual_cube, patch_fits, pca_space)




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

        The samples of each annulus are split into a training and a validation set before the 
        data augmentation, so that an augmented sample (average, rotation or shift) never 
        shares its parents between the two sets.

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
            component (PC), the second integer the last PC (excluded), and the third integer the 
            spacing between PCs.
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
        patch_size : integer
            Size of the square patch to crop in pixels.
        nseq_ann : integer or 'auto'
            Number of training samples per individual annulus. With 'auto' it depends on the 
            number of pixels of the annulus.
        da_rot_rate : float
            Rate of augmented C- samples by rotation. It should be between 0 and 1. 
            Default is da_rot_rate=0.3.
        da_avg_rate : float
            Rate of augmented C- samples by averages. It should be between 0 and 1. 
            Default is da_avg_rate=0.5.
        da_shf_rate : float
            Rate of augmented C- samples by shifts. It should be between 0 and 1. 
            Default is da_shf_rate=0.2.
        train_size : float
            Rate of samples assigned to the training set. The rest will be for the validation 
            set. Default is 0.7.
        nproc : integer
            Number of CPU cores for multiprocessing. Default is nproc=1.
        save : string
            Path to save outputs
        """

    # Composition of the C+ class of an annulus, as fractions of nseq_ann: raw injections, 
    # averages of two injections and rotations (Cantero et al. 2023)
    cp_raw_rate = 0.6
    cp_avg_rate = 0.3
    cp_rot_rate = 0.1

    # A C+ sequence is kept if its S/N reaches cp_snr_max somewhere along the PCA space and 
    # is above cp_snr_first at the first PC
    cp_snr_max   = 6
    cp_snr_first = 1


    def __init__(self, cube, pa, psf, pxscale, regime, patch_size=2, pc_range=False, variance=0.95, 
                 nframes=12, snr_range=(1,3), pceval=1, nseq_ann=100, ninj=400, da_rot_rate = 0.3, 
                 da_avg_rate = 0.5, da_shf_rate = 0.2, train_size=0.7, fwhm=False, save=False, 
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
        self.train_size  = train_size
        self.pc_range    = pc_range
        self.variance    = variance
        self.nfr_seq     = nframes
        self.regime      = regime
        self.snr_range   = list(snr_range)
        self.pceval      = pceval
        self.ninj        = ninj
        self.save        = save
        self.eval_mode   = eval_mode
        self.minsep      = minsep
        self.verbose     = verbose
        self.debug       = debug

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


    def annulus_pixels(self, sep):

        '''
            Coordinates of the pixels of the annulus centred at 'sep' pixels whose patch fits 
            inside the frame.
        '''

        x, y = vip.var.get_annulus_segments(data= self.cube[0], inner_radius=sep-self.fwhm/2, 
                                            width=self.fwhm, nsegm=1, mode='ind')[0]
        mask = patch_fits(x, y, self.patch_size, self.cube[0].shape)
        return x[mask], y[mask]


    def nseq_annulus(self, npixels):

        '''
            Number of samples per class to generate in an annulus of 'npixels' pixels.
        '''

        if self.nseq_ann=='auto':
            if npixels>2000:
                return int(npixels*1.5)
            else:
                return int(npixels*2)
        else:
            return int(self.nseq_ann)


    def split_indices(self, n):

        '''
            Random split of n sample indices into training and validation according to 
            train_size. Both sets keep at least one sample when n > 1.
        '''

        ind = np.random.permutation(n)
        ntrain = int(np.round(self.train_size*n))
        ntrain = min(max(ntrain, 1), n-1) if n>1 else n
        return ind[:ntrain], ind[ntrain:]


    def augment_cplus(self, mlar, snr, navg, nrot):

        '''
            Data augmentation of a set of C+ sequences: 'navg' averages of two sequences and 
            'nrot' rotations.
        '''

        for i in range(navg):
            ind_s1, ind_s2 = np.random.choice(len(mlar),2)
            mlar.append(np.mean((mlar[ind_s1], mlar[ind_s2]), axis=0))
            snr.append(np.mean((snr[ind_s1], snr[ind_s2]), axis=0))

        for i in range(nrot):
            ind = np.random.choice(len(mlar), 1)[0]
            angle = np.random.choice(360,1)[0]
            ang_rot = angle*np.ones(len(self.pclist))
            mlar_rot = vip.preproc.cube_derotate(mlar[ind], ang_rot, 
                                                 border_mode='reflect', imlib='opencv')
            mlar.append(mlar_rot)
            snr.append(snr[ind])

        return mlar, snr


    def augment_cminus(self, mlar_s1, snr_s1, mlar_s2, snr_s2, nseq):

        '''
            Data augmentation of the C- class from the two subgroups of noise sequences 
            (non-reversed and reversed parallactic angles), following the SODINN paper: 
            averages of one sequence of the first subgroup with two of the second, then 
            rotations and shifts of the averaged sequences.
        '''

        # Compute averages of sequences
        mlar_ann_cminus, snr_ann_cminus = [],[]
        for i in range(int(np.round(nseq*self.da_avg_rate))):
            ind_s1 = np.random.choice(len(mlar_s1),1)[0]
            ind_s2 = np.random.choice(len(mlar_s2),2, replace=False)
            mlar_ann_cminus.append(np.mean((mlar_s1[ind_s1], 
                                            mlar_s2[ind_s2[0]], 
                                            mlar_s2[ind_s2[1]]), axis=0))
            snr_ann_cminus.append(np.mean((snr_s1[ind_s1], 
                                           snr_s2[ind_s2[0]], 
                                           snr_s2[ind_s2[1]]), axis=0))

        # Compute rotations of sequences
        for i in range(int(np.round(nseq*self.da_rot_rate))):
            ind = np.random.choice(len(mlar_ann_cminus), 1)[0]
            angle = np.random.choice(360, 1)[0]
            ang_rot  = angle*np.ones(len(mlar_ann_cminus[ind]))
            mlar_rot = vip.preproc.cube_derotate(mlar_ann_cminus[ind], ang_rot, 
                                                 border_mode='reflect', imlib='opencv')
            mlar_ann_cminus.append(mlar_rot)
            snr_ann_cminus.append(snr_ann_cminus[ind])

        # Compute shifts of sequences
        for i in range(int(np.round(nseq*self.da_shf_rate))):
            ind = np.random.choice(len(mlar_ann_cminus), 1)[0]
            sx, sy = np.random.uniform(low=-(self.fwhm/3), high=self.fwhm/3, size=2)
            mlar_shift =vip.preproc.cube_shift(cube=mlar_ann_cminus[ind], shift_x=sx, shift_y=sy,
                                            imlib='opencv', border_mode='reflect', nproc=1)
            mlar_ann_cminus.append(mlar_shift)
            snr_ann_cminus.append(snr_ann_cminus[ind])

        return mlar_ann_cminus, snr_ann_cminus


    def cplus_ann(self, sep=2, frange=None, snr_range = (1,3), debug=False):
    
        '''
            Function that is used to generate C+ sequences (exoplanet) given an annulus, 
            PC range and flux range (previously estimated). It returns the training and 
            validation sets of the annulus: (mlar_train, snr_train, mlar_valid, snr_valid).
        '''

        # Estimate flux range for this annulus
        if frange:
            self.frange = frange
        else:
            save = self.save+'/Injection_fluxes' if self.save else False
            self.frange = estimate_fluxes(self.cube, self.pa, self.psf, self.pxscale, 
                                          snr_range, self.regime, self.fwhm, self.pceval, 
                                          self.ninj, save, debug, self.eval_mode, 
                                          self.verbose, self.nproc).run(sep)

        # Used for contrast module   
        self.ini_flux = self.frange[0]

        # Compute all pixel coordinates in the annulus
        cx,cy = vip.var.frame_center(self.cube[0])
        x,y = self.annulus_pixels(sep)
        
        # Number of raw injections 
        nseq_ann = self.nseq_annulus(len(x))
        nraw = int(np.round(nseq_ann*self.cp_raw_rate))

        # Randomly select the pixels and the fluxes of the injections
        ind  = np.random.choice(len(x), nraw)
        flux = np.random.uniform(self.frange[0], self.frange[1], nraw)

        # Multiprocessing: For each pixel, inject companion + compute annular-PCA residual 
        # cube + crop the patch sequence + compute the S/N curve
        res = Parallel(n_jobs=self.nproc, verbose=0)(
            delayed(mproc_cplus_sample)(self.cube, self.pa, self.psf, self.pxscale, self.fwhm, 
                                        self.pclist, sep, f, self.patch_size, x[i], y[i], cx, cy)
            for i, f in zip(ind, flux)
        )
        mlar_ann_cplus = [row[0] for row in res]
        snr_ann_cplus  = [row[1] for row in res]

        # Split the raw injections into training and validation, then augment each set
        ind_train, ind_valid = self.split_indices(nraw)
        sets = []
        for ind_set in (ind_train, ind_valid):
            frac = len(ind_set)/nraw
            mlar_set = [mlar_ann_cplus[i] for i in ind_set]
            snr_set  = [snr_ann_cplus[i] for i in ind_set]
            if len(ind_set)>0:
                navg = int(np.round(nseq_ann*self.cp_avg_rate*frac))
                nrot = int(np.round(nseq_ann*self.cp_rot_rate*frac))
                mlar_set, snr_set = self.augment_cplus(mlar_set, snr_set, navg, nrot)

            # Normalize all C+ patch sequences 
            sets.append((normalize(np.array(mlar_set), mode='slice'), np.array(snr_set)))

        return sets[0][0], sets[0][1], sets[1][0], sets[1][1]
        

    def cminus_ann(self, sep=2, original_samples_rate = 0.5, flip_samples_rate=1):

        '''
            Function that is used to generate C- sequences (noise) given an annulus and PC range. 
            Then, the same data augmentation techniques of SODINN paper are used to produce 
            the final data set we will use. It returns the training and validation sets of 
            the annulus: (mlar_train, snr_train, mlar_valid, snr_valid).
        '''
    
        # Compute all pixels in the annulus
        x,y = self.annulus_pixels(sep)
        nseq_ann = self.nseq_annulus(len(x))

        # SUBGROUP-1 ============================================================================
        # Compute annular-PCA residual cube with non-reversed parallactic angles and grab 
        # a fraction of the pixels in the annulus
        res_cube = residual_cube(self.cube, self.pa, self.fwhm, sep, self.pclist, self.nproc)
        subset_1_ind = np.random.choice(len(x),int(len(x)*original_samples_rate), replace=False)
        mlar_s1, snr_s1 = annulus_samples(res_cube, self.fwhm, self.pclist, self.patch_size, 
                                          x[subset_1_ind], y[subset_1_ind], self.nproc)

        # SUBGROUP-2 ============================================================================
        # Compute annular-PCA residual cube with reversed parallactic angles and grab 
        # a fraction of the pixels in the annulus
        res_cube = residual_cube(self.cube, self.pa_rev, self.fwhm, sep, self.pclist, self.nproc)
        subset_2_ind = np.random.choice(len(x),int(len(x)*flip_samples_rate), replace=False)
        mlar_s2, snr_s2 = annulus_samples(res_cube, self.fwhm, self.pclist, self.patch_size, 
                                          x[subset_2_ind], y[subset_2_ind], self.nproc)

        # DATA AUGMENTATION =====================================================================
        # Split both subgroups into training and validation, then augment each set
        s1_train, s1_valid = self.split_indices(len(mlar_s1))
        s2_train, s2_valid = self.split_indices(len(mlar_s2))
        ntotal = len(mlar_s1)+len(mlar_s2)
        sets = []
        for ind1, ind2 in ((s1_train, s2_train), (s1_valid, s2_valid)):
            frac = (len(ind1)+len(ind2))/ntotal
            mlar_set, snr_set = self.augment_cminus(mlar_s1[ind1], snr_s1[ind1], 
                                                    mlar_s2[ind2], snr_s2[ind2], 
                                                    nseq_ann*frac)

            # Normalize all C- patch sequences
            sets.append((normalize(np.array(mlar_set), 'slice'), np.array(snr_set)))

        return sets[0][0], sets[0][1], sets[1][0], sets[1][1]


    def clean_cplus(self, mlar, snr):

        '''
            Remove the C+ sequences whose injection is not recovered along the PCA space.
        '''

        keep = (np.max(snr, axis=1)>self.cp_snr_max) & (snr[:,0]>self.cp_snr_first)
        return mlar[keep], snr[keep]


    def balance_classes(self, mlar_cp, snr_cp, mlar_cm, snr_cm):

        '''
            Randomly subsample the larger class so that both classes have the same size.
        '''

        n = min(len(mlar_cp), len(mlar_cm))
        idx_cp = np.random.choice(len(mlar_cp), n, replace=False)
        idx_cm = np.random.choice(len(mlar_cm), n, replace=False)
        return mlar_cp[idx_cp], snr_cp[idx_cp], mlar_cm[idx_cm], snr_cm[idx_cm]


    def plot_samples(self, mlar, snr):

        '''
            Plot two random sequences with their S/N curves.
        '''

        idx = np.random.choice(len(mlar), size=min(2, len(mlar)), replace=False)
        for i in idx:
            text= tuple(f'S/N={np.round(s,1)}' for s in snr[i])
            plot_frames(tuple(mlar[i]), label=text, vmin=0, vmax=1, label_size=35)


    def run(self):

        start = time.time()
        self.regname = 'reg_'+str(self.regime[0])+'_'+str(self.regime[-1])

        ctime = datetime.datetime.now()
        timenow = ctime.strftime("%H:%M:%S")
        datenow = ctime.strftime("%Y-%m-%d")

        if self.verbose:
            print(19*'--')
            msg = '\033[1mGenerator\033[0m running ({}-{} λ/D regime)'.format(self.regime[0], 
                                                                                    self.regime[-1])
            print(msg)
            print('Starting time: '+str(datenow)+' ('+str(timenow)+')')
            print(19*'--')
            print('List of PCs = ', self.pclist)

        # Lists to fill, one element per annulus
        cp_train, cp_valid, cm_train, cm_valid = [],[],[],[]
        self.contrast_fluxes=[]
        self.franges_regimes=[]

        for sep in self.regime:

            # Copy initial S/N range
            srange = np.copy(self.snr_range)
            
            # Generate C- class ===================
            t_cminus = time.time()
            res_cm = self.cminus_ann(sep*self.fwhm)
            cm_train.append(res_cm[:2])
            cm_valid.append(res_cm[2:])
            proc_time = np.round(int(time.time()-t_cminus)/60, 2)
            if self.verbose:
                print(str(sep) + ' λ/D:')
                msg = '\t C-: MLAR={} S/N={} t={} min.'.format(res_cm[0].shape, 
                                                            res_cm[1].shape, proc_time)
                print(msg)
                self.plot_samples(res_cm[0], res_cm[1])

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

            res_cp = self.cplus_ann(sep*self.fwhm, snr_range = newrange, debug=self.debug)
            cp_train.append(res_cp[:2])
            cp_valid.append(res_cp[2:])
            proc_time = np.round(int(time.time()-t_cplus)/60, 2)
            if self.verbose:
                msg = '\t C+: MLAR={} S/N={} Fluxes={}  Corrected S/N range={} t={} min.'.format(res_cp[0].shape, 
                                                                res_cp[1].shape, 
                                                                self.frange, newrange, proc_time)
                print(msg)
                self.plot_samples(res_cp[0], res_cp[1])

            self.contrast_fluxes.append(self.ini_flux)
            self.franges_regimes.append(self.frange)

        # Saving predicted fluxes for each regime.
        if self.save:
            np.save(self.save+'/Injection_fluxes/fluxes.npy', np.array(self.contrast_fluxes))

        # Concatenate the annuli
        self.mlar_cp_train = np.concatenate([r[0] for r in cp_train])
        self.snr_cp_train  = np.concatenate([r[1] for r in cp_train])
        self.mlar_cp_valid = np.concatenate([r[0] for r in cp_valid])
        self.snr_cp_valid  = np.concatenate([r[1] for r in cp_valid])
        self.mlar_cm_train = np.concatenate([r[0] for r in cm_train])
        self.snr_cm_train  = np.concatenate([r[1] for r in cm_train])
        self.mlar_cm_valid = np.concatenate([r[0] for r in cm_valid])
        self.snr_cm_valid  = np.concatenate([r[1] for r in cm_valid])

        # Clean C+ class and match the number of C- sequences, in each set
        ncp_before = len(self.mlar_cp_train)+len(self.mlar_cp_valid)
        self.mlar_cp_train, self.snr_cp_train = self.clean_cplus(self.mlar_cp_train, self.snr_cp_train)
        self.mlar_cp_valid, self.snr_cp_valid = self.clean_cplus(self.mlar_cp_valid, self.snr_cp_valid)
        (self.mlar_cp_train, self.snr_cp_train, 
         self.mlar_cm_train, self.snr_cm_train) = self.balance_classes(self.mlar_cp_train, self.snr_cp_train, 
                                                                       self.mlar_cm_train, self.snr_cm_train)
        (self.mlar_cp_valid, self.snr_cp_valid, 
         self.mlar_cm_valid, self.snr_cm_valid) = self.balance_classes(self.mlar_cp_valid, self.snr_cp_valid, 
                                                                       self.mlar_cm_valid, self.snr_cm_valid)

        # Whole classes (training + validation), kept for inspection
        self.mlar_cp = np.concatenate((self.mlar_cp_train, self.mlar_cp_valid))
        self.snr_cp  = np.concatenate((self.snr_cp_train, self.snr_cp_valid))
        self.mlar_cm = np.concatenate((self.mlar_cm_train, self.mlar_cm_valid))
        self.snr_cm  = np.concatenate((self.snr_cm_train, self.snr_cm_valid))

        proc_time = np.round(int(time.time()-start)/60, 2)

        if self.verbose:
            print('C+ sequences removed by the S/N criterion: '+str(ncp_before-len(self.mlar_cp)))
            print('Training samples   = {} ({} C+, {} C-)'.format(len(self.mlar_cp_train)+len(self.mlar_cm_train), 
                                                                len(self.mlar_cp_train), len(self.mlar_cm_train)))
            print('Validation samples = {} ({} C+, {} C-)'.format(len(self.mlar_cp_valid)+len(self.mlar_cm_valid), 
                                                                len(self.mlar_cp_valid), len(self.mlar_cm_valid)))
            print('Total execution time: '+str(proc_time)+' min.\n')
