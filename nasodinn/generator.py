#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"
__all__ = ['generate']

import vip_hci as vip
import numpy as np 
from vip_hci.config.utils_conf import pool_map, iterable
import time
import h5py
import matplotlib.pyplot as plt 
from hciplot import plot_frames
from sklearn.utils import shuffle
import datetime
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from scipy.spatial.distance import euclidean
from scipy.stats import multivariate_normal
from .estimator_fluxes import estimate_fluxes
from .utils import (compute_fwhm, mproc_compute_rescube_injection,
                    normalize, mproc_crop_rescube, mproc_crop, mproc_snr,
                    h5_create_file, h5_create_group, h5_create_dataset, 
                    h5_fill_dataset)
import warnings
warnings.filterwarnings("ignore")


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
                 save=False, h5file=False, eval_mode='pca', nproc=8):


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
        self.h5file      = h5file
        self.eval_mode   = eval_mode



    def cplus_ann(self, sep=2, frange=None, snr_range = [1,3], plot=False, augmentation=False):
    
        '''
            Function that is used to generate C+ sequences (exoplanet) given an annulus, 
            PC range and flux range (previously estimated).
        '''

        # Estimate flux range for this annulus
        if frange:
            self.frange = frange
        else:
            self.frange = estimate_fluxes(self.cube, self.pa, self.psf, self.pxscale, 
                                          snr_range, self.regime, self.pceval, 
                                          self.ninj,self.save+'/Injection_fluxes', plot, self.eval_mode, 
                                          self.nproc).run(sep)

        # Compute all pixel coordinates in the annulus
        cx,cy = vip.var.frame_center(self.cube[0])
        x,y = vip.var.get_annulus_segments(data= self.cube[0], inner_radius=sep-self.fwhm/2, 
                                           width=self.fwhm, nsegm=1, mode='ind')[0] 
        
        if augmentation:
            nseq_ann = int(np.round(self.nseq_ann*0.7))
        else:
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
        


        # Data augmentation
        if augmentation:
            for i in range(int(np.round(self.nseq_ann*0.2))):
                ind_s1, ind_s2 = np.random.choice(len(mlar_ann_cplus),2)
                mlar_ann_cplus.append(np.mean((mlar_ann_cplus[ind_s1], mlar_ann_cplus[ind_s2]), axis=0))
                snr_ann_cplus.append(np.mean((snr_ann_cplus[ind_s1], snr_ann_cplus[ind_s2]), axis=0))

            for i in range(int(np.round(self.nseq_ann*0.1))):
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
        pcs=[]
        snr_s1 =[]
        for pc in range(len(self.pclist)):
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
        pcs=[]
        snr_s2 =[]
        for pc in range(len(self.pclist)):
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

        labels = np.zeros(len(mlar_ann_cminus))
        
        return mlar_ann_cminus, snr_ann_cminus, labels
    






    def remove_outliers(self):

        # Reshape sequences into vectors 
        mlar_cp_reshaped = self.mlar_cp.reshape(self.mlar_cp.shape[0],-1)
        mlar_cm_reshaped = self.mlar_cm.reshape(self.mlar_cm.shape[0],-1)

        # Build labels
        y_cp = np.ones(len(self.mlar_cp))
        y_cm = np.zeros(len(self.mlar_cm))

        # Concatenate data for PCA
        X_or = np.concatenate([self.mlar_cp, self.mlar_cm])
        X    = np.concatenate([mlar_cp_reshaped, mlar_cm_reshaped])
        Y    = np.concatenate([y_cp, y_cm])

        # Data reduction PCA
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X)

        # Train SVM
        svm = SVC(kernel='linear')
        svm.fit(X_pca, Y)

        # Compute indexes of outliers
        decision_values = svm.decision_function(X_pca)
        indices_0 = np.where((Y == 0) & (decision_values > 0))[0]
        indices_1 = np.where((Y == 1) & (decision_values < 0))[0]
        
        print('\nCleaning class overlapping:')
        if len(indices_1)>0:
            self.cp_removed = X_or[indices_1]
            self.mlar_cp = np.delete(self.mlar_cp, indices_1, axis=0)
            print('\tC+: '+str(len(indices_1))+'  overlapped. New C+ shape: '+str(self.mlar_cp.shape))
        else:
            print('\t\tC+: Non-overlapping data')


        def plot_svc_decision_function(model, ax=None, plot_support=True):
            """Plot the decision function for a 2D SVC"""
            if ax is None:
                ax = plt.gca()
            xlim = ax.get_xlim()
            ylim = ax.get_ylim()
            
            # create grid to evaluate model
            x = np.linspace(xlim[0], xlim[1], 30)
            y = np.linspace(ylim[0], ylim[1], 30)
            Y, X = np.meshgrid(y, x)
            xy = np.vstack([X.ravel(), Y.ravel()]).T
            P = model.decision_function(xy).reshape(X.shape)
            
            # plot decision boundary and margins
            ax.contour(X, Y, P, colors='k', levels=[-1, 0, 1], alpha=0.7,
                    linestyles=['--', '-', '--'])
            
            # plot support vectors
            if plot_support:
                ax.scatter(model.support_vectors_[:, 0], model.support_vectors_[:, 1],
                        s=30, linewidth=1, facecolors='none', edgecolors='k')
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)

        plt.figure(figsize=(10, 6))
        plt.scatter(X_pca[Y == 0, 0], X_pca[Y == 0, 1], c='red', label='Class C-', alpha=0.2, s=5)
        plt.scatter(X_pca[Y == 1, 0], X_pca[Y == 1, 1], c='blue', label='Class C+', alpha=0.2, s=5)

        # Plot SVM decision boundary
        plot_svc_decision_function(svm)

        plt.title('Generated data for regime '+str(self.regime))
        plt.xlabel('PC-1')
        plt.ylabel('PC-2')
        plt.legend()
        plt.savefig(self.save+'/Data/outliers_'+str(self.regname)+'.png', dpi=300)
        plt.close()
        


    def calculate_bdistance(self, mlar_cp, mlar_cm, sep, plot=True):

        def bhattacharyya_distance(mean1, cov1, mean2, cov2):
            """Calculate the Bhattacharyya distance between two multivariate Gaussians."""
            # Calculate the covariance average
            cov_avg = 0.5 * (cov1 + cov2)
            
            # Calculate the mean difference
            mean_diff = mean1 - mean2
            
            # Compute the first term of the Bhattacharyya distance
            term1 = 0.5 * np.dot(np.dot(mean_diff.T, np.linalg.inv(cov_avg)), mean_diff)
            
            # Compute the determinant of the covariances
            det_cov1 = np.linalg.det(cov1)
            det_cov2 = np.linalg.det(cov2)
            det_cov_avg = np.linalg.det(cov_avg)
            
            # Compute the second term of the Bhattacharyya distance
            term2 = 0.5 * np.log(det_cov_avg / np.sqrt(det_cov1 * det_cov2))
    
            return term1 + term2

        # Reshape sequences into vectors
        mlar_cp_reshaped = np.array(mlar_cp).reshape(np.array(mlar_cp).shape[0],-1)
        mlar_cm_reshaped = np.array(mlar_cm).reshape(np.array(mlar_cm).shape[0],-1)

        # Build labels
        y_cp = np.ones(len(mlar_cp))
        y_cm = np.zeros(len(mlar_cm))

        # Concatenate data for PCA
        X_or = np.concatenate([mlar_cp, mlar_cm])
        X    = np.concatenate([mlar_cp_reshaped, mlar_cm_reshaped])
        Y    = np.concatenate([y_cp, y_cm])

        # Data reduction PCA
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X)

        # Compute centroids and variances for the two clusters
        centroids = []
        covariances = []
        variances =[]
        for label in np.unique(Y):
            class_data = X_pca[Y == label]
            centroids.append(np.mean(class_data, axis=0))
            covariances.append(np.cov(class_data, rowvar=False))
            variances.append(np.trace(np.cov(class_data, rowvar=False))) 

        # Compute distance metric
        bd = bhattacharyya_distance(centroids[0], covariances[0], centroids[1], covariances[1])

        # Make plot of the clusters
        if plot:
            plt.figure(figsize=(10, 6))
            colors = ['blue', 'green']
            for i, label in enumerate(np.unique(Y)):
                class_data = X_pca[Y == label]

                if label==0.0:
                    l ='C-'
                if label==1.0:
                    l='C+'

                # Plot data points
                plt.scatter(class_data[:, 0], class_data[:, 1], color=colors[i], label=f'Class {l}, Variance: {variances[i]:.2f}', alpha=0.5)

                # Plot centroid
                plt.scatter(centroids[i][0], centroids[i][1], c='red', marker='x', s=100)

                # Gaussian contours
                gaussian = multivariate_normal(mean=centroids[i], cov=np.cov(class_data, rowvar=False))
                x, y = np.meshgrid(np.linspace(class_data[:, 0].min(), class_data[:, 0].max(), num=100),
                                np.linspace(class_data[:, 1].min(), class_data[:, 1].max(), num=100))
                z = np.dstack((x, y))
                plt.contour(x, y, gaussian.pdf(z), colors=colors[i], levels=5)

            # Draw a line between centroids
            plt.plot([centroids[0][0], centroids[1][0]], [centroids[0][1], centroids[1][1]], 'r--')
            distance = np.linalg.norm(centroids[0] - centroids[1])


            plt.title('Distance metric: ' +str(np.round(bd,2)))
            plt.xlabel('1st PC')
            plt.ylabel('2nd PC')
            plt.legend()
            plt.savefig(self.save+'/Data/clusters_ann_'+str(sep)+'.png', dpi=300)
            plt.close()

        return bd



    def run(self):

        start = time.time()
        self.regname = 'reg_'+str(self.regime[0])+'_'+str(self.regime[-1])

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

        print(19*'--')
        msg = '\033[1mGeneration\033[0m running ({}-{} \u03BB/D regime)'.format(self.regime[0], 
                                                                                self.regime[-1])
        print(msg)
        print('Starting time: '+str(datenow)+' ('+str(timenow)+')')
        print(19*'--')

    
        for sep in self.regime:

            print(str(sep) + ' \u03BB/D:')
            
            # Generate C- class 
            t_cminus = time.time()
            res_cm = self.cminus_ann(sep*self.fwhm)
            end = time.time()
            proc_time = np.round(int(end-t_cminus)/60, 2)
            msg = '\t C-: MLAR={} S/N={} t={} min.'.format(res_cm[0].shape, 
                                                        np.array(res_cm[1]).shape, 
                                                        proc_time)
            print(msg)

            srange = np.copy(self.snr_range)
            initial_nseq = np.copy(self.nseq_ann)
            self.nseq_ann = 700

            r=0
            bd=0
            while bd<15 or bd>30:
                if r > 2:
                    break

                # Test C+ class
                t_cplus = time.time()
                res_cp = self.cplus_ann(sep*self.fwhm, snr_range = srange, augmentation=True, plot=True)
                end = time.time()
                proc_time = np.round(int(end-t_cplus)/60, 2)

                bd = self.calculate_bdistance(res_cp[0], res_cm[0], sep, plot=True)
                if bd <15:
                    if bd>11:
                        srange = [srange[0]+0.5, srange[1]+0.5]
                    else:
                        srange = [srange[0]+1, srange[1]+1]
                    r+=1
                if bd> 30:
                    srange = [srange[0]-0.5, srange[1]-0.5]
                    r+=2
                
                msg = '\t --> Test C+: MLAR={} S/N={} Inj.fluxes={} bd={} t={} min.'.format(res_cp[0].shape, 
                                                            np.array(res_cp[1]).shape, self.frange, np.round(bd,2),
                                                            proc_time)
                print(msg)

            # Generate C+ class
            self.nseq_ann = initial_nseq
            t_cplus = time.time()
            res_cp = self.cplus_ann(sep*self.fwhm, snr_range = srange, augmentation=True, plot=True)
            end = time.time()
            proc_time = np.round(int(end-t_cplus)/60, 2)
            msg = '\t C+: MLAR={} S/N={} Inj.fluxes={} t={} min.'.format(res_cp[0].shape, 
                                                            np.array(res_cp[1]).shape, self.frange,
                                                            proc_time)
            print(msg)

                


                

                

            if self.h5file:
                # Split indices into train & validation
                ind = np.arange(0,len(res_cp[0]),1)
                split_index = int(0.7 * len(res_cp[0]))
                np.random.shuffle(ind)
                ind_train = ind[:split_index]
                ind_valid = ind[split_index:]

                # Fill the H5 file with the training samples
                for i in ind_train:
                    h5_fill_dataset(h5path, self.regname+'/', 'mlar_train', res_cp[0][i], mode='mlar')
                    h5_fill_dataset(h5path, self.regname+'/', 'mlar_train', res_cm[0][i], mode='mlar')
                    h5_fill_dataset(h5path, self.regname+'/', 'snr_train', np.array(res_cp[1][i]), mode='snr')
                    h5_fill_dataset(h5path, self.regname+'/', 'snr_train', np.array(res_cm[1][i]), mode='snr')
                    h5_fill_dataset(h5path, self.regname+'/', 'labels_train', res_cp[2][i], mode='label')
                    h5_fill_dataset(h5path, self.regname+'/', 'labels_train', res_cm[2][i], mode='label')

                # Fill the H5 file with the validation samples
                for j in ind_valid:
                    h5_fill_dataset(h5path, self.regname+'/', 'mlar_valid', res_cp[0][j], mode='mlar')
                    h5_fill_dataset(h5path, self.regname+'/', 'mlar_valid', res_cm[0][j], mode='mlar')
                    h5_fill_dataset(h5path, self.regname+'/', 'snr_valid', np.array(res_cp[1][j]), mode='snr')
                    h5_fill_dataset(h5path, self.regname+'/', 'snr_valid', np.array(res_cm[1][j]), mode='snr')
                    h5_fill_dataset(h5path, self.regname+'/', 'labels_valid', res_cp[2][j], mode='label')
                    h5_fill_dataset(h5path, self.regname+'/', 'labels_valid', res_cm[2][j], mode='label')

            else:          
                self.mlar_cm.append(res_cm[0])
                self.mlar_cp.append(res_cp[0])
                self.snr_cm.append(res_cm[1])
                self.snr_cp.append(res_cp[1])
            

        if not self.h5file:
            self.mlar_cm = np.concatenate(self.mlar_cm)
            self.mlar_cp = np.concatenate(self.mlar_cp)
            self.snr_cm  = np.concatenate(self.snr_cm)
            self.snr_cp  = np.concatenate(self.snr_cp)

            self.remove_outliers()

            idx = np.random.choice(len(self.mlar_cp), int(len(self.mlar_cp)/5), replace=False)
            vip.fits.write_fits(self.save+'/Data/cp_mlar_'+str(self.regname)+'.fits', array=np.array(self.mlar_cp[idx]))
            vip.fits.write_fits(self.save+'/Data/cp_snr_'+str(self.regname)+'.fits', array=np.array(self.snr_cp[idx]))
            idx = np.random.choice(len(self.mlar_cm), int(len(self.mlar_cm)/5), replace=False)
            vip.fits.write_fits(self.save+'/Data/cm_mlar_'+str(self.regname)+'.fits', array=np.array(self.mlar_cm[idx]))
            vip.fits.write_fits(self.save+'/Data/cm_snr_'+str(self.regname)+'.fits', array=np.array(self.snr_cm[idx]))


        


    
        end = time.time()
        proc_time = np.round(int(end-start)/60, 2)
        print('Total execution time: '+str(proc_time)+' min.\n')

