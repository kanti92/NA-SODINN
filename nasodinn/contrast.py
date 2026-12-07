#! /usr/bin/env python

__author__ = "Mariam Sabalbal, Carles Cantero Mitjans"
__all__ = ['contrast_curve']

import time
import datetime
import numpy as np 
import vip_hci as vip
from .utils import (compute_fwhm, normalize, pca_space, residual_cube, annulus_samples, 
                    patch_fits)


class contrast_curve:

    """
        Python object for the NA-SODINN exoplanet detection algorithm (Cantero et al. 2026).

        Description
        -----------
        Completeness-based contrast curve of a noise regime. At each annulus, 'n_fc' fake 
        companions are injected one by one at different azimuths and the flux is adjusted 
        until the requested fraction of them ('completeness') is recovered in the binary 
        detection map obtained with the F1 threshold of the annulus. The contrast is the 
        final flux divided by the flux of the star in a 1-FWHM aperture.

        Parameters
        ----------
        ini_flux : list
            Starting flux of the search in each annulus of 'regime' (the lower limit of the 
            flux range estimated by the generator).
        regime : list
            Annuli (in lambda/D units) at which the contrast is computed.
        list_thr : list
            F1 detection threshold of each annulus of 'regime'.
        completeness : float
            Fraction of the companions that must be recovered. Default is 0.9.
        n_fc : integer
            Number of azimuths (companions) per annulus. Default is 20.
    """

    # Maximum number of iterations of the coarse and the fine search
    max_it_coarse = 10
    max_it_fine   = 7


    def __init__(self, cube, pa, psf, psfn, model, ini_flux, regime, fwhm, pxscale, detmap, 
                 patch_size, maxvar, nfr_seq, pc_range, completeness=0.9, n_fc=20, list_thr=None,  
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
        self.thresholds = np.atleast_1d(list_thr)
        self.ini_flux = np.atleast_1d(ini_flux)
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

        if len(self.thresholds) != len(self.regime) or len(self.ini_flux) != len(self.regime):
            raise ValueError('list_thr and ini_flux must have one value per annulus of the regime')

        print('pclist = ', self.pclist)


    def mproc_inference(self, sep, az, flux, threshold=0.9, npixs=1):

        '''
            Inject one companion of flux 'flux' at the azimuth 'az' of the annulus 'sep' 
            (pixels), score the annulus with the model and count the detections and false 
            positives at 'threshold'.
        '''

        # Injection
        cubefc, yx_fc = vip.fm.cube_inject_companions(self.cube, self.psfn, self.pa, flevel=flux, 
                                                      rad_dists=sep, plsc=self.pxscale, 
                                                      theta=az/self.n_fc*360, n_branches=1,
                                                      verbose=False, full_output=True)
        # Coordinates of injection
        y_fc, x_fc = yx_fc[0]

        # Compute annular-PCA residual cube
        res_cube = residual_cube(cubefc, self.pa, self.fwhm, sep, self.pclist, self.nproc)

        # Compute all pixels in the annulus whose patch fits inside the frame
        self.x_inf, self.y_inf = vip.var.get_annulus_segments(data= self.cube[0], 
                                                              inner_radius=sep-self.fwhm/2, 
                                                              width=self.fwhm, nsegm=1, 
                                                              mode='ind')[0]
        mask = patch_fits(self.x_inf, self.y_inf, self.patch_size, self.cube[0].shape)
        self.x_inf, self.y_inf = self.x_inf[mask], self.y_inf[mask]
        
        # MLAR sequences and S/N curves, normalized
        mlar_inf, snr_inf = annulus_samples(res_cube, self.fwhm, self.pclist, self.patch_size, 
                                            self.x_inf, self.y_inf, self.nproc)
        mlar_inf = normalize(mlar_inf, mode='slice')
        mlar_inf = mlar_inf.reshape(mlar_inf.shape + (1,))

        # Predict class for all generated data
        scores = self.model.predict([mlar_inf, snr_inf], verbose=False)
        scores = np.array(scores).flatten()

        # Fill the map with inference values
        detmap = np.zeros_like(self.cube[0])
        for i in range(len(scores)):
            x = self.x_inf[i]
            y = self.y_inf[i]
            detmap[y][x] = scores[i]

        sodinn_binary=vip.metrics.compute_binary_map(detmap, [threshold], (x_fc, y_fc), self.fwhm, 
                                                     npix=npixs,overlap_threshold=0.7, 
                                                     max_blob_fact=2,plot=False,
                                                     debug=False)
            
        return sodinn_binary[0][0],sodinn_binary[1][0]
    

    def count_detections(self, sep, level, threshold):

        '''
            Number of azimuths at which a companion of flux 'level' is recovered without 
            false positives.
        '''

        detected = 0
        for az in range(0,self.n_fc):
            detections, fps =  self.mproc_inference(sep*self.fwhm, az, level, threshold, 1)
            if detections>0 and fps==0:
                detected += 1
        return detected


    def run(self):

        ctime = datetime.datetime.now()
        timenow = ctime.strftime("%H:%M:%S")
        datenow = ctime.strftime("%Y-%m-%d")

        self.regname = 'reg_'+str(self.regime[0])+'_'+str(self.regime[-1])

        print(19*'--')
        msg = '\033[1mContrast \033[0m running ({}-{} λ/D regime)'.format(self.regime[0], 
                                                                                self.regime[-1])
        print(msg)
        print('Starting time: '+str(datenow)+' ('+str(timenow)+')')
        print(19*'--')

        print('Optimal detection thresholds: ', self.thresholds)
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

        # Start the loop to compute contrast per annulus
        level = 0
        for k in range(0,len(self.regime)):

            sep   = self.regime[k]
            threshold = self.thresholds[k]
            print('Annulus: ', sep)
            print('Optimal threshold: ', threshold)
            print('Initial flux: ', self.ini_flux[k])

            # Starting flux: the one of the previous annulus (the contrast decreases 
            # outwards), or the initial flux of the annulus for the first one or if the 
            # previous search failed
            if k==0 or level==0:
                level = self.ini_flux[k]
            else:
                level = level*0.95

            # List to save values
            close=[]
            todetect = round(self.completeness*self.n_fc)
            it=1
            detected=0
            min_fluxes=[]
            max_fluxes=[]
            last_good=None    # last flux that reached the completeness

            # Coarse search: halve or multiply the flux until the number of detections 
            # matches the completeness
            while detected!=todetect:

                if it>self.max_it_coarse and len(close)==0:
                    level = 0 
                    break

                if len(close)>0 and it>6:
                    level = np.min(close)
                    detected = todetect
                    break

                start = time.time()
                detected = self.count_detections(sep, level, threshold)
                end = time.time()

                diff = detected-todetect
                if diff>=0:
                    last_good = level

                print(f"\tit: {it} Flux: {np.round(level, 3)} Time: {np.round((end-start)/60)} min. "
                      f"To detect: {todetect} / Detected: {detected} / Injections: {self.n_fc}")
                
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

            # Fine search: small steps in the direction of the difference. When the flux 
            # is decreased, the flux kept is the last one that reached the completeness.
            if level>0:
                todetect = round(self.completeness*self.n_fc)
                if diff>0:
                    factor, tag = 0.96, 'Flux**'
                elif diff<0:
                    factor, tag = 1.05, 'Flux***'
                else:
                    factor, tag = 0.98, 'Flux*'

                it=0
                while True:
                    detected = self.count_detections(sep, level, threshold)
                    diff = detected-todetect
                    print(f"\t{tag}: {np.round(level, 3)} Diff: {diff} "
                          f"To detect: {todetect} / Detected: {detected} / Injections: {self.n_fc}")
                    it+=1
                    if diff>=0:
                        last_good = level
                    if factor>1 and diff>=0:
                        break
                    if (factor<1 and diff<0) or it>self.max_it_fine:
                        break
                    level = level*factor

                if factor<1 and last_good is not None:
                    level = last_good

            print('\tContrast: ', level/scaling_factor)
            self.ccurve[k]=float(level/scaling_factor)
            self.fcurve[k]=level
            np.save(self.foldername+'/Detection_map/contrast_ann_'+str(sep)+'_.npy', float(level/scaling_factor))

        np.save(self.foldername+'/Detection_map/contrast_fluxes_'+self.regname+'.npy', self.fcurve)
