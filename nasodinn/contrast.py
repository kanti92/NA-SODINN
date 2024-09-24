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
from .utils import (compute_fwhm, mproc_snr, mproc_crop, normalize, plot_random_sequences, pca_space, mproc_rescube)
from .predictor import predict 


class contrast_curve:

    def __init__(self, cube, pa, psf, psfn, model, ini_flux, regime, fwhm, pxscale, detmap, patch_size, maxvar, nfr_seq, pc_range, 
                 completeness=0.9, n_fc=20, threshold=0.9,  foldername='./test', nproc=6):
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
        self.threshold = threshold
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

        newvar = np.copy(self.maxvar)
        while len(self.pclist)<self.nfr_seq: 
            newvar = newvar+0.002
            self.pclist = pca_space(self.cube, 
                                    self.regime[0]*self.fwhm, 
                                    self.regime[-1]*self.fwhm, 
                                    newvar, self.nfr_seq)
            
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
            detmap[y][x] = scores[i]

        #plot_frames((cubefc[0], detmap), show_center=True)
   
        sodinn_binary=vip.metrics.compute_binary_map(detmap, [threshold], (x_fc, y_fc), self.fwhm, npix=npixs,
                                                     overlap_threshold=0.7, max_blob_fact=2,plot=False,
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

        print('Detection threshold: ', self.threshold)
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

        #print('Ini flux = ', self.ini_flux)
        ini_flux_in = np.copy(self.ini_flux)

        # Carles code to test
        for k in range(0,len(self.regime)):

            sep   = self.regime[k]
            print('Annulus: ', sep)

            if k ==0:
                level = self.ini_flux[k]
            else:
                level = level*0.95

            pos_detect=[] 
            close=[]
            todetect = round(self.completeness*self.n_fc)
            it=1
            detected=0
            min_fluxes=[]
            max_fluxes=[]
            while detected!=todetect:

                pos_detect=[] 

                if it>10 and len(close)==0:
                    level = 0 
                    break

                if len(close)>0 and it>4:
                    level = np.min(close)
                    detected = todetect
                    break

                start = time.time()
                for az in range(0,self.n_fc):
                    detections, fps =  self.mproc_inference(sep*self.fwhm, az, level, self.threshold, 1)
                    if detections>0 and fps==0:
                        pos_detect.append(az) 
                end = time.time()

                print('\tit:'+str(it)+' Flux:'+str(level)+' ('+str(len(pos_detect))+'/'+str(todetect)+' detections) time:'+str(np.round((end-start)/60))+' min.')
                
                diff = len(pos_detect)-todetect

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
                    

                detected = len(pos_detect)
                it+=1

            
            # Loop for precision
            while detected==todetect:
                level = level*0.99
                pos_detect=[] 

                start = time.time()
                for az in range(0,self.n_fc):
                    detections, fps =  self.mproc_inference(sep*self.fwhm, az, level, self.threshold, 1)
                    if detections>0 and fps==0:
                        pos_detect.append(az) 

                end = time.time()
            
                print('\tFlux*: '+str(level)+' ('+str(len(pos_detect))+'/'+str(todetect)+' detections) time: '+str(np.round((end-start)/60))+' min.')

                diff = len(pos_detect)-todetect
                detected = len(pos_detect)

                if diff<0:
                    break



            print('\tContrast: ', level/scaling_factor)
            self.ccurve[k]=level/scaling_factor
            self.fcurve[k]=level
            np.save(self.foldername+'/Detection_map/contrast_ann_'+str(sep)+'_.npy', float(level/scaling_factor))




        '''
        # For each annulus ...
        for k in range(0,len(self.regime)):

            sep   = self.regime[k]
            if k ==0:
                level = self.ini_flux[k]


            pos_detect = []

            start = time.time()

            print('Annulus '+str(sep)+' with flux '+str(level)+'.')
            detect_bound=[None,None]
            level_bound=[None,None]

            print('1st while...')
            while len(pos_detect)==0:

                pos_detect=[] 
                pos_non_detect=[]
                val_detect=[] 
                val_non_detect=[]

                print('\tFlux now is '+str(level))

                print('\tstarting the loop')
                for az in range(0,self.n_fc):
                    start_loop1 = time.time()
                    detections, fps =  self.mproc_inference(sep*self.fwhm, az, level, self.threshold, 1)

                    if detections>0 and fps==0:
                        pos_detect.append(az) 
                        #val_detect.append(res_i[3])
                    else:
                        pos_non_detect.append(az)
                        #val_non_detect.append(res_i[3])
                    end_loop1 = time.time()
                    time_loop1 = end_loop1-start_loop1
                    #print('\t'+str(az+1)+' azimuth = '+str(int(time_loop1))+' sec.')

    
                if len(pos_detect)==0: 
                    level=level*1.5

                print('\t'+str(len(pos_detect))+' are detected')
                print('\t'+str(len(pos_non_detect))+' are not detected')

                

            if len(pos_detect)>round(self.completeness*self.n_fc):
                detect_bound[1]=len(pos_detect)
                level_bound[1]=level

            elif len(pos_detect)<round(self.completeness*self.n_fc):
                detect_bound[0]=len(pos_detect)
                level_bound[0]=level            
                pos_non_detect_temp=pos_non_detect.copy()
                #val_non_detect_temp=val_non_detect.copy()
                pos_detect_temp=pos_detect.copy()
                #val_detect_temp=val_detect.copy()
            
            perc=len(pos_detect)/self.n_fc  
            print("Initialization done: current percentage "+"{}".format(perc))    
            print('Detect bounds: ', detect_bound)
            print('Level bounds: ', level_bound)



            print('\n2nd while...')
            # find the boundaries fluxes 0% 
            # (decrease the injected flux until all injections are below the threshold), 
            # and 100% 
            # (increase the injected flux until all injections are above the threshold).
            while (detect_bound[0]==None or detect_bound[1]==None) and len(pos_detect)!=round(self.completeness*self.n_fc):

                if detect_bound[0]==None:
                    print('\tEntra en bound[0]')
                    level=level*0.5
                    print('\t\tFlux now is '+str(level))
                    pos_detect=[] 
                    pos_non_detect=[]
                    val_detect=[] 
                    val_non_detect=[] 

                    print('\tstarting the loop')
                    for az in range(0,self.n_fc):
                        start_loop2 = time.time()
                        detections, fps =  self.mproc_inference(sep*self.fwhm, az, level, self.threshold, 1)

                        if detections>0 and fps==0:
                            pos_detect.append(az) 
                            #val_detect.append(res_i[3])
                        else:
                            pos_non_detect.append(az)
                            #val_non_detect.append(res_i[3])
                        end_loop2 = time.time()
                        time_loop2 = end_loop2-start_loop2
                        #print('\t'+str(az+1)+' azimuth = '+str(int(time_loop2))+' sec.')

                    print('\t\t'+str(len(pos_detect))+' are detected')
                    print('\t\t'+str(len(pos_non_detect))+' are not detected')


                    if len(pos_detect)>round(self.completeness*self.n_fc) and level_bound[1]>level:
                            detect_bound[1]=len(pos_detect)
                            level_bound[1]=level

                    elif len(pos_detect)<round(self.completeness*self.n_fc):
                        detect_bound[0]=len(pos_detect)
                        level_bound[0]=level 

                        pos_non_detect_temp=pos_non_detect.copy()
                        #val_non_detect_temp=val_non_detect.copy()
                        pos_detect_temp=pos_detect.copy()
                        #val_detect_temp=val_detect.copy()
                    print('\t\tDetect bounds: ', detect_bound)
                    print('\t\tLevel bounds: ', level_bound)
                    

                elif detect_bound[1]==None:

                    print('\tEntra en bound[1]')
                    level=level*1.5
                    print('\t\tFlux now is {}'.format(level))

                    it=len(pos_non_detect)-1 
                    print('\t\tit: ', it)

                    print('\tstarting the loop')
                    for az in range(0,self.n_fc):
                        start_loop3 = time.time()
                        detections, fps =  self.mproc_inference(sep*self.fwhm, az, level, self.threshold, 1)

                        if detections>0 and fps==0:
                            pos_detect.append(az) 
                            #val_detect.append(res_i[3])
                            del pos_non_detect[it]
                            #del val_non_detect[it]
                        else:
                            pos_non_detect.append(az)
                            #val_non_detect.append(res_i[3])
                        it-=1
                        end_loop3 = time.time()
                        time_loop3 = end_loop3-start_loop3
                        #print('\t'+str(az+1)+' azimuth = '+str(int(time_loop3))+' sec.')

                    if len(pos_detect)>round(self.completeness*self.n_fc):
                        detect_bound[1]=len(pos_detect)
                        level_bound[1]=level
                    elif len(pos_detect)<round(self.completeness*self.n_fc)  and level_bound[0]<level:
                        detect_bound[0]=len(pos_detect)
                        level_bound[0]=level
                        pos_non_detect_temp=pos_non_detect.copy()
                        #val_non_detect_temp=val_non_detect.copy()
                        pos_detect_temp=pos_detect.copy()
                        #val_detect_temp=val_detect.copy()

                    print('\t'+str(len(pos_detect))+' are detected')
                    print('\t'+str(len(pos_non_detect))+' are not detected')

                


            if len(pos_detect)!=round(self.completeness*self.n_fc):
                #print("Boundaries defined "+"{}".format(detect_bound[0]/self.n_fc)+" {}".format(detect_bound[1]/self.n_fc)) 
                pos_non_detect=pos_non_detect_temp.copy()
                #val_non_detect=val_non_detect_temp.copy()
                pos_detect=pos_detect_temp.copy()
                #val_detect=val_detect_temp.copy()


            print('\n3rd while...')
            # find the in-between completeness until you reach your choice of completeness percentage.
            while len(pos_detect)!=round(self.completeness*self.n_fc) and (level_bound[1]-level_bound[0])/level_bound[0]>1e-4:

                                
                level=level_bound[0]+(level_bound[1]-level_bound[0])/(detect_bound[1]-detect_bound[0])*(self.completeness*self.n_fc-detect_bound[0])
                print('\tlevel now is {}'.format(level))

                it=len(pos_non_detect)-1  
                t = -np.sort(-np.array(pos_non_detect))
                print('\tit: ', it)
                #print('\tt: ', t)
                print('\tstarting the loop...')
                for az in t:
                    start_loop4 = time.time()
                    detections, fps =  self.mproc_inference(sep*self.fwhm, az, level, self.threshold, 1)

                    if detections>0 and fps==0:
                        pos_detect.append(az) 
                        #val_detect.append(res_i[3])
                        del pos_non_detect[it]
                        #del val_non_detect[it]
                    it-=1
                    end_loop4 = time.time()
                    time_loop4 = end_loop4-start_loop4
                    #print('\t'+str(az+1)+' azimuth = '+str(int(time_loop2))+' sec.')
                print('\t'+str(len(pos_detect))+' are detected')
                print('\t'+str(len(pos_non_detect))+' are not detected')
                       
                if len(pos_detect)>round(self.completeness*self.n_fc):
                    detect_bound[1]=len(pos_detect)
                    level_bound[1]=level
                elif len(pos_detect)<round(self.completeness*self.n_fc)  and level_bound[0]<level:
                    detect_bound[0]=len(pos_detect)
                    level_bound[0]=level
                    pos_non_detect_temp=pos_non_detect.copy()
                    #val_non_detect_temp=val_non_detect.copy()
                    pos_detect_temp=pos_detect.copy()
                    #val_detect_temp=val_detect.copy()               
                
                if len(pos_detect)!=round(self.completeness*self.n_fc):
                    pos_non_detect=pos_non_detect_temp.copy()
                    #val_non_detect=val_non_detect_temp.copy()
                    pos_detect=pos_detect_temp.copy()
                    #val_detect=val_detect_temp.copy()
                    #print("Current boundaries "+"{}".format(detect_bound[0]/self.n_fc)+" {}".format(detect_bound[1]/self.n_fc)) 

            print("Distance with scaling factor: "+"{}".format(sep)+" Final contrast "+"{}".format(level/scaling_factor))  
            print("Distance without scaling factor: "+"{}".format(sep)+" Final contrast "+"{}".format(level/sum_psf)) 

            self.ccurve[k]=level/scaling_factor
            self.fcurve[k]=level
            ini_flux=ini_flux_in*(self.fcurve[0:(k+1)]/ini_flux_in[0:(k+1)]).sum()/(k+1)

            end = time.time()
            time_sec = end-start
            time_min = time_sec/60
            time_min = np.round(time_min,1)
            print('Execution time = ' +str(time_min)+' min.')
            print('')
    '''

        

