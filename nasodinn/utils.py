
'''
    Helping routines such as multiprocessing-based processes, plotting, and minimal calculations. 
'''

__author__ = "Carles Cantero Mitjans"
__all__ = ['plot_random_sequences', 
           'read_set', 
           'snrmap', 
           'h5_create_file', 
           'h5_create_group', 
           'h5_create_dataset', 
           'h5_fill_dataset']

import vip_hci as vip
import numpy as np 
from hciplot import plot_frames
import scipy
import statsmodels.api as sm
import math
import os
import shutil
from vip_hci.config.utils_conf import pool_map, iterable
import psutil
import tensorflow as tf
import matplotlib.pyplot as plt 
from photutils.segmentation import detect_sources
from photutils.detection import find_peaks  
from skimage.draw import disk
import h5py
from tensorflow.keras.models import load_model


def mproc_shift(data):
    return vip.preproc.cube_shift(cube=data[0], shift_x=data[1], shift_y=data[2],
                                            imlib='opencv', border_mode='reflect', nproc=1)

def mproc_snr(res_cube, fwhm, pc, x, y):

    #return get_snr(res_cube[pc], y, x, fwhm)
    return vip.metrics.snr(res_cube[pc], (x, y), fwhm, plot=False, 
                          verbose=False, exclude_negative_lobes=False, 
                          full_output=False) 



def mproc_rescube(cube,pa, fwhm, sep, pc):

    return vip.psfsub.pca_annulus(cube, pa, pc, annulus_width=3*fwhm, 
                                        r_guess=sep, imlib='opencv', interpolation='lanczos4', 
                                        nproc=1)




def mproc_crop(res_cube, psize, x, y):
    ny, nx = res_cube.shape[-2], res_cube.shape[-1]
    half = psize // 2
    if (x - half) < 0 or (x + half) >= nx or \
       (y - half) < 0 or (y + half) >= ny:
        return np.zeros((res_cube.shape[0], psize, psize))
    return vip.preproc.cube_crop_frames(res_cube, size=psize, 
                                        xy=(x,y), verbose=False)

def get_snr(frame, y, x, fwhm):
    yy, xx = disk((y, x), fwhm / 2.)
    res = [vip.metrics.snr(frame, (x_, y_), fwhm, plot=False, verbose=False,
               exclude_negative_lobes=False, 
               full_output=True) for y_, x_
           in zip(yy, xx)]
    snr_pixels = np.array(res, dtype=object)[:, -1]
    # mean of the integrated fluxes (shifting the aperture)
    return np.mean(snr_pixels)




def mproc_crop_rescube(res_cube, fwhm, pclist, psize, x, y):
    ny, nx = res_cube.shape[-2], res_cube.shape[-1]
    half = psize // 2
    if (x - half) < 0 or (x + half) >= nx or \
       (y - half) < 0 or (y + half) >= ny:
        return [np.zeros((res_cube.shape[0], psize, psize)), 
                np.zeros(len(pclist))]
    mlar_seq = vip.preproc.cube_crop_frames(res_cube, size=psize, xy=(x,y), 
                                            verbose=False)
    snr_curve = []
    for pc in range(len(pclist)):
        snr = vip.metrics.snr(res_cube[pc], (x, y), fwhm, plot=False, 
                              verbose=False, exclude_negative_lobes=False, 
                              full_output=False)
        snr_curve.append(snr) 
    return [np.array(mlar_seq), np.array(snr_curve)]



def mproc_compute_snr(cube, psf, pa, pxscale, fwhm, pc_eval, data, mode):
    
    '''
        Function used only for multiprocessing. It is used for computing 
        the S/N of injections in annular PCA.
    '''
    d, t, f = data

    
    syntcube, yx = vip.fm.cube_inject_companions(cube, psf, pa, flevel=f, plsc=pxscale, 
                                                 rad_dists=d, theta=t, full_output=True, 
                                                 verbose=False)

    if mode=='pca':
        frame = vip.psfsub.pca_annulus(syntcube, pa, pc_eval, annulus_width=3*fwhm, 
                                    r_guess=d, imlib='opencv', interpolation='lanczos4', 
                                    nproc=1)
    if mode=='mean':
        frame = vip.psfsub.median_sub(syntcube, pa, fwhm, asize=fwhm, verbose=False,
                                      radius_int=(d-1.3*fwhm), imlib='opencv', mode='annular',
                                      interpolation='lanczos4', nproc=1)


    x = yx[0][1]
    y = yx[0][0]
    
    snr = vip.metrics.snr(frame, (x, y), fwhm, plot=False, verbose=False, 
                          exclude_negative_lobes=False, full_output=False)
    
    '''
    yy, xx = disk((y, x), fwhm)
    res = [vip.metrics.snr(frame, (x_, y_), fwhm, plot=False, verbose=False,
               exclude_negative_lobes=False, 
               full_output=True) for y_, x_
           in zip(yy, xx)]
    snr_pixels = np.array(res, dtype=object)[:, -1]
    snr= np.mean(snr_pixels)
    '''

    return [x, y, d, t, f, snr] 


def mproc_compute_rescube_injection(cube, pa, psf, pxscale, fwhm, pclist, rad, 
                                    flux_range, x, y, cx, cy):
    
    '''
        Function used only for multiprocessing. It is used for
        computing the residual cube of processed frames 
        with annular PCA after injecting companions
    '''
    
    d, th = vip.var.cart_to_pol(x, y, cx=cx, cy=cy, astro_convention=False)
    
    flux  = np.random.uniform(flux_range[0],flux_range[1],1)[0]

    syntcube, _ = vip.fm.cube_inject_companions(cube, psf, pa, flevel=flux, plsc=pxscale, 
                                                 rad_dists=d, theta=th, full_output=True, 
                                                 verbose=False)

    # Compute annular-PCA residual cube given the distance
    res_cube=[]
    for pc in pclist:
        ann  = vip.psfsub.pca_annulus(syntcube, pa, pc, annulus_width=3*fwhm, r_guess=rad, 
                                      imlib='opencv', interpolation='lanczos4', nproc=1)
        res_cube.append(ann)
    res_cube = np.array(res_cube)

    return res_cube


def mproc_compute_rescube(cube, pa, fwhm, pc, drot):
    """
        Function used only for multiprocessing. It is used to 
        generate the residual cube of ADI-PCA post-processed 
        frames.
    """
    frame = vip.psfsub.pca_annular(cube, pa, radius_int=round(fwhm/2), delta_rot=drot,
                                            fwhm=fwhm, asize=fwhm, ncomp=pc, 
                                            imlib='opencv', interpolation='lanczos4', 
                                            verbose=False, nproc=1)
    return frame


def pca_space(cube, inrad, outrad, variance, nframes):
    svd = vip.psfsub.SVDecomposer(cube, 'annular', inrad, outrad, verbose=False)
    pc = svd.cevr_to_ncomp(cevr=variance)

    if pc >= nframes:
        step = int(np.round(pc/nframes))
    else:
        step=1

    return np.arange(1,pc-step, step)


def normalize(array, mode='slice'):

    '''
        Function used for normalizing MLAR samples given a mode.
    '''
    
    n1, n2, n3, n4 = array.shape
    array = array.copy()

    if mode == 'slice':
        array_reshaped = array.reshape(n1 * n2, n3 * n4)
    elif mode == 'sample':
        array_reshaped = array.reshape(n1, n2 * n3 * n4)
    else:
        raise RuntimeError('Normalization mode not recognized')

    minvec = np.abs(np.min(array_reshaped, axis=1))
    array_reshaped += minvec[:, np.newaxis]
    maxvec = np.max(array_reshaped, axis=1)
    array_reshaped /= maxvec[:, np.newaxis]
    return array_reshaped.reshape(n1,n2,n3,n4)


def plot_random_sequences(n, mlar=None, label=None, vmin=False, vmax=False):
    
    """
        Function used for plotting random MLAR and S/N samples.
    """
    
    n_samples = len(mlar)
    indices = np.random.choice(n_samples,n, replace=False)

    for ind in indices:
        if label is not None:
            plot_frames(tuple(mlar[ind]), label='i='+str(ind)+'\nlabel='+str(label[ind]), 
                        label_size=30, axis=False, vmin=0, vmax=1)
        else:
            if vmin==False and vmax==False:
                plot_frames(tuple(mlar[ind]), label='i='+str(ind), label_size=30, axis=False)
            else:
                plot_frames(tuple(mlar[ind]), label='i='+str(ind), label_size=30, axis=False, 
                        vmin=vmin, vmax=vmax)

            
def compute_fwhm(psf):
    """
        Function for computing the FWHM given the PSF. It uses a Gaussian fit.
    """
    fwhm = vip.var.fit_2dgaussian(psf, crop=True, cropsize=9, debug=False)
    fwhm = np.ceil(float(np.mean([fwhm.fwhm_x.values[0], fwhm.fwhm_y.values[0]])))
    return fwhm


def normality_test(x, test):
    """
        Function for computing different normality tests.
    """
    if test=='sw' or test=='all':
        sw = scipy.stats.shapiro(x).pvalue
        pv=np.copy(sw)
    if test=='ad' or test=='all':
        ad = scipy.stats.anderson(x, dist='norm')[0] #at alpha=0.05
        AD = ad*(1 + (.75/50) + 2.25/(50**2))
        if AD >= .6:
            p = math.exp(1.2937 - 5.709*AD - .0186*(AD**2))
        elif AD >=.34:
            p = math.exp(.9177 - 4.279*AD - 1.38*(AD**2))
        elif AD >.2:
            p = 1 - math.exp(-8.318 + 42.796*AD - 59.938*(AD**2))
        else:
            p = 1 - math.exp(-13.436 + 101.14*AD - 223.73*(AD**2))
        pv=np.copy(p)
    if test=='ak' or test=='all':
        ak = scipy.stats.normaltest(x).pvalue
        pv=np.copy(ak)
    if test=='li' or test=='all':
        li = sm.stats.diagnostic.lilliefors(x, dist='norm')[1]
        pv=np.copy(li)
    
    if test=='all':
        return [sw, p, ak, li]
    else:
        return pv
    

def newfolder(folder_name):
    """
        Function for creating a new folder.
    """
    try:
        shutil.rmtree(folder_name)
    except FileNotFoundError:
        pass
    ensure_folders(folder_name)
    absolute_path = os.path.abspath(folder_name)
    print('The folder ' + str(absolute_path) + ' has been created.')


def ensure_folders(folder_name):
    """
        Function for creating the output folder and its subfolders if they do
        not exist. Nothing already there is removed.
    """
    for sub in ("Models", "Injection_fluxes", "Detection_map", "Regimes"):
        os.makedirs(os.path.join(folder_name, sub), exist_ok=True)



def compute_snrmap(frame, fwhm, nproc=1):
    return vip.metrics.snrmap(frame, fwhm, nproc=nproc,verbose=False) 

def compute_ppf(cube, pa, fwhm, mode='pca', pc=5, drot=1, imlib='opencv'):
    if mode=='medsub':
        return vip.psfsub.median_sub(cube, pa, fwhm=fwhm, radius_int=fwhm, asize=fwhm, 
                                     verbose=False)
    elif mode=='fpca':
        return vip.psfsub.pca(cube, pa, ncomp=pc, imlib=imlib, nproc=1, delta_rot=drot, 
                              verbose=False)
    elif mode=='apca':
        return vip.psfsub.pca_annular(cube, pa, radius_int=2*fwhm, fwhm=fwhm, asize=fwhm, 
                                      delta_rot=drot,
                                      ncomp=pc, nproc=1, imlib=imlib, verbose=False)
    elif mode=='nmf':
        return vip.psfsub.nmf(cube,pa,pc,delta_rot=drot,fwhm=fwhm,verbose=False)
    elif mode=='anmf':
        return vip.psfsub.nmf_annular(cube,pa, radius_int=2*fwhm, fwhm=fwhm, asize=fwhm, 
                                      delta_rot=1, ncomp=5, imlib=imlib, verbose=False)
    else:
        print('Wrong mode!')
        
def snrmap(cubes, pas, fwhms, mode='pca', pc=5, drot=1, imlib='opencv', nproc=5):
    if not isinstance(cubes, list):
        ppf    = compute_ppf(cubes, pas, fwhms, mode, pc, drot, imlib)
        snrmap = compute_snrmap(ppf, fwhms, nproc)
        return snrmap
    else:
        print('# cubes = ',len(cubes))
        if len(pas)==len(cubes) and len(fwhms)==len(cubes):
            res = pool_map(nproc, compute_ppf, iterable(cubes), iterable(pas), 
                           iterable(fwhms), mode, pc, drot, imlib)
            res = pool_map(nproc, compute_snrmap, iterable(res), iterable(fwhms))
        else:
            print('pas or fwhms do not have same number od cases as cubes')
        return res

def read_set(foldername, cube_crop_size=300, psf_crop_size=20, drop=False):

    cube = vip.fits.open_fits(foldername+'cube', verbose = False)
    cube = vip.preproc.cube_crop_frames(cube, size=cube_crop_size, verbose = False)
    if drop:
        nframes = cube.shape[0]
        ind = np.arange(0,nframes,drop)
        cube = cube[ind]
        print('Cube has been reduce. New shape: ', cube.shape)

    pa = []
    with open(foldername+'pa.txt', 'r') as file:
        for line in file:
            pa.append(float(line.strip()))
    pa = np.array(pa)
    if drop:
        pa = pa[ind]

    psf = vip.fits.open_fits(foldername+'psf', verbose = False)
    psfn = vip.fm.normalize_psf(psf, size=psf_crop_size, verbose = False)

    fwhm = vip.var.fit_2dgaussian(psfn, crop=True, cropsize=9, debug=False)
    fwhm = round(float(np.mean([fwhm.fwhm_x.values[0], fwhm.fwhm_y.values[0]])))
    return cube, pa, psf, psfn, fwhm


def save_parameters_to_file(parameters, filename):
    with open(filename, 'w') as f:
        for key, value in parameters.items():
            f.write(f"{key}: {value}\n")
                


def print_system_info():
    cpu_info = f"Cores= {psutil.cpu_count(logical=False)}, Threads= {psutil.cpu_count()}"
    gpu_devices = tf.config.experimental.list_physical_devices('GPU')
    if gpu_devices:
        print("GPU:")
        for gpu in gpu_devices:
            gpu_info = f"    Name: {gpu.name}, Compute Capability: {tf.test.gpu_device_name()}"
    else:
            gpu_info = 'Not detected'

    print('\nPhysical devices detected\n-------------------------')
    print('CPU: '+cpu_info)
    print('GPU: '+gpu_info)
    print('\n')


def binary_maps(detmap, thr):
    segments  = detect_sources(detmap, thr, 1, connectivity=4)
    coords=[]
    if segments:
        binmap = (segments.data != 0)
        table_peaks = find_peaks(detmap, thr)
        for i in range(len(table_peaks)):
            x=table_peaks[i]['x_peak']
            y=table_peaks[i]['y_peak']
            coords.append((x,y))
    else:
        binmap = np.zeros_like(detmap)
    
    label = 'Model confidence: '+str(int(thr*100))+' %'
    return binmap, label, coords

def h5_create_file(h5name):
        with h5py.File(h5name, "a") as f:
            pass 

def h5_create_group(h5name, name, where='/'):
    path = where + name
    with h5py.File(h5name, "a") as f:
        if path in f:
            del f[path] 
        f.create_group(path)

def h5_create_dataset(h5name, where, name, shape, maxshape):
    path = where + name
    with h5py.File(h5name, "a") as f:
        if path in f:
            del f[path] 
        
        f.create_dataset(path, shape, maxshape=maxshape, 
                            chunks=True, dtype=float)
        
def h5_fill_dataset(h5name, where, dataset_name, data, mode, reshape=False):
    path = where + dataset_name
    with h5py.File(h5name, "a") as f:
        if mode=='mlar':
            if reshape:
                f[path].resize((f[path].shape[0] + 1, 
                                data.shape[0], 
                                data.shape[1], 
                                data.shape[2],
                                1))
            else:
                f[path].resize((f[path].shape[0] + 1, 
                                data.shape[0], 
                                data.shape[1], 
                                data.shape[2]))
        

            f[path][-1:] = data

        if mode=='snr':
            if reshape:
                f[path].resize((f[path].shape[0] + 1,))
            else:
                f[path].resize((f[path].shape[0] + 1, 
                                data.shape[0]))
            f[path][-1:] = data
        if mode=='label':
            f[path].resize((f[path].shape[0] + 1,))
            f[path][-1:] = data


def get_data_h5(folder, regime=[7,8], set='train', group=None, plot='mlar', n=20, print_label=False):
    file = h5py.File(folder+'/Models/data.h5')
    print(file.keys())
    inn = str(regime[0])
    out = str(regime[1])

    mlar   = np.array(file['reg_'+inn+'_'+out+'/mlar_'+set])
    snr    = np.array(file['reg_'+inn+'_'+out+'/snr_'+set])
    label  = np.array(file['reg_'+inn+'_'+out+'/labels_'+set])

    if group=='c+':
        idx_cplus  = [index for index, value in enumerate(label) if value == 1]
        mlar  = mlar[idx_cplus]
        snr   = snr[idx_cplus]
        label = label[idx_cplus]

    elif group=='c-':
        idx_cminus = [index for index, value in enumerate(label) if value == 0]
        mlar  = mlar[idx_cminus]
        snr   = snr[idx_cminus]
        label = label[idx_cminus]
    
    else:
        pass

    if plot:
        for i in range(n):
            if plot=='mlar' or plot=='all':
                plot_frames(mlar[i])
            if plot=='snr'or plot=='all':
                plt.figure(dpi=50)
                plt.plot(snr[i], marker='o')
                plt.ylabel('S/N')
                plt.xlabel('PCs')
                plt.show()
            if print_label==True or plot=='all':
                print(label[i])
    
    return mlar, snr, label


def load_trained_model(filename, summary=False):
    model = load_model(filename)
    if summary:
        model.summary()
    return model    


   
                
  
    

