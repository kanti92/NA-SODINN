
'''
    Helping routines such as multiprocessing-based processes, plotting, and minimal calculations. 
'''

__author__ = "Carles Cantero Mitjans"
__all__ = ['plot_random_sequences', 
           'read_set', 
           'load_trained_model']

import vip_hci as vip
import numpy as np 
from hciplot import plot_frames
import scipy
import statsmodels.api as sm
import math
import os
import shutil
import psutil
from joblib import Parallel, delayed


def mproc_snr(res_cube, fwhm, pc, x, y):

    return vip.metrics.snr(res_cube[pc], (x, y), fwhm, plot=False, 
                          verbose=False, exclude_negative_lobes=False, 
                          full_output=False) 


def mproc_rescube(cube, pa, fwhm, sep, pc):

    return vip.psfsub.pca_annulus(cube, pa, pc, annulus_width=3*fwhm, 
                                        r_guess=sep, imlib='opencv', interpolation='lanczos4', 
                                        nproc=1)


def residual_cube(cube, pa, fwhm, sep, pclist, nproc=1):

    '''
        Annular-PCA residual cube of the annulus centred at 'sep' pixels: one post-processed 
        frame per principal component in 'pclist'. The PCs are processed in parallel.
    '''

    res = Parallel(n_jobs=nproc, verbose=0)(
        delayed(mproc_rescube)(cube, pa, fwhm, sep, pc)
        for pc in pclist
    )
    return np.array(res)


def mproc_crop(res_cube, psize, x, y):
    ny, nx = res_cube.shape[-2], res_cube.shape[-1]
    half = psize // 2
    if (x - half) < 0 or (x + half) >= nx or \
       (y - half) < 0 or (y + half) >= ny:
        return np.zeros((res_cube.shape[0], psize, psize))
    return vip.preproc.cube_crop_frames(res_cube, size=psize, 
                                        xy=(x,y), verbose=False)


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


def mproc_crop_rescube_chunk(res_cube, fwhm, pclist, psize, x, y):

    '''
        Function used only for multiprocessing. Patch sequences and S/N curves of a 
        chunk of pixels.
    '''

    return [mproc_crop_rescube(res_cube, fwhm, pclist, psize, xi, yi) for xi, yi in zip(x, y)]


def annulus_samples(res_cube, fwhm, pclist, psize, x, y, nproc=1):

    '''
        Patch sequences (MLAR) and S/N curves of a list of pixels (x, y) of a residual cube. 
        The pixels are split in 'nproc' chunks processed in parallel (one copy of the 
        residual cube per chunk). It returns two arrays with shapes 
        (npixels, npcs, psize, psize) and (npixels, npcs).
    '''

    x, y = np.asarray(x), np.asarray(y)
    nchunks = max(1, min(nproc, len(x)))
    chunks = np.array_split(np.arange(len(x)), nchunks)
    res = Parallel(n_jobs=nproc, verbose=0, max_nbytes=None)(
        delayed(mproc_crop_rescube_chunk)(res_cube, fwhm, pclist, psize, x[c], y[c])
        for c in chunks
    )
    res = [row for chunk in res for row in chunk]
    mlar = np.array([row[0] for row in res])
    snr  = np.array([row[1] for row in res])
    return mlar, snr


def patch_fits(x, y, psize, frame_shape):

    '''
        Mask of the pixels (x, y) whose square patch of 'psize' pixels fits inside the frame.
    '''

    ny, nx = frame_shape
    half = psize // 2
    x, y = np.asarray(x), np.asarray(y)
    return ((x - half) >= 0) & ((x + half) < nx) & ((y - half) >= 0) & ((y + half) < ny)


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

    return [x, y, d, t, f, snr] 


def mproc_compute_rescube_injection(cube, pa, psf, pxscale, fwhm, pclist, rad, 
                                    flux, x, y, cx, cy):
    
    '''
        Function used only for multiprocessing. It is used for
        computing the residual cube of processed frames 
        with annular PCA after injecting a companion of flux 'flux' at (x, y).
    '''
    
    d, th = vip.var.cart_to_pol(x, y, cx=cx, cy=cy, astro_convention=False)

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


def mproc_cplus_sample(cube, pa, psf, pxscale, fwhm, pclist, rad, flux, psize, x, y, cx, cy):

    '''
        Function used only for multiprocessing. One C+ sample: injection at (x, y), 
        annular-PCA residual cube, patch sequence and S/N curve. Cropping inside the 
        worker keeps only the patch in memory instead of the full residual cube.
    '''

    res_cube = mproc_compute_rescube_injection(cube, pa, psf, pxscale, fwhm, pclist, rad, 
                                               flux, x, y, cx, cy)
    return mproc_crop_rescube(res_cube, fwhm, pclist, psize, x, y)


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

    """
        List of principal components, from 1 to the PC that explains 'variance' of the 
        annulus between 'inrad' and 'outrad', with at most 'nframes' elements.
    """

    svd = vip.psfsub.SVDecomposer(cube, 'annular', inrad, outrad, verbose=False)
    pc = svd.cevr_to_ncomp(cevr=variance)

    if pc >= nframes:
        step = int(np.round(pc/nframes))
    else:
        step=1

    return np.arange(1, pc+1, step)


def normalize(array, mode='slice'):

    '''
        Function used for normalizing MLAR samples given a mode. Each slice (or sample) is 
        shifted to a minimum of zero and divided by its maximum. Constant slices are left 
        at zero.
    '''
    
    n1, n2, n3, n4 = array.shape
    array = array.copy()

    if mode == 'slice':
        array_reshaped = array.reshape(n1 * n2, n3 * n4)
    elif mode == 'sample':
        array_reshaped = array.reshape(n1, n2 * n3 * n4)
    else:
        raise RuntimeError('Normalization mode not recognized')

    minvec = np.min(array_reshaped, axis=1)
    array_reshaped -= minvec[:, np.newaxis]
    maxvec = np.max(array_reshaped, axis=1)
    maxvec[maxvec == 0] = 1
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


def read_set(foldername, cube_crop_size=300, psf_crop_size=20, drop=False):

    cube = vip.fits.open_fits(foldername+'cube', verbose = False)
    cube = vip.preproc.cube_crop_frames(cube, size=cube_crop_size, verbose = False)
    if drop:
        nframes = cube.shape[0]
        ind = np.arange(0,nframes,drop)
        cube = cube[ind]
        print('Cube has been reduced. New shape: ', cube.shape)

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
                

def print_system_info(backend='tensorflow'):
    cpu_info = f"Cores= {psutil.cpu_count(logical=False)}, Threads= {psutil.cpu_count()}"
    if backend == 'pytorch':
        import torch
        if torch.cuda.is_available():
            gpu_info = ', '.join(torch.cuda.get_device_name(i) 
                                 for i in range(torch.cuda.device_count()))
        elif torch.backends.mps.is_available():
            gpu_info = 'Apple silicon (MPS)'
        else:
            gpu_info = 'Not detected'
    else:
        import tensorflow as tf
        gpu_devices = tf.config.list_physical_devices('GPU')
        if gpu_devices:
            gpu_info = ', '.join(gpu.name for gpu in gpu_devices)
        else:
            gpu_info = 'Not detected'

    print('\nPhysical devices detected ('+backend+')\n-------------------------')
    print('CPU: '+cpu_info)
    print('GPU: '+gpu_info)
    print('\n')


def load_trained_model(filename, summary=False):
    """ Load a model saved by the trainer: .keras (TensorFlow) or .pt (PyTorch). The 
        returned object has the same 'predict' method in both cases. """
    if filename.endswith('.pt'):
        from .trainer_torch import load_torch_model
        model = load_torch_model(filename)
    else:
        from tensorflow.keras.models import load_model
        model = load_model(filename)
    if summary:
        model.summary()
    return model    
