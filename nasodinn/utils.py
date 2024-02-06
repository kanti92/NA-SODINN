
'''
    Helping routines such as multiprocessing-based processes, plotting, and minimal calculations. 
'''

__all__ = ['plot_random_sequences']

import vip_hci as vip
import numpy as np 
from hciplot import plot_frames
import scipy
import statsmodels.api as sm
import math
import os
import shutil


def mproc_crop_rescube(res_cube, fwhm, pclist, psize, x, y):
    '''
        Function used only for multiprocessing. It is used for
        cropping MLAR patches from residual cube of processed frames.
    '''
    
    mlar_seq = vip.preproc.cube_crop_frames(res_cube, size=psize, xy=(x,y), 
                                            verbose=False)

    snr_curve = []
    for pc in range(len(pclist)):
        #snr = get_snr(res_cube[pc], y, x, fwhm, rad_aperture=fwhm/2)
        snr = vip.metrics.snr(res_cube[pc], (x, y), fwhm, plot=False, 
                              verbose=False, exclude_negative_lobes=False, 
                              full_output=False)
        snr_curve.append(snr) 

    return np.array(mlar_seq), np.array(snr_curve)



def mproc_compute_snr(cube, psf, pa, pxscale, fwhm, pc_eval, data):
    
    '''
        Function used only for multiprocessing. It is used for computing 
        the S/N of injections in annular PCA.
    '''
    d, t, f = data

    
    syntcube, yx = vip.fm.cube_inject_companions(cube, psf, pa, flevel=f, plsc=pxscale, 
                                                 rad_dists=d, theta=t, full_output=True, 
                                                 verbose=False)

    frame = vip.psfsub.pca_annulus(syntcube, pa, pc_eval, annulus_width=3*fwhm, 
                                   r_guess=d, imlib='opencv', interpolation='lanczos4', 
                                   nproc=1)
 
    x = yx[0][1]
    y = yx[0][0]
    
    snr = vip.metrics.snr(frame, (x, y), fwhm, plot=False, verbose=False, 
                          exclude_negative_lobes=False, full_output=False)

    return [x, y, d, t, f, snr] 


def mproc_compute_rescube_injection(cube, pa, psf, pxscale, fwhm, pclist, rad, 
                                    flux_range, x, y, cx, cy):
    
    '''
        Function used only for multiprocessing. It is used for
        computing the residual cube of processed frames 
        with annular PCA after injecting companions
    '''
    
    d, th = vip.var.cart_to_pol(x, y, cx, cy, astro_convention=False)
    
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


def mproc_compute_rescube(cube, pa, fwhm, pc):
    """
        Function used only for multiprocessing. It is used to 
        generate the residual cube of ADI-PCA post-processed 
        frames.
    """
    frame = vip.psfsub.pca_annular(cube, pa, radius_int=round(fwhm/2), 
                                            fwhm=fwhm, asize=fwhm, ncomp=pc, 
                                            imlib='opencv', interpolation='lanczos4', 
                                            verbose=False, nproc=1)
    return frame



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


def plot_random_sequences(n, mlar=None, label=None):
    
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
            plot_frames(tuple(mlar[ind]), label='i='+str(ind), label_size=30, axis=False, 
                        vmin=0, vmax=1)
            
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
    os.mkdir(folder_name)
    print('A new folder has been created!')
