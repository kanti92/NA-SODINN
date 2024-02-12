import nasodinn
import os

ncores       = 12
path_data    = '/home/users/c/cantero/datasets/HD4113C/'
path_results = '/home/users/c/cantero/outputs/'

list_data = os.listdir(path_data)

for dataset in list_data:
    if dataset=='.DS_Store':
        continue
    cube, pa, psf, fwhm = nasodinn.read_set(path_data+dataset+'/', cube_crop_size=320)
    

    algo = nasodinn.nasodinn(cube, pa, psf, pxscale=0.01225, patch_size=2, pc_range=[1,16,1], 
                             snr_range=[1,3], pceval=1, nseq_ann=100, ninj=500, train_size=0.7, 
                             batch_size=120, max_epochs=20, patience=3, mindelta=0.001, lrate=0.003, 
                             da_rot_rate = 0.3, da_avg_rate = 0.5, da_shf_rate = 0.2, niter=150, minsep=5,
                             min_aper_rollann=100, alpha=0.05, 
                             foldername=path_results+'HD4113C/'+dataset, nproc=ncores)
    
    algo.run()
    

    