import nasodinn
import os
import sys

# Parameters
ncores   = int(sys.argv[1])
nseq_ann = int(sys.argv[2])
fov_crop = int(sys.argv[3])
ninj_reg = int(sys.argv[4])
minsep   = int(sys.argv[5])
target   = str(sys.argv[6])

# Dataset
path_data    = '/home/users/c/canterom/datasets/HD4113C/'+target+'/'
path_results = '/home/users/c/canterom/outputs/HD4113C/'
cube, pa, psf, fwhm = nasodinn.read_set(path_data, cube_crop_size=fov_crop)


algo = nasodinn.nasodinn(cube, pa, psf, pxscale=0.01225, patch_size=2, pc_range=[1,16,1], 
                            snr_range=[1,3], pceval=1, nseq_ann=nseq_ann, ninj=ninj_reg, train_size=0.7, 
                            batch_size=120, max_epochs=20, patience=3, mindelta=0.001, lrate=0.003, 
                            da_rot_rate = 0.3, da_avg_rate = 0.5, da_shf_rate = 0.2, niter=150, minsep=minsep,
                            min_aper_rollann=100, alpha=0.05, 
                            foldername=path_results+target, nproc=ncores)

algo.run()
    

    
