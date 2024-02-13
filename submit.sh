#!/bin/sh
#SBATCH --job-name=test    
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1        
#SBATCH --ntasks=1                    
#SBATCH --cpus-per-task=15               
#SBATCH --mem-per-cpu=4000               # in MB
#SBATCH --partition=debug-gpu            # the partition to use. By default debug-cpu
#SBATCH --time 15:00                     # maximum run time.
#SBATCH --gpus=1

export ncores=$SLURM_CPUS_PER_TASK
export nseq_ann=100
export fov_crop_px=320
export ninj_regimes=500
export min_separation=1
export target='H3_2016_07_19'

module load Anaconda3
srun python run_cluster.py $ncores $nseq_ann $fov_crop_px $ninj_regimes $min_separation $target