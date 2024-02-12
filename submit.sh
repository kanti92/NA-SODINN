#!/bin/sh
#SBATCH --job-name=test            # this is a parameter to help you sort your job when listing it
#SBATCH --ntasks=1                     # number of tasks in your job. One by default
#SBATCH --cpus-per-task=15                # number of cpus for each task. One by default
#SBATCH --mem-per-cpu=4000               # in MB
#SBATCH --partition=debug-gpu            # the partition to use. By default debug-cpu
#SBATCH --time 15:00                     # maximum run time.
#SBATCH --gpus=1

module load Anaconda3
python run_cluster.py 