#!/bin/bash
#SBATCH --chdir=/home/truongnh/minhphat/u280
#SBATCH --account=slurm
#SBATCH --partition=vck5000_compile
#SBATCH --nodelist=hacc-node0
#SBATCH --job-name=bert_u280
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=/home/truongnh/minhphat/u280/slurm_%j.out
#SBATCH --error=/home/truongnh/minhphat/u280/slurm_%j.err

cd /home/truongnh/minhphat/u280
source  /home/hacc_env

vitis_hls -f run.tcl

