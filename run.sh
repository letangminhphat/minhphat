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
PLATFORM=/home/truongnh/minhphat/u280/xilinx_u280_gen3x16_xdma_1_202211_1/xilinx_u280_gen3x16_xdma_1_202211_1.xpfm
KERNEL=bert_base_top2
FREQ_MHZ=250

rm -rf /tmp/${USER}/bert_${SLURM_JOB_ID}
mkdir -p /tmp/${USER}/bert_${SLURM_JOB_ID}

v++ -l \
  -t hw \
  --platform ${PLATFORM} \
  --kernel_frequency ${FREQ_MHZ} \
  --config link.cfg \
  --save-temps \
  --temp_dir /tmp/${USER}/bert_${SLURM_JOB_ID}/link \
  --log_dir _x.logs.link \
  ${KERNEL}.xo \
  -o ${KERNEL}.xclbin
