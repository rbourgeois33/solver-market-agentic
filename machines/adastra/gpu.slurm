#!/bin/bash
# One-GPU job of the tools (library builds, catalogues, the bench worker): runs its arguments.
# Submitted by sma with --job-name, --output, --time (and --exclusive unless --no-exclusive), plus
# $SMA_SBATCH_GPU from env.sh: the constraint (MI250 or MI300) and the cores of one GPU (8 per MI250X GCD,
# 24 per MI300A APU). The account comes from SBATCH_ACCOUNT. Adastra refuses --partition and --qos; without
# --exclusive the job is in SHARED mode (MI250: charged per GCD; MI300: the whole node is charged).
# Drivers run as job steps: $SMA_DRIVER_LAUNCHER (env.sh).
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --threads-per-core=1
#SBATCH --time=00:30:00
source machines/adastra/env.sh
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK   # host-side work (true residual check, analysis)
hostname; echo "ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-} HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-}"
rocm-smi --showproductname --showdriverversion 2>/dev/null | grep -E 'Driver version|Card Series'
"$@"
