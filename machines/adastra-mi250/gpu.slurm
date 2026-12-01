#!/bin/bash
# One-GPU job of the tools (library builds, catalogues, the bench worker): runs its arguments.
# Submitted by sma with --job-name, --output, --time (and --exclusive unless --no-exclusive); the account
# comes from SBATCH_ACCOUNT. Adastra refuses --partition and --qos: the constraint picks the MI250 nodes and,
# without --exclusive, the job is in SHARED mode (charged 1 GCD per 8 cores). One GCD = one sma GPU.
# Drivers run as job steps: $SMA_DRIVER_LAUNCHER (env.sh).
#SBATCH --constraint=MI250
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --threads-per-core=1
#SBATCH --time=00:30:00
source machines/adastra-mi250/env.sh
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK   # host-side work (true residual check, analysis)
hostname; echo "ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-} HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-}"
rocm-smi --showproductname --showdriverversion 2>/dev/null | grep -E 'Driver version|Card Series'
"$@"
