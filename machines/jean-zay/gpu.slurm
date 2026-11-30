#!/bin/bash
# One-GPU job of the tools (library builds, catalogues, the bench worker): runs its arguments.
# Submitted by sma-tools / sma with --job-name, --output, --time and --exclusive for benchmarks; the
# account comes from SBATCH_ACCOUNT. qos_gpu_h100-dev allows up to 2 h per job (the worker is
# relaunched on demand). Drivers run as job steps: $SMA_DRIVER_LAUNCHER (env.sh).
#SBATCH -C h100
#SBATCH --qos=qos_gpu_h100-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:1
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00
source machines/jean-zay/env.sh
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK   # host-side work (true residual check, analysis)
hostname; nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,power.limit --format=csv
"$@"
