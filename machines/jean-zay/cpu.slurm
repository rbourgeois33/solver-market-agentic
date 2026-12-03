#!/bin/bash
# CPU job of the tools (conversion + analysis, concretization, driver builds): runs its arguments.
# Submitted by sma with --job-name and --output; the account comes from SBATCH_ACCOUNT.
# The compil / compil_h100 partitions are always full on Jean Zay: this CPU work runs in a SHARED one-GPU job
# on an H100 node instead (same CPU and toolchain as the bench nodes). H100 nodes have no internet: the spack
# sources must already be in the source cache (`spack -e $SMA_WORK/env fetch` on the login node after a
# version change; sources of an unchanged stack are already there).
#SBATCH -C h100
#SBATCH --qos=qos_gpu_h100-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:1
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
source machines/jean-zay/env.sh
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
hostname
"$@"
