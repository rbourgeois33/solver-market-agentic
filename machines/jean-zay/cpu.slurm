#!/bin/bash
# CPU job of the tools (conversion + analysis, concretization + source fetch, driver builds): runs its
# arguments. Submitted by sma-tools / sma with --job-name and --output; the account comes from
# SBATCH_ACCOUNT. compil_h100: same CPU and toolchain as the H100 nodes, with internet access.
#SBATCH --partition=compil_h100
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
source machines/jean-zay/env.sh
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
hostname
"$@"
