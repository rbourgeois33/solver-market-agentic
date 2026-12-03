#!/bin/bash
# CPU job of the tools (conversion + analysis, concretization, driver builds): runs its arguments. Submitted by
# sma with --job-name and --output; the account comes from SBATCH_ACCOUNT. GENOA nodes in shared mode (no
# --partition on Adastra). Compute nodes have no internet: `sma build` downloads on the login node.
#SBATCH --constraint=GENOA
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --threads-per-core=1
#SBATCH --time=01:00:00
source machines/adastra/env.sh
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
hostname
"$@"
