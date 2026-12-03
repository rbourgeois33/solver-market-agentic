# Source me: Jean Zay (IDRIS) H100 profile of solver-market-agentic.
# Before sourcing, if you have several Slurm accounts: export SBATCH_ACCOUNT=<your account>@h100
# Toolchain: gcc 13.3 + CUDA 12.8 + CUDA-aware OpenMPI 4.1.6.
module purge
module load arch/h100 gcc/13.3.0 cuda/12.8.0 openmpi/4.1.6-cuda cmake/3.31.4 python/3.11.5 2>/dev/null
export SMA_MACHINE=jean-zay
export SMA_GPU_BACKEND=cuda
export SMA_GPU_ARCH=90                        # H100 (the CPU job that renders the spack env has no GPU)
export PATH=$(cd $(dirname ${BASH_SOURCE[0]})/../.. && pwd)/bin:$PATH   # the sma command
# Each driver is its own 1-rank job step inside the GPU job (mpirun is a stub here).
export SMA_DRIVER_LAUNCHER="srun --ntasks=1 --cpus-per-task=24 --gres=gpu:1"
# Module prefixes differ between login and H100 nodes: always derive them from the loaded modules.
export SMA_GCC_PREFIX=$(dirname $(dirname $(which gcc)))
export SMA_CUDA_PREFIX=$CUDA_HOME
export SMA_MPI_PREFIX=$(dirname $(dirname $(which mpicc)))
export SMA_CMAKE_PREFIX=$(dirname $(dirname $(which cmake)))
export SMA_WORK=${SMA_WORK:-$WORK/sma-work}
# Build stage on the scratch filesystem (many small files, purged automatically).
export SMA_STAGE_DIR=${SMA_STAGE_DIR:-$SCRATCH/sma-stage}
# HOME is small here: keep every spack user file under SMA_WORK.
export SPACK_USER_CONFIG_PATH=$SMA_WORK/spack-user
export SPACK_USER_CACHE_PATH=$SMA_WORK/spack-user/cache
export SPACK_DISABLE_LOCAL_CONFIG=1
# The arch/h100 python/3.11.5 module lacks os.O_PATH, which spack 1.2 needs: use the system python.
export SPACK_PYTHON=/usr/bin/python3
[ -f $SMA_WORK/spack/share/spack/setup-env.sh ] && . $SMA_WORK/spack/share/spack/setup-env.sh
# Hugging Face CLI (`hf`, for sma dataset): from this module, run in a separate shell.
export SMA_HF_SETUP="module purge; module load pytorch-gpu/py3/2.8.0"
# Upload cache of hf (xet chunks, hundreds of MB): not under the 3 GB HOME (a full HOME fails uploads with
# "MerkleDB Shard error: File I/O error"). The token stays in HF_HOME (~/.cache/huggingface).
export HF_XET_CACHE=$SMA_WORK/hf-xet-cache
# Test-only Python packages (pytest), installed with: pip install --target $SMA_WORK/pylib pytest
export PYTHONPATH=$SMA_WORK/pylib${PYTHONPATH:+:$PYTHONPATH}
