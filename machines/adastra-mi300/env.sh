# Source me: Adastra (CINES) MI300A profile of solver-market-agentic (1 APU = 1 sma GPU; discrete mode: gfx942, HSA_XNACK unset).
# Before sourcing: export SBATCH_ACCOUNT=<your project> (e.g. genden15; hours are per partition).
# Toolchain: PrgEnv-gnu + gcc 14 (gcc-native/14), ROCm 6.4.3 (CINES default with cpe/25.09; ROCm >= 7 is
# not compatible with the deployed cray-mpich), GPU-aware cray-mpich 9.0.1.
module purge
module load cpe/25.09 PrgEnv-gnu gcc-native/14 craype-x86-genoa craype-accel-amd-gfx942 rocm/6.4.3 \
  cray-mpich/9.0.1 python/3.12.1 cmake/4.4.3 2>/dev/null   # cmake after python: python/3.12.1 ships its own cmake
export SMA_MACHINE=adastra-mi300
export SMA_GPU_BACKEND=hip
export SMA_GPU_ARCH=gfx942
export MPICH_GPU_SUPPORT_ENABLED=1            # GPU-aware MPI: MPI_Init aborts unless the process loads GTL
# GTL (Cray MPICH's GPU transport) is only added by Cray's cc/CC wrappers, not by mpicc/mpicxx (spack, driver
# CMake): the drivers (the only executables) link it through LDFLAGS, read by CMake at configure time
# (spack clears LDFLAGS for its own builds).
export LDFLAGS="${PE_MPICH_GTL_DIR_amd_gfx942} ${PE_MPICH_GTL_LIBS_amd_gfx942} -Wl,-rpath,${PE_MPICH_GTL_DIR_amd_gfx942#-L}"
export PATH=$(cd $(dirname ${BASH_SOURCE[0]})/../.. && pwd)/bin:$PATH   # the sma command
# Each driver is its own 1-rank job step inside the GPU job (24 cores per APU).
export SMA_DRIVER_LAUNCHER="srun --ntasks=1 --cpus-per-task=24 --threads-per-core=1 --gpus=1 --overlap"
# Spack externals (module paths are the same on login and compute nodes).
export SMA_GCC_PREFIX=$GCC_PREFIX
export SMA_ROCM_PREFIX=$ROCM_PATH
export SMA_MPI_PREFIX=$CRAY_MPICH_DIR
export SMA_CMAKE_PREFIX=$CMAKE_ROOT
export SMA_WORK=${SMA_WORK:-/lus/work/CT2B/cad18545/rbourgeois/sma-work-mi300}
# Build stage next to SMA_WORK (genden15 scratch is nearly full of inodes).
export SMA_STAGE_DIR=${SMA_STAGE_DIR:-/lus/work/CT2B/cad18545/rbourgeois/sma-stage-mi300}
export SPACK_USER_CONFIG_PATH=$SMA_WORK/spack-user
export SPACK_USER_CACHE_PATH=$SMA_WORK/spack-user/cache
export SPACK_DISABLE_LOCAL_CONFIG=1
[ -f $SMA_WORK/spack/share/spack/setup-env.sh ] && . $SMA_WORK/spack/share/spack/setup-env.sh
# Hugging Face CLI (`hf`, for sma dataset): this python module has huggingface_hub.
export SMA_HF_SETUP="module load python/3.12.1"
# Test-only Python packages (pytest), installed with: pip install --target $SMA_WORK/pylib pytest
export PYTHONPATH=$SMA_WORK/pylib${PYTHONPATH:+:$PYTHONPATH}
