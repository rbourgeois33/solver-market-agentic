# Source me: Adastra (CINES) profile of solver-market-agentic, MI250X or MI300A nodes.
# Before sourcing:
#   export SMA_ADASTRA_GPU=mi250      # or mi300 (1 GCD of an MI250X / 1 APU of an MI300A = 1 sma GPU)
#   export SMA_WORK=/lus/work/...     # required: one directory per GPU type (each has its own build)
#   export SBATCH_ACCOUNT=<project>   # Adastra hours are per project and partition
# Toolchain: PrgEnv-gnu + gcc 14 (gcc-native/14), ROCm 6.4.3 (CINES default with cpe/25.09; ROCm >= 7 is
# not compatible with the deployed cray-mpich), GPU-aware cray-mpich 9.0.1. Not cpe/26.03 (ROCm 7.2.4) yet:
# Trilinos 17 needs C++20, which spack refuses with ROCm 7 before 7.13 (clang HIP bug llvm/llvm-project#184856),
# and its cray-mpich 9.1.0 GTL needs ROCm 7 (libamdhip64.so.7).
case ${SMA_ADASTRA_GPU:-} in
  mi250) cpu=trento; arch=gfx90a; target=zen3; cores=8;  constraint=MI250; node_cores=64 ;;
  mi300) cpu=genoa;  arch=gfx942; target=zen4; cores=24; constraint=MI300; node_cores=96 ;;  # discrete mode
  *) echo "machines/adastra/env.sh: export SMA_ADASTRA_GPU=mi250 or mi300 first" >&2; return 1 ;;
esac
[ -n "${SMA_WORK:-}" ] || { echo "machines/adastra/env.sh: export SMA_WORK=<a directory on /lus/work> first" >&2; return 1; }
module purge
module load cpe/25.09 PrgEnv-gnu gcc-native/14 craype-x86-$cpu craype-accel-amd-$arch rocm/6.4.3 \
  cray-mpich/9.0.1 python/3.12.1 cmake/4.4.3   # cmake after python: python/3.12.1 ships its own cmake
export SMA_MACHINE=adastra
export SMA_GPU_BACKEND=hip
export SMA_GPU_ARCH=$arch
export SMA_HOST_TARGET=$target                # spack target of every package (packages.yaml.in)
# Node shape of each kind of job (sma adds these to sbatch; cpu.slurm / gpu.slurm hold what is common).
export SMA_SBATCH_GPU="--constraint=$constraint --cpus-per-task=$cores"
export SMA_SBATCH_BUILD="--exclusive --cpus-per-task=$node_cores"   # the library build: the whole node
export MPICH_GPU_SUPPORT_ENABLED=1            # GPU-aware MPI: MPI_Init aborts unless the process loads GTL
# GTL (Cray MPICH's GPU transport) is only added by Cray's cc/CC wrappers, not by mpicc/mpicxx (spack, driver
# CMake): the drivers (the only executables) link it through LDFLAGS, read by CMake at configure time
# (spack clears LDFLAGS for its own builds).
gtl_dir=PE_MPICH_GTL_DIR_amd_$arch; gtl_libs=PE_MPICH_GTL_LIBS_amd_$arch
export LDFLAGS="${!gtl_dir} ${!gtl_libs} -Wl,-rpath,${!gtl_dir#-L}"
export PATH=$(cd $(dirname ${BASH_SOURCE[0]})/../.. && pwd)/bin:$PATH   # the sma command
# Each driver is its own 1-rank job step inside the GPU job.
export SMA_DRIVER_LAUNCHER="srun --ntasks=1 --cpus-per-task=$cores --threads-per-core=1 --gpus=1 --overlap"
# Spack externals.
export SMA_GCC_PREFIX=$GCC_PREFIX
export SMA_ROCM_PREFIX=$ROCM_PATH
export SMA_MPI_PREFIX=$CRAY_MPICH_DIR
export SMA_CMAKE_PREFIX=$CMAKE_ROOT
export SPACK_USER_CONFIG_PATH=$SMA_WORK/spack-user
export SPACK_USER_CACHE_PATH=$SMA_WORK/spack-user/cache
export SPACK_DISABLE_LOCAL_CONFIG=1
[ -f $SMA_WORK/spack/share/spack/setup-env.sh ] && . $SMA_WORK/spack/share/spack/setup-env.sh
# Hugging Face CLI (`hf`, for sma dataset get): this python module has huggingface_hub.
export SMA_HF_SETUP="module load python/3.12.1"
# Transfer cache of hf (xet chunks, hundreds of MB): not under HOME, which is small and often full here too
# (a full HOME fails transfers with "MerkleDB Shard error: File I/O error").
export HF_XET_CACHE=$SMA_WORK/hf-xet-cache
# Test-only Python packages (pytest), installed with: pip install --target $SMA_WORK/pylib pytest
export PYTHONPATH=$SMA_WORK/pylib${PYTHONPATH:+:$PYTHONPATH}
unset cpu arch target cores constraint node_cores gtl_dir gtl_libs
