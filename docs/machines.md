# Adding a machine

A machine profile is a directory `machines/<name>/` with four files. Copy `machines/jean-zay/` (NVIDIA, one
GPU type) or `machines/adastra/` (AMD, two GPU types chosen by a variable) and edit them. Nothing else in the
repository depends on the machine or the user.

| file | what |
|---|---|
| `env.sh` | modules (gcc, CUDA or ROCm, GPU-aware MPI, cmake, python); `SMA_MACHINE=<name>`; `SMA_WORK` (a default, or an error when unset); `SMA_GPU_BACKEND` (`cuda` or `hip`); `SMA_GPU_ARCH` (Spack's `cuda_arch`, e.g. 90 for H100, or `amdgpu_target`, e.g. gfx90a for MI250X); `SMA_DRIVER_LAUNCHER`, how a driver starts inside a GPU job (e.g. `srun --ntasks=1 ...`); `SMA_<X>` for every `@<X>@` of `packages.yaml.in`; optional `SMA_SBATCH_CPU`, `SMA_SBATCH_GPU`, `SMA_SBATCH_BUILD` (sbatch options added to the CPU jobs, the GPU jobs, and the library build job); Spack's `setup-env.sh` |
| `packages.yaml.in` | Spack externals (compiler, CUDA or ROCm, MPI, cmake) and other machine-specific package settings (providers, `require: [target=...]`). Placeholders `@X@` are filled from `$SMA_X`; an `@X_PREFIX@` must be a directory. The specs are the shared `spack/spack.yaml.in`, whose GPU variants `sma build` fills from `SMA_GPU_BACKEND` and `SMA_GPU_ARCH` |
| `cpu.slurm` | header of a CPU job (`#SBATCH` partition, cores, time), then `source machines/<name>/env.sh; "$@"` |
| `gpu.slurm` | header of a one-GPU job (constraint, QoS, one GPU), then `source machines/<name>/env.sh; "$@"` |

What `sma build` needs from the machine:

- **Internet on the node where you type `sma build`** (a login node): Spack's bootstrap and the source
  downloads run there. Compute nodes need no internet.
- **Version resolution runs in a CPU job**, with the compute nodes' module paths (on some machines they
  differ from the login node's).
- **The libraries compile in a GPU job** (configure tests of the GPU libraries run GPU code), which is also
  where the parameter catalogues are built. Give it enough cores (`SMA_SBATCH_BUILD`): Trilinos takes about
  45 min on 48 cores. The job's limit is 2 h.
- **One `SMA_WORK` per machine and GPU type**: `sma build` refuses an `SMA_WORK` built for another one.

Slurm accounting (`sacct`) is optional: every job prints its exit code as the last line of its log.
