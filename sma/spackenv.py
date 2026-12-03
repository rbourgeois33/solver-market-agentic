"""Render the spack environment template into $SMA_WORK/env/spack.yaml for this machine (sma build does it).

Template: spack/spack.yaml.in, the same for every machine. Placeholders: the GPU variants of BACKEND_SPECS for
$SMA_GPU_BACKEND, with <arch> = $SMA_GPU_ARCH (else detected on this node); @MACHINE_PACKAGES@, @REPO_DIR@,
@SMA_WORK@, @STAGE_DIR@. Machine-specific package settings (externals, providers, a pinned host
target) live in machines/<machine>/packages.yaml.in, where every @X@ is replaced by $SMA_X (spack does not
expand env variables in external paths); an @X_PREFIX@ must be a directory.
One SMA_WORK serves one machine and GPU: rendering for another one is refused (its first line records them).
"""
import os
import re
import subprocess
from pathlib import Path

from . import REPO_DIR, gpu_backend, sma_work


# GPU variants of the specs per backend ({arch}: spack's cuda_arch or amdgpu_target). The vendor TPLs are the
# same three on both sides (BLAS, sparse, dense solvers); spack/spack.yaml.in says why each variant is there.
BACKEND_SPECS = {
    "cuda": {
        "@GPU@": "+cuda cuda_arch={arch}",
        "@KK_GPU@": "+cublas +cusparse +cusolver +execspace_cuda +memspace_cudaspace",
        "@TRILINOS_GPU@": "+wrapper +cusparse",
    },
    "hip": {
        "@GPU@": "+rocm amdgpu_target={arch}",
        "@KK_GPU@": "+rocblas +rocsparse +rocsolver",
        "@TRILINOS_GPU@": "",
    },
}


def detect_gpu_arch() -> str:
    """The GPU architecture of this node, in spack's spelling: cuda_arch (e.g. 90) or amdgpu_target (gfx90a)."""
    if gpu_backend() == "cuda":
        out = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout.split()
        return out[0].replace(".", "")
    out = subprocess.run(["rocminfo"], capture_output=True, text=True, check=True).stdout
    return re.search(r"Name:\s+(gfx\w+)", out).group(1)


def render(machine: str, gpu_arch: str | None = None) -> Path:
    """GPU architecture: gpu_arch, else $SMA_GPU_ARCH (machine env.sh), else detected on this node."""
    work = sma_work()
    env_dir = work / "env"
    arch = gpu_arch or os.environ.get("SMA_GPU_ARCH") or detect_gpu_arch()
    stage = os.environ.get("SMA_STAGE_DIR", str(work / "stage"))
    mdir = REPO_DIR / "machines" / machine
    stamp = f"# sma: rendered for machine {machine}, {gpu_backend()} {arch}\n"
    target = env_dir / "spack.yaml"
    if target.exists() and (old := target.read_text().splitlines()[0] + "\n").startswith("# sma:") and old != stamp:
        raise SystemExit(f"{work} was built for another machine or GPU ({old[2:].strip()}); this shell is for "
                         f"{stamp[2:].strip()}. Use one SMA_WORK per machine and GPU type.")
    pk_text = (mdir / "packages.yaml.in").read_text()
    for key in sorted(set(re.findall(r"@(\w+)@", pk_text))):
        val = os.environ.get(f"SMA_{key}")
        if not val or (key.endswith("_PREFIX") and not Path(val).is_dir()):
            raise SystemExit(f"SMA_{key}={val!r} is not set{' to a directory' if key.endswith('_PREFIX') else ''} "
                             f"(source machines/{machine}/env.sh)")
        pk_text = pk_text.replace(f"@{key}@", val)
    env_dir.mkdir(parents=True, exist_ok=True)
    (env_dir / "packages.yaml").write_text(pk_text)
    subs = {
        "@MACHINE_PACKAGES@": str(env_dir / "packages.yaml"),
        "@REPO_DIR@": str(REPO_DIR),
        "@SMA_WORK@": str(work),
        "@STAGE_DIR@": stage,
    }
    subs.update({k: v.format(arch=arch) for k, v in BACKEND_SPECS[gpu_backend()].items()})
    template = REPO_DIR / "spack" / "spack.yaml.in"
    text = template.read_text()
    for k, v in subs.items():
        text = text.replace(k, v)
    text = re.sub(r"[ \t]+$", "", text, flags=re.M)   # an empty variant list at the end of a spec line
    if left := sorted(set(re.findall(r"@[A-Z_]+@", text))):
        raise SystemExit(f"{template}: unknown placeholders {left}")
    target.write_text(stamp + text)
    print(f"spack environment: {target} (machine {machine}, {gpu_backend()} {arch})")
    return target
