# Overlay: PETSc 3.26.1 with Kokkos 5. The builtin recipe (spack v1.2.2) stops at 3.25 and asks for
# kokkos+cuda_lambda, a variant Kokkos 5 removed (lambdas are always on): require it only up to Kokkos 4.
# Also: hypre 3 on GPU requires +umpire and its headers include umpire/config.hpp (+ camp), but the builtin
# recipe passes only hypre's include dir. hipcc is not behind spack's compiler wrapper, so PETSc's HIP sources
# that include hypre (src/mat/impls/hypre/kokkos/hypre3.kokkos.cxx) did not find umpire: pass all three.
# Patch kokkos-sync-host-fence.patch: KokkosDualViewSyncHost fenced the execution space on every call (3.26.1 and
# main as of 2026-12), even when the host copy is up to date; MatGetRow() on aijkokkos goes through it, so GAMG's
# host loops made one cudaStreamSynchronize per row (52.7M on an 8M-row matrix: setup 26 s vs 16 s aijcusparse).
# Now it fences only after a host sync or when host and device share memory (MI300A, why the fence was added).
from spack_repo.builtin.build_systems.cuda import CudaPackage
from spack_repo.builtin.packages.petsc.package import Petsc as BuiltinPetsc

from spack.package import *


class Petsc(BuiltinPetsc):
    version("3.26.1", sha256="a4dc46c1b4403545ac2274741ce10801366c4a9a7b2683b678d18f6663b93496")
    patch("kokkos-sync-host-fence.patch", when="@3.26.1 +kokkos")

    for _arch in CudaPackage.cuda_arch_values:
        depends_on(f"kokkos+cuda cuda_arch={_arch}", when=f"+kokkos +cuda cuda_arch={_arch}")
        depends_on("kokkos+cuda_lambda", when=f"+kokkos +cuda cuda_arch={_arch} ^kokkos@:4")

    def configure_options(self):
        options = super().configure_options()
        spec = self.spec
        if spec.satisfies("+hypre ^hypre+umpire"):
            dirs = [spec["hypre"].prefix.include, spec["umpire"].prefix.include, spec["camp"].prefix.include]
            options = [f"--with-hypre-include=[{','.join(dirs)}]" if o.startswith("--with-hypre-include=") else o
                       for o in options]
        return options


def _builtin_cuda_lambda(directive) -> bool:
    return str(getattr(directive, "keywords", {}).get("spec", "")).startswith("kokkos+cuda+cuda_lambda ")


Petsc._directives_to_be_executed["depends_on"] = [
    d for d in Petsc._directives_to_be_executed["depends_on"] if not _builtin_cuda_lambda(d)]
