# Overlay: PETSc 3.26.1 with Kokkos 5. The builtin recipe (spack v1.2.2) stops at 3.25 and asks for
# kokkos+cuda_lambda, a variant Kokkos 5 removed (lambdas are always on): require it only up to Kokkos 4.
from spack_repo.builtin.build_systems.cuda import CudaPackage
from spack_repo.builtin.packages.petsc.package import Petsc as BuiltinPetsc

from spack.package import *


class Petsc(BuiltinPetsc):
    version("3.26.1", sha256="a4dc46c1b4403545ac2274741ce10801366c4a9a7b2683b678d18f6663b93496")

    for _arch in CudaPackage.cuda_arch_values:
        depends_on(f"kokkos+cuda cuda_arch={_arch}", when=f"+kokkos +cuda cuda_arch={_arch}")
        depends_on("kokkos+cuda_lambda", when=f"+kokkos +cuda cuda_arch={_arch} ^kokkos@:4")


def _builtin_cuda_lambda(directive) -> bool:
    return str(getattr(directive, "keywords", {}).get("spec", "")).startswith("kokkos+cuda+cuda_lambda ")


Petsc._directives_to_be_executed["depends_on"] = [
    d for d in Petsc._directives_to_be_executed["depends_on"] if not _builtin_cuda_lambda(d)]
