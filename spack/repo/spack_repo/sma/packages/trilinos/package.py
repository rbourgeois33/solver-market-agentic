# Overlay: Trilinos 17.3.0, which requires Kokkos / Kokkos Kernels 5.2.2.
from spack_repo.builtin.packages.trilinos.package import Trilinos as BuiltinTrilinos

from spack.package import *


class Trilinos(BuiltinTrilinos):
    version("17.3.0", sha256="8094740da60bf75b675ad556ed00e337c8547be0dc9603893c4894f4abf0396b")

    with when("@17.3 +kokkos"):
        depends_on("kokkos@=5.2.2")
        depends_on("kokkos-kernels@=5.2.2")

    # Teko 17 no longer uses ML or EpetraExt (removed in Trilinos 17 with Epetra; Teko 17.3 needs Teuchos,
    # Thyra, Stratimikos, Anasazi, Tpetra, ThyraTpetraAdapters, KokkosKernels: packages/teko/cmake/
    # Dependencies.cmake). The builtin recipe's "+teko needs +ml / +epetraext" conflicts only hold up to 16.
    conflicts("+teko", when="@:16 ~epetraext")
    conflicts("~ml", when="@:16 +teko")
    with when("@17: +teko"):
        conflicts("~anasazi")
        conflicts("~stratimikos")
        conflicts("~thyra")

    # Amesos2 Tacho: the ShyLU_Node Tacho sparse direct solver (Kokkos; on the GPU with +rocm / +cuda), e.g. as
    # a MueLu coarse solver ("coarse: type": Tacho). Only the ShyLU_NodeTacho subpackage (+ TrilinosSS for
    # its ordering), not +shylu (which needs Zoltan). With HIP, Tacho's CMake requires the rocBLAS, rocSPARSE
    # and rocSOLVER TPLs (packages/shylu/shylu_node/tacho/CMakeLists.txt); with CUDA it calls cuBLAS / cuSOLVER.
    variant("tacho", default=False, description="Amesos2 Tacho direct solver (ShyLU_NodeTacho)")
    conflicts("+tacho", when="~amesos2")
    conflicts("+tacho", when="~kokkos")
    with when("+tacho +rocm"):
        depends_on("rocblas")
        depends_on("rocsparse")
        depends_on("rocsolver")

    def cmake_args(self):
        args = super().cmake_args()
        spec = self.spec
        if spec.satisfies("+tacho"):
            args += [self.define("Trilinos_ENABLE_ShyLU_NodeTacho", True),
                     self.define("Amesos2_ENABLE_ShyLU_NodeTacho", True)]
            if spec.satisfies("~gtest"):  # Tacho's test-required TPL is enabled even without tests
                args.append(self.define("TPL_ENABLE_gtest", False))
            # Tacho instantiates float only with Trilinos_ENABLE_FLOAT (tacho/src/CMakeLists.txt); the builtin
            # +float sets Teuchos_ENABLE_FLOAT / Tpetra_INST_FLOAT only, and Amesos2 then instantiates
            # Tacho<float> (Tpetra float) against a library that lacks it (undefined Tacho::Driver<float>).
            if spec.satisfies("+float"):
                args.append(self.define("Trilinos_ENABLE_FLOAT", True))
            if spec.satisfies("+rocm"):
                for tpl, name in (("ROCBLAS", "rocblas"), ("ROCSPARSE", "rocsparse"), ("ROCSOLVER", "rocsolver")):
                    args += [self.define(f"TPL_ENABLE_{tpl}", True),
                             self.define(f"{tpl}_DIR", join_path(spec[name].prefix, "lib", "cmake", name))]
            if spec.satisfies("+cuda"):
                args += [self.define("TPL_ENABLE_CUBLAS", True), self.define("TPL_ENABLE_CUSOLVER", True)]
        return args


def _obsolete_teko_conflict(directive) -> bool:
    kw = getattr(directive, "keywords", {})
    spec, when = kw.get("conflict_spec"), kw.get("when")   # `with when(...)` blocks store a tuple
    return (spec, when) in (("+teko", ("~epetraext",)), ("~ml", ("+teko",)))


Trilinos._directives_to_be_executed["conflicts"] = [
    d for d in Trilinos._directives_to_be_executed["conflicts"] if not _obsolete_teko_conflict(d)]
