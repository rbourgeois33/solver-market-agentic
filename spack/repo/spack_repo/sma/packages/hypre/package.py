# Overlay: newer upstream release than the builtin recipe knows, and GPU mixed precision.
from spack_repo.builtin.packages.hypre.package import Hypre as BuiltinHypre

from spack.package import *


class Hypre(BuiltinHypre):
    version("3.2.1", sha256="3083cf943e1dab54517acae36afad72a4ada2c72c9567e525fc9c6efedb14e0c")

    # 3.2.1 CMake does not install struct_mv/_hypre_struct_mv_mup.hpp, which _hypre_struct_mv.h includes in a
    # mixed-precision GPU build (PETSc then fails to compile: "_hypre_struct_mv_mup.hpp: No such file").
    patch("struct-mv-install-mup-hpp.patch", when="@3.2.1 precision=mixed")

    # The builtin recipe forbids precision=mixed with every GPU backend. Outdated since hypre 3.2.0, whose
    # CHANGELOG says "Added GPU support for mixed precision" (2026-08-20; GPU code in src/*/mup_*_gpu.c).
    # Those conflicts are dropped below and kept for older versions only.
    conflicts("precision=mixed", when="@:3.1 +cuda")
    conflicts("precision=mixed", when="@:3.1 +rocm")
    conflicts("precision=mixed", when="@:3.1 +sycl")


def _drop_gpu_mixed_conflicts(cls):
    for when, lst in cls.conflicts.items():
        if any(when.satisfies(f"+{gpu}") for gpu in ("cuda", "rocm", "sycl")) and str(when.versions) == ":":
            lst[:] = [(c, m) for c, m in lst if str(c) != "precision=mixed"]


_drop_gpu_mixed_conflicts(Hypre)
