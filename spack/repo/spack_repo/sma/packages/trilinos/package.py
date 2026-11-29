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


def _obsolete_teko_conflict(directive) -> bool:
    kw = getattr(directive, "keywords", {})
    spec, when = kw.get("conflict_spec"), kw.get("when")   # `with when(...)` blocks store a tuple
    return (spec, when) in (("+teko", ("~epetraext",)), ("~ml", ("+teko",)))


Trilinos._directives_to_be_executed["conflicts"] = [
    d for d in Trilinos._directives_to_be_executed["conflicts"] if not _obsolete_teko_conflict(d)]
