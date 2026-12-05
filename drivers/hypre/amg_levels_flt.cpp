// Compiled only for a hypre built with precision=mixed, with MP_BUILD_SINGLE (CMakeLists.txt): hypre's
// internal headers then give the float layout of its structs and the _flt internal functions, which a
// single-precision BoomerAMG hierarchy needs. Rows and nonzeros per level, for the run's complexities.
#include <vector>

#include "_hypre_parcsr_ls.h"

void amg_levels_flt(HYPRE_Solver amg, std::vector<double>& rows, std::vector<double>& nnz) {
  auto* data = (hypre_ParAMGData*)amg;
  hypre_ParCSRMatrix** As = hypre_ParAMGDataAArray(data);
  for (int l = 0; l < hypre_ParAMGDataNumLevels(data); ++l) {
    hypre_ParCSRMatrixSetNumNonzeros(As[l]);  // integer count (a float count rounds above 2^24)
    nnz.push_back((double)hypre_ParCSRMatrixNumNonzeros(As[l]));
    rows.push_back((double)hypre_ParCSRMatrixGlobalNumRows(As[l]));
  }
}
