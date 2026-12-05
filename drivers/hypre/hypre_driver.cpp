// hypre BoomerAMG + hypre Krylov bench server (GPU, device memory, 1 MPI rank in v1).
// Config lines (written by sma/deck.py):
//   solver <pcg|gmres|fgmres|lgmres|cogmres|bicgstab>
//   solver_param  <Name> <value>   -> HYPRE_ParCSR<Solver>Set<Name>
//   precond_param <Name> <value>   -> HYPRE_BoomerAMGSet<Name>   ("Name:k" for (value, k) setters)
//   backend_param <Name> <value>   -> HYPRE_Set<Name> (global, e.g. SpGemmUseVendor)
//   block_param <block> <Name> <value> -> HYPRE_BoomerAMGSet<Name> of that block's BoomerAMG
// With a split (request key "split"): additive block-Jacobi preconditioner, one BoomerAMG per
// diagonal block A_ii (built from the CSR at each setup, timed); blocks are contiguous row ranges, so
// the block vectors are views at an offset of the Krylov vectors (no copies).
// With request key "precond_precision single" (hypre built with precision=mixed): BoomerAMG runs in float on
// a float copy of A, made at each setup on the GPU (timed); the Krylov method stays double and the vectors
// are converted (on the GPU) at each preconditioner application. pcg / gmres / fgmres / bicgstab only.
// The driver applies the float BoomerAMG with its own wrapper (FloatAmg), not HYPRE_BoomerAMGSolve_mp: in
// hypre 3.2.1 that one copies its float right-hand side back into the Krylov residual after each application,
// rounding the double residual to float (true relres then stalls near 1e-7).
#include <mpi.h>

#include <functional>

#include "HYPRE.h"
#include "HYPRE_parcsr_ls.h"
#include "_hypre_parcsr_ls.h"  // AMG hierarchy internals, for complexities
#include "sma_common.hpp"

using namespace sma;

#ifdef HYPRE_MIXED_PRECISION
// amg_levels_flt.cpp, compiled for hypre's float build (MP_BUILD_SINGLE): rows and nonzeros per level of a
// single-precision BoomerAMG hierarchy (its internal structs have the float layout).
void amg_levels_flt(HYPRE_Solver amg, std::vector<double>& rows, std::vector<double>& nnz);
#endif

namespace {

// Config lines: "section key value" (block_param: "block_param <block> key value"; solver: "solver <name>").
struct ConfigLine {
  std::string section, key, value;
  std::string block;  // "block_param <block> <key> <value>" lines (hypre per-block parameters)
};

inline std::vector<ConfigLine> read_config_lines(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::vector<ConfigLine> out;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream ss(line);
    ConfigLine c;
    ss >> c.section;
    if (c.section == "solver") { ss >> c.value; out.push_back(c); continue; }
    if (c.section == "block_param") ss >> c.block;
    ss >> c.key >> c.value;
    out.push_back(c);
  }
  return out;
}


void check(HYPRE_Int ierr, const char* what) {
  if (ierr) {
    char msg[256];
    HYPRE_DescribeError(ierr, msg);
    HYPRE_ClearAllErrors();
    throw std::runtime_error(std::string(what) + ": " + msg);
  }
}

// ---------------------------------------------------------------- parameter tables
// Generated at build time from the installed headers (gen_params.py -> hypre_params.inc): every
// HYPRE_BoomerAMGSet<Name> and Krylov Set<Name> taking plain values. Deck value syntax:
// "3", "0.25", list "1,2,3" (arrays: copied into hypre-allocated host memory, hypre frees them).
// Indexed setters (level / cycle part) are written "Name:k".
struct ParamSetter {
  bool indexed;
  HYPRE_Int (*set)(HYPRE_Solver, const std::string&, HYPRE_Int);
};
using ParamTable = std::map<std::string, ParamSetter>;

HYPRE_Int to_int(const std::string& v) {
  size_t pos;
  long x = std::stol(v, &pos);
  if (pos != v.size()) throw std::runtime_error("not an integer: '" + v + "'");
  return (HYPRE_Int)x;
}
HYPRE_Real to_real(const std::string& v) {
  size_t pos;
  double x = std::stod(v, &pos);
  if (pos != v.size()) throw std::runtime_error("not a number: '" + v + "'");
  return (HYPRE_Real)x;
}
std::vector<std::string> split_list(const std::string& v) {
  std::vector<std::string> out;
  std::string cur;
  for (char c : v) {
    if (c == ',') { out.push_back(cur); cur.clear(); }
    else if (c != '[' && c != ']' && c != ' ') cur += c;
  }
  if (!cur.empty()) out.push_back(cur);
  if (out.empty()) throw std::runtime_error("empty list");
  return out;
}
size_t list_len(const std::string& v) { return split_list(v).size(); }
HYPRE_Int* int_array(const std::string& v) {
  auto e = split_list(v);
  HYPRE_Int* a = hypre_CTAlloc(HYPRE_Int, e.size(), HYPRE_MEMORY_HOST);
  for (size_t i = 0; i < e.size(); ++i) a[i] = to_int(e[i]);
  return a;
}
// An array hypre takes over: in the precision of the solver being set (float for a single-precision
// BoomerAMG, whose setters take void* in a mixed build), double otherwise.
struct RealArray {
  void* p;
  operator void*() const { return p; }
  operator HYPRE_Real*() const { return (HYPRE_Real*)p; }
};
RealArray real_array(const std::string& v) {
  auto e = split_list(v);
#ifdef HYPRE_MIXED_PRECISION
  if (hypre_GlobalPrecision() == HYPRE_REAL_SINGLE) {
    float* a = hypre_CTAlloc(float, e.size(), HYPRE_MEMORY_HOST);
    for (size_t i = 0; i < e.size(); ++i) a[i] = (float)to_real(e[i]);
    return {a};
  }
#endif
  HYPRE_Real* a = hypre_CTAlloc(HYPRE_Real, e.size(), HYPRE_MEMORY_HOST);
  for (size_t i = 0; i < e.size(); ++i) a[i] = to_real(e[i]);
  return {a};
}

#include "hypre_params.inc"

// "Name" or "Name:k" -> table lookup + call. Errors name the parameter.
void set_param(const ParamTable& t, const char* what, HYPRE_Solver s, const std::string& key,
               const std::string& value) {
  std::string name = key;
  HYPRE_Int k = 0;
  auto colon = key.find(':');
  if (colon != std::string::npos) { name = key.substr(0, colon); k = to_int(key.substr(colon + 1)); }
  auto it = t.find(name);
  if (it == t.end()) throw std::runtime_error(std::string("unknown ") + what + " parameter '" + name + "'");
  if (it->second.indexed != (colon != std::string::npos))
    throw std::runtime_error(std::string(what) + " parameter '" + name + "' " +
                             (it->second.indexed ? "needs an index: '" + name + ":k'" : "takes no index"));
  try {
    check(it->second.set(s, value, k), name.c_str());
  } catch (std::invalid_argument&) {
    throw std::runtime_error(std::string(what) + " parameter '" + key + "': bad value '" + value + "'");
  }
}
void set_amg_param(HYPRE_Solver amg, const std::string& key, const std::string& value) {
  set_param(amg_table(), "BoomerAMG", amg, key, value);
}

#ifdef HYPRE_MIXED_PRECISION
// In a mixed build the generic API (e.g. HYPRE_BoomerAMGSetStrongThreshold) dispatches on hypre's global
// precision: set it to the precision of the solver being configured, restore it after.
struct PrecisionScope {
  HYPRE_Precision old;
  explicit PrecisionScope(HYPRE_Precision p) { HYPRE_GetGlobalPrecision(&old); HYPRE_SetGlobalPrecision(p); }
  ~PrecisionScope() { HYPRE_SetGlobalPrecision(old); }
};
#endif

// ---------------------------------------------------------------- Krylov wrappers
// Every ParCSR Krylov solver hypre provides: deck `solver:` = pcg | gmres | fgmres | lgmres |
// cogmres | bicgstab. X(deck name, hypre name).
#define SMA_KRYLOV(X) X(pcg, PCG) X(gmres, GMRES) X(fgmres, FlexGMRES) X(lgmres, LGMRES) X(cogmres, COGMRES) \
  X(bicgstab, BiCGSTAB)

struct Krylov {
  std::string name;
  HYPRE_Solver s = nullptr;
  void create() {
#define X(n, H) if (name == #n) { check(HYPRE_ParCSR##H##Create(MPI_COMM_WORLD, &s), #H "Create"); return; }
    SMA_KRYLOV(X)
#undef X
    throw std::runtime_error("unknown hypre solver '" + name + "' (pcg gmres fgmres lgmres cogmres bicgstab)");
  }
  void destroy() {
    if (!s) return;
#define X(n, H) if (name == #n) HYPRE_ParCSR##H##Destroy(s);
    SMA_KRYLOV(X)
#undef X
    s = nullptr;
  }
  void set(const std::string& k, const std::string& v) {
#define X(n, H) if (name == #n) { set_param(n##_table(), #n, s, k, v); return; }
    SMA_KRYLOV(X)
#undef X
  }
  void set_precond(HYPRE_Solver p, HYPRE_PtrToParSolverFcn solve = HYPRE_BoomerAMGSolve,
                   HYPRE_PtrToParSolverFcn setup = HYPRE_BoomerAMGSetup) {
#define X(n, H) if (name == #n) HYPRE_ParCSR##H##SetPrecond(s, solve, setup, p);
    SMA_KRYLOV(X)
#undef X
  }
  // The preconditioner's own matrix (the float copy of A for a single-precision BoomerAMG). hypre has it
  // for these four solvers only (deck validation refuses the others).
  void set_precond_matrix(HYPRE_ParCSRMatrix M) {
    if (name == "pcg") HYPRE_PCGSetPrecondMatrix(s, (HYPRE_Matrix)M);
    else if (name == "gmres") HYPRE_GMRESSetPrecondMatrix(s, (HYPRE_Matrix)M);
    else if (name == "fgmres") HYPRE_FlexGMRESSetPrecondMatrix(s, (HYPRE_Matrix)M);
    else if (name == "bicgstab") HYPRE_BiCGSTABSetPrecondMatrix(s, (HYPRE_Matrix)M);
    else throw std::runtime_error("hypre " + name + " has no preconditioner matrix (precond_precision single)");
  }
  void setup(HYPRE_ParCSRMatrix A, HYPRE_ParVector b, HYPRE_ParVector x) {
#define X(n, H) if (name == #n) check(HYPRE_ParCSR##H##Setup(s, A, b, x), #H "Setup");
    SMA_KRYLOV(X)
#undef X
  }
  // Solve errors (e.g. max iterations reached) are reported via convergence, not thrown.
  void solve(HYPRE_ParCSRMatrix A, HYPRE_ParVector b, HYPRE_ParVector x) {
#define X(n, H) if (name == #n) HYPRE_ParCSR##H##Solve(s, A, b, x);
    SMA_KRYLOV(X)
#undef X
    HYPRE_ClearAllErrors();
  }
  int iters() {
    HYPRE_Int it = -1;
#define X(n, H) if (name == #n) HYPRE_ParCSR##H##GetNumIterations(s, &it);
    SMA_KRYLOV(X)
#undef X
    return it;
  }
  bool converged() {
    HYPRE_Int c = 1;  // BiCGSTAB has no getter: validity relies on the true residual anyway
    if (name == "pcg") HYPRE_PCGGetConverged(s, &c);
    else if (name == "gmres") HYPRE_GMRESGetConverged(s, &c);
    else if (name == "fgmres") HYPRE_FlexGMRESGetConverged(s, &c);
    else if (name == "lgmres") HYPRE_LGMRESGetConverged(s, &c);
    else if (name == "cogmres") HYPRE_COGMRESGetConverged(s, &c);
    return c != 0;
  }
};

// ---------------------------------------------------------------- IJ matrix from a CSR (device)
HYPRE_IJMatrix make_ij(HYPRE_Int n, const std::vector<HYPRE_Int>& ncols, const std::vector<HYPRE_Int>& cols,
                       const std::vector<HYPRE_Real>& vals) {
  std::vector<HYPRE_Int> rows(n);
  for (HYPRE_Int i = 0; i < n; ++i) rows[i] = i;
  size_t nnz = cols.size();
  HYPRE_Int *d_ncols, *d_rows, *d_cols;
  HYPRE_Real* d_vals;
  gpu::alloc(&d_ncols, n * sizeof(HYPRE_Int));
  gpu::alloc(&d_rows, n * sizeof(HYPRE_Int));
  gpu::alloc(&d_cols, nnz * sizeof(HYPRE_Int));
  gpu::alloc(&d_vals, nnz * sizeof(HYPRE_Real));
  gpu::to_device(d_ncols, ncols.data(), n * sizeof(HYPRE_Int));
  gpu::to_device(d_rows, rows.data(), n * sizeof(HYPRE_Int));
  gpu::to_device(d_cols, cols.data(), nnz * sizeof(HYPRE_Int));
  gpu::to_device(d_vals, vals.data(), nnz * sizeof(HYPRE_Real));
  HYPRE_IJMatrix ij;
  HYPRE_IJMatrixCreate(MPI_COMM_WORLD, 0, n - 1, 0, n - 1, &ij);
  HYPRE_IJMatrixSetObjectType(ij, HYPRE_PARCSR);
  HYPRE_IJMatrixInitialize_v2(ij, HYPRE_MEMORY_DEVICE);
  check(HYPRE_IJMatrixSetValues(ij, n, d_ncols, d_rows, d_cols, d_vals), "IJMatrixSetValues");
  check(HYPRE_IJMatrixAssemble(ij), "IJMatrixAssemble");
  gpu::sync();
  gpu::release(d_ncols); gpu::release(d_rows); gpu::release(d_cols); gpu::release(d_vals);
  return ij;
}

// ---------------------------------------------------------------- additive block-Jacobi
// z_i = AMG_i(r_i) for each contiguous block i (coupling blocks A_ij, i != j, are ignored), the
// hypre counterpart of PETSc PCFIELDSPLIT additive with one BoomerAMG per split.
struct BlockJacobi {
  std::vector<Block> split;
  std::vector<HYPRE_IJMatrix> ij;
  std::vector<HYPRE_ParCSRMatrix> A;
  std::vector<HYPRE_Solver> amg;
  std::vector<hypre_ParVector*> r, z;  // shells: data pointer set at each call

  // Diagonal blocks from the host CSR, renumbered from 0.
  void build(const Csr& h) {
    for (const Block& bl : split) {
      HYPRE_Int nb = (HYPRE_Int)(bl.end - bl.start);
      std::vector<HYPRE_Int> ncols(nb), cols;
      std::vector<HYPRE_Real> vals;
      for (int64_t i = bl.start; i < bl.end; ++i) {
        HYPRE_Int c = 0;
        for (int64_t k = h.rowptr[i]; k < h.rowptr[i + 1]; ++k) {
          int64_t j = h.colind[k];
          if (j < bl.start || j >= bl.end) continue;
          cols.push_back((HYPRE_Int)(j - bl.start));
          vals.push_back(h.values[k]);
          ++c;
        }
        ncols[i - bl.start] = c;
      }
      HYPRE_IJMatrix m = make_ij(nb, ncols, cols, vals);
      HYPRE_ParCSRMatrix pm;
      HYPRE_IJMatrixGetObject(m, (void**)&pm);
      ij.push_back(m);
      A.push_back(pm);
      HYPRE_BigInt part[2] = {0, (HYPRE_BigInt)nb};
      for (auto* v : {&r, &z}) {
        hypre_ParVector* pv = hypre_ParVectorCreate(MPI_COMM_WORLD, nb, part);
        hypre_ParVectorInitializeShell(pv);
        hypre_ParVectorSetDataOwner(pv, 0);
        v->push_back(pv);
      }
    }
  }
  void views(HYPRE_ParVector rf, HYPRE_ParVector zf) {
    HYPRE_Real* rd = hypre_VectorData(hypre_ParVectorLocalVector((hypre_ParVector*)rf));
    HYPRE_Real* zd = hypre_VectorData(hypre_ParVectorLocalVector((hypre_ParVector*)zf));
    for (size_t i = 0; i < split.size(); ++i) {
      hypre_ParVectorSetData(r[i], rd + split[i].start);
      hypre_ParVectorSetData(z[i], zd + split[i].start);
    }
  }
  static HYPRE_Int setup(HYPRE_Solver self, HYPRE_ParCSRMatrix, HYPRE_ParVector b, HYPRE_ParVector x) {
    auto* bj = (BlockJacobi*)self;
    bj->views(b, x);
    for (size_t i = 0; i < bj->split.size(); ++i) {
      HYPRE_Int e = HYPRE_BoomerAMGSetup(bj->amg[i], bj->A[i], (HYPRE_ParVector)bj->r[i], (HYPRE_ParVector)bj->z[i]);
      if (e) return e;
    }
    return 0;
  }
  static HYPRE_Int solve(HYPRE_Solver self, HYPRE_ParCSRMatrix, HYPRE_ParVector rr, HYPRE_ParVector zz) {
    auto* bj = (BlockJacobi*)self;
    bj->views(rr, zz);
    for (size_t i = 0; i < bj->split.size(); ++i)
      HYPRE_BoomerAMGSolve(bj->amg[i], bj->A[i], (HYPRE_ParVector)bj->r[i], (HYPRE_ParVector)bj->z[i]);
    return 0;
  }
  void destroy() {
    for (auto s : amg) HYPRE_BoomerAMGDestroy(s);
    for (auto m : ij) HYPRE_IJMatrixDestroy(m);
    for (auto* v : r) hypre_ParVectorDestroy(v);
    for (auto* v : z) hypre_ParVectorDestroy(v);
    amg.clear(); ij.clear(); A.clear(); r.clear(); z.clear();
  }
};

struct HypreDriver {
  HYPRE_IJMatrix ijA = nullptr;
  HYPRE_IJVector ijb = nullptr, ijx = nullptr;
  HYPRE_ParCSRMatrix A = nullptr;
  HYPRE_ParVector b = nullptr, x = nullptr;
  HYPRE_Int n = 0;
#ifdef HYPRE_MIXED_PRECISION
  // precond_precision single: row ids and entries per row of A's (device) CSR, kept from load, and the float
  // copy of A made at each setup.
  HYPRE_Int *d_rows_f = nullptr, *d_ncols_f = nullptr;
  HYPRE_IJMatrix ijAf = nullptr;
  HYPRE_ParCSRMatrix Af = nullptr;
  static constexpr HYPRE_Precision SINGLE = HYPRE_REAL_SINGLE;

  ~HypreDriver() {
    if (d_rows_f) gpu::release(d_rows_f);
    if (d_ncols_f) gpu::release(d_ncols_f);
  }

  // A's values converted to float on the GPU, then a float IJ matrix with A's pattern (device arrays only).
  void make_float_A() {
    auto* pA = (hypre_ParCSRMatrix*)A;
    hypre_CSRMatrix* diag = hypre_ParCSRMatrixDiag(pA);
    if (hypre_CSRMatrixNumCols(hypre_ParCSRMatrixOffd(pA)) != 0)
      throw std::runtime_error("precond_precision single: A has an off-processor part (1 rank expected)");
    static_assert(sizeof(HYPRE_BigInt) == sizeof(HYPRE_Int), "column ids passed as HYPRE_BigInt");
    HYPRE_Int nnz = hypre_CSRMatrixNumNonzeros(diag);
    float* fv;
    gpu::alloc(&fv, (size_t)nnz * sizeof(float));
    check(hypre_RealArrayCopy_mp(HYPRE_REAL_DOUBLE, hypre_CSRMatrixData(diag), HYPRE_MEMORY_DEVICE, SINGLE, fv,
                                 HYPRE_MEMORY_DEVICE, nnz), "RealArrayCopy_mp");
    check(HYPRE_IJMatrixCreate_pre(SINGLE, MPI_COMM_WORLD, 0, n - 1, 0, n - 1, &ijAf), "IJMatrixCreate (float)");
    HYPRE_IJMatrixSetObjectType_pre(SINGLE, ijAf, HYPRE_PARCSR);
    HYPRE_IJMatrixInitialize_v2_pre(SINGLE, ijAf, HYPRE_MEMORY_DEVICE);
    check(HYPRE_IJMatrixSetValues2_pre(SINGLE, ijAf, n, d_ncols_f, d_rows_f, hypre_CSRMatrixI(diag),
                                       (const HYPRE_BigInt*)hypre_CSRMatrixJ(diag), fv), "IJMatrixSetValues2 (float)");
    check(HYPRE_IJMatrixAssemble_pre(SINGLE, ijAf), "IJMatrixAssemble (float)");
    HYPRE_IJMatrixGetObject_pre(SINGLE, ijAf, (void**)&Af);
    gpu::sync();
    gpu::release(fv);
  }
  // The float BoomerAMG as a preconditioner of the double Krylov method: b (the residual) -> float, one
  // BoomerAMG application, correction -> double. b is never written (HYPRE_BoomerAMGSolve_mp writes it back,
  // rounded). The two float vectors are made once per setup.
  struct FloatAmg {
    HYPRE_Solver amg = nullptr;
    HYPRE_ParVector bf = nullptr, xf = nullptr;
    static HYPRE_Int setup(HYPRE_Solver p, HYPRE_ParCSRMatrix Mf, HYPRE_ParVector b, HYPRE_ParVector x) {
      auto* f = (FloatAmg*)p;
      auto* pM = (hypre_ParCSRMatrix*)Mf;
      for (HYPRE_ParVector* v : {&f->bf, &f->xf}) {
        HYPRE_ParVectorCreate_pre(SINGLE, hypre_ParCSRMatrixComm(pM), hypre_ParCSRMatrixGlobalNumRows(pM),
                                  hypre_ParCSRMatrixRowStarts(pM), v);
        HYPRE_ParVectorInitialize_pre(SINGLE, *v);
      }
      HYPRE_ParVectorCopy_mp(b, f->bf);
      HYPRE_ParVectorCopy_mp(x, f->xf);
      return HYPRE_BoomerAMGSetup_pre(SINGLE, f->amg, Mf, f->bf, f->xf);
    }
    static HYPRE_Int solve(HYPRE_Solver p, HYPRE_ParCSRMatrix Mf, HYPRE_ParVector b, HYPRE_ParVector x) {
      auto* f = (FloatAmg*)p;
      HYPRE_ParVectorCopy_mp(b, f->bf);
      HYPRE_ParVectorCopy_mp(x, f->xf);  // the Krylov methods pass x = 0
      HYPRE_Int ierr = HYPRE_BoomerAMGSolve_pre(SINGLE, f->amg, Mf, f->bf, f->xf);
      HYPRE_ParVectorCopy_mp(f->xf, x);
      return ierr;
    }
    void destroy() {
      if (amg) HYPRE_BoomerAMGDestroy_pre(SINGLE, amg);
      if (bf) HYPRE_ParVectorDestroy_pre(SINGLE, bf);
      if (xf) HYPRE_ParVectorDestroy_pre(SINGLE, xf);
      amg = nullptr; bf = xf = nullptr;
    }
  };

  void destroy_float_A() {
    if (ijAf) HYPRE_IJMatrixDestroy_pre(SINGLE, ijAf);
    ijAf = nullptr;
    Af = nullptr;
  }
#endif

  void load(const Csr& h, const std::vector<double>& hb) {
    if (h.nrows > INT32_MAX || h.nnz > INT32_MAX) throw std::runtime_error("hypre built without int64");
    n = (HYPRE_Int)h.nrows;
    // Device copies of the CSR in IJ form (ncols per row, col ids, values).
    {
      std::vector<HYPRE_Int> ncols(n), cols(h.nnz);
      for (HYPRE_Int i = 0; i < n; ++i) ncols[i] = (HYPRE_Int)(h.rowptr[i + 1] - h.rowptr[i]);
      for (int64_t k = 0; k < h.nnz; ++k) cols[k] = (HYPRE_Int)h.colind[k];
      ijA = make_ij(n, ncols, cols, h.values);
    }
    HYPRE_IJMatrixGetObject(ijA, (void**)&A);
    std::vector<HYPRE_Int> rows(n);
    for (HYPRE_Int i = 0; i < n; ++i) rows[i] = i;
    HYPRE_Int* d_rows;
    HYPRE_Real *d_b, *d_zero;
    gpu::alloc(&d_rows, n * sizeof(HYPRE_Int));
    gpu::alloc(&d_b, n * sizeof(HYPRE_Real));
    gpu::alloc(&d_zero, n * sizeof(HYPRE_Real));
    gpu::to_device(d_rows, rows.data(), n * sizeof(HYPRE_Int));
    gpu::to_device(d_b, hb.data(), n * sizeof(HYPRE_Real));
    gpu::zero(d_zero, n * sizeof(HYPRE_Real));

    HYPRE_IJVectorCreate(MPI_COMM_WORLD, 0, n - 1, &ijb);
    HYPRE_IJVectorSetObjectType(ijb, HYPRE_PARCSR);
    HYPRE_IJVectorInitialize_v2(ijb, HYPRE_MEMORY_DEVICE);
    HYPRE_IJVectorSetValues(ijb, n, d_rows, d_b);
    HYPRE_IJVectorAssemble(ijb);
    HYPRE_IJVectorGetObject(ijb, (void**)&b);

    HYPRE_IJVectorCreate(MPI_COMM_WORLD, 0, n - 1, &ijx);
    HYPRE_IJVectorSetObjectType(ijx, HYPRE_PARCSR);
    HYPRE_IJVectorInitialize_v2(ijx, HYPRE_MEMORY_DEVICE);
    HYPRE_IJVectorSetValues(ijx, n, d_rows, d_zero);
    HYPRE_IJVectorAssemble(ijx);
    HYPRE_IJVectorGetObject(ijx, (void**)&x);
    gpu::sync();
#ifdef HYPRE_MIXED_PRECISION
    {  // entries per row of A as assembled (its CSR row pointer), for the float copy
      std::vector<HYPRE_Int> I(n + 1), nc(n);
      gpu::to_host(I.data(), hypre_CSRMatrixI(hypre_ParCSRMatrixDiag((hypre_ParCSRMatrix*)A)),
                   (n + 1) * sizeof(HYPRE_Int));
      for (HYPRE_Int i = 0; i < n; ++i) nc[i] = I[i + 1] - I[i];
      gpu::alloc(&d_ncols_f, n * sizeof(HYPRE_Int));
      gpu::to_device(d_ncols_f, nc.data(), n * sizeof(HYPRE_Int));
      d_rows_f = d_rows;
      d_rows = nullptr;
    }
#endif
    if (d_rows) gpu::release(d_rows);
    gpu::release(d_b); gpu::release(d_zero);
  }

  void zero_x() { HYPRE_ParVectorSetConstantValues(x, 0.0); }

  std::vector<double> x_host() {  // the device data of x, copied to the host (after the solve completes)
    std::vector<double> hx(n);
    gpu::sync();
    gpu::to_host(hx.data(), hypre_VectorData(hypre_ParVectorLocalVector((hypre_ParVector*)x)), n * sizeof(HYPRE_Real));
    return hx;
  }

  template <class S>
  static void complexities(HYPRE_Solver amg, S& st, bool single = false) {
    std::vector<double> lr, lz;
    if (single) {
#ifdef HYPRE_MIXED_PRECISION
      amg_levels_flt(amg, lr, lz);
#endif
    } else {
      auto* data = (hypre_ParAMGData*)amg;
      hypre_ParCSRMatrix** As = hypre_ParAMGDataAArray(data);
      for (int l = 0; l < hypre_ParAMGDataNumLevels(data); ++l) {
        hypre_ParCSRMatrixSetDNumNonzeros(As[l]);
        lz.push_back(hypre_ParCSRMatrixDNumNonzeros(As[l]));
        lr.push_back((double)hypre_ParCSRMatrixGlobalNumRows(As[l]));
      }
    }
    int L = (int)lr.size();
    double nnz0 = 0, nnz = 0, rows0 = 0, rows = 0;
    for (int l = 0; l < L; ++l) {
      double z = lz[l], r = lr[l];
      if (l == 0) { nnz0 = z; rows0 = r; }
      nnz += z; rows += r;
      st.level_rows.push_back(r); st.level_nnz.push_back(z);
    }
    st.levels = L;
    st.op_complexity = nnz0 > 0 ? nnz / nnz0 : NAN;
    st.grid_complexity = rows0 > 0 ? rows / rows0 : NAN;
  }

  Json run(const Request& rq, const Csr& hA, const std::vector<double>& hb) {
    double tol = std::stod(rq.need("tol"));
    auto cfg = read_config_lines(rq.need("config"));
    std::string solver_name;
    for (auto& c : cfg) if (c.section == "solver") solver_name = c.value;
    if (solver_name.empty()) throw std::runtime_error("config has no 'solver' line");
    const std::string precision = rq.get("precond_precision", "double");
    if (precision != "double" && precision != "single")
      throw std::runtime_error("precond_precision '" + precision + "' (double or single)");
    const bool single = precision == "single";
#ifndef HYPRE_MIXED_PRECISION
    if (single) throw std::runtime_error("precond_precision single: hypre is not built with precision=mixed");
#endif

    // Global (backend) settings apply to the whole library and cannot be read back: set them before
    // building solvers, and ask the dispatcher for a fresh driver afterwards (result key
    // driver_restart) so that they never leak into the next request.
    bool global_set = false;
    for (auto& c : cfg)
      if (c.section == "backend_param") {
        global_set = true;
        set_param(backend_table(), "backend", nullptr, c.key, c.value);
      }

    BlockJacobi bj;
    bj.split = read_split(rq, hA.nrows);
    std::map<std::string, size_t> block_index;
    for (size_t i = 0; i < bj.split.size(); ++i) block_index[bj.split[i].name] = i;
    for (auto& c : cfg)
      if (c.section == "block_param" && !block_index.count(c.block))
        throw std::runtime_error("block_param for '" + c.block + "', which is not in the split");

    RunStats st;
    Measure m(rq);
    MemSampler mem;
    mem.start();
    st.mem_baseline = mem.baseline();
    std::unique_ptr<Krylov> k;
    HYPRE_Solver amg = nullptr;
#ifdef HYPRE_MIXED_PRECISION
    FloatAmg famg;  // precond_precision single: amg wrapped with its float vectors
#endif
    bool first = true;
    int nsetup = 0;  // the first m.warmup setups are warm-up ones (their solve records the residual history)
    const double bnorm = norm2(hb);
    auto release = [&] {
#ifdef HYPRE_MIXED_PRECISION
      if (single) { famg.amg = amg; famg.destroy(); amg = nullptr; }
      destroy_float_A();
#endif
      if (amg) { HYPRE_BoomerAMGDestroy(amg); amg = nullptr; }
      bj.destroy();
      if (k) { k->destroy(); k.reset(); }
    };
    auto new_amg = [&](HYPRE_Solver& s) {
#ifdef HYPRE_MIXED_PRECISION
      if (single) {
        check(HYPRE_BoomerAMGCreate_pre(SINGLE, &s), "BoomerAMGCreate (float)");
        HYPRE_BoomerAMGSetTol_pre(SINGLE, s, 0.0);
        HYPRE_BoomerAMGSetMaxIter_pre(SINGLE, s, 1);
        return;
      }
#endif
      check(HYPRE_BoomerAMGCreate(&s), "BoomerAMGCreate");
      HYPRE_BoomerAMGSetTol(s, 0.0);  // one V-cycle per application (override with MaxIter/Tol)
      HYPRE_BoomerAMGSetMaxIter(s, 1);
    };
    auto setup = [&] {
      k = std::make_unique<Krylov>(Krylov{solver_name});
      k->create();
      double t_blocks = 0;  // extraction of the diagonal blocks (or the float copy of A) is part of the setup
      if (bj.split.empty()) {
#ifdef HYPRE_MIXED_PRECISION
        if (single) {
          gpu::sync();
          double t = now();
          make_float_A();
          t_blocks = now() - t;
        }
#endif
        new_amg(amg);
      } else {
        double t = now();
        bj.build(hA);
        t_blocks = now() - t;
        bj.amg.resize(bj.split.size());
        for (auto& s : bj.amg) new_amg(s);
      }
      for (auto& c : cfg) {
        if (c.section == "solver_param") k->set(c.key, c.value);
        if (c.section == "precond_param") {
#ifdef HYPRE_MIXED_PRECISION
          PrecisionScope ps(single ? SINGLE : HYPRE_REAL_DOUBLE);
#endif
          set_amg_param(amg, c.key, c.value);
        }
        if (c.section == "block_param") set_amg_param(bj.amg[block_index[c.block]], c.key, c.value);
      }
      if (nsetup++ < m.warmup) {  // warm-up: per-iteration norms printed (and parsed) for the residual history
        k->set("PrintLevel", "2");
        k->set("Logging", "1");
      }
      if (bj.split.empty() && single) {
#ifdef HYPRE_MIXED_PRECISION
        famg.amg = amg;
        k->set_precond((HYPRE_Solver)&famg, FloatAmg::solve, FloatAmg::setup);
        k->set_precond_matrix(Af);
#endif
      } else if (bj.split.empty()) k->set_precond(amg);
      else k->set_precond((HYPRE_Solver)&bj, BlockJacobi::solve, BlockJacobi::setup);
      gpu::sync();
      double t0 = now();
      k->setup(A, b, x);
      gpu::sync();
      return now() - t0 + t_blocks;
    };
    auto solve = [&](int i) {
      zero_x();
      gpu::sync();
      StdoutCapture cap;
      if (i < 0) cap.start();
      double t0 = now();
      k->solve(A, b, x);
      gpu::sync();
      double tv = now() - t0;
      if (i < 0) {
        st.residual_history = parse_hypre_history(cap.stop(), bnorm);
        st.residual_history_norm = "hypre Krylov norm (2-norm with TwoNorm 1)";
      }
      if (i >= 0) {
        st.iters_all.push_back(k->iters());
        st.lib_converged = k->converged();
        st.relres_true.push_back(true_relres(hA, x_host(), hb));
        if (first) {
          first = false;
          if (amg) complexities(amg, st, single);
          for (size_t b = 0; b < bj.split.size(); ++b) {
            BlockStats bs;
            bs.name = bj.split[b].name;
            bs.start = bj.split[b].start;
            bs.end = bj.split[b].end;
            bs.precond = "BoomerAMG";
            complexities(bj.amg[b], bs);
            st.blocks.push_back(bs);
          }
        }
      }
      return tv;
    };
    try {
      measure(m, st, setup, solve, release);
    } catch (std::exception& e) {
      st.error = e.what();
    }
    mem.stop();
    st.mem_peak = mem.peak();
    Json j;
    fill_result(j, rq, "hypre", HYPRE_RELEASE_VERSION, st, tol);
    j.str("solver", solver_name).boolean("driver_restart", global_set);
    return j;
  }
};

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  HYPRE_Initialize();
  HYPRE_SetMemoryLocation(HYPRE_MEMORY_DEVICE);
  HYPRE_SetExecutionPolicy(HYPRE_EXEC_DEVICE);
  int rc;
  {
    HypreDriver d;
    rc = serve(d, argc, argv);
  }
  HYPRE_Finalize();
  MPI_Finalize();
  return rc;
}
