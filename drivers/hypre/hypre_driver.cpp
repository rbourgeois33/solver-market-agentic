// hypre BoomerAMG + hypre Krylov bench server (GPU, device memory, 1 MPI rank in v1).
// Config lines (written by sma/deck.py):
//   solver <pcg|gmres|fgmres|lgmres|cogmres|bicgstab>
//   solver_param  <Name> <value>   -> HYPRE_ParCSR<Solver>Set<Name>
//   precond_param <Name> <value>   -> HYPRE_BoomerAMGSet<Name>   ("Name:k" for (value, k) setters)
//   backend_param <Name> <value>   -> HYPRE_Set<Name> (global, e.g. SpGemmUseVendor)
//   block_param <block> <Name> <value> -> HYPRE_BoomerAMGSet<Name> of that block's BoomerAMG
//   precond <boomeramg|mgr|fsai>   the preconditioner (precond_param: HYPRE_<BoomerAMG|MGR|FSAI>Set<Name>)
//   mgr_level <i> <block,...>      MGR: the blocks kept as C-points at level i
// BoomerAMG with a split (request key "split"): additive block-Jacobi preconditioner, one BoomerAMG per
// diagonal block A_ii (built from the CSR at each setup, timed); blocks are contiguous row ranges, so
// the block vectors are views at an offset of the Krylov vectors (no copies).
// MGR: hypre's multigrid reduction with the split's blocks as fields (HYPRE_MGRSetCpointsByContiguousBlock);
// a block with block_params gets a BoomerAMG: the F-solver of the level that eliminates exactly that block,
// or the coarse solver when it is the only block left (sma/deck.py mgr_roles). Tools' defaults: Tol 0,
// MaxIter 1 (one cycle per application), NonCpointsToFpoints 1 (only the deck's C-points are kept; 0 would
// let classical coarsening add C-points).
// FSAI: whole-matrix preconditioner; tools' defaults Tolerance 0, MaxIterations 1, ZeroGuess 1.
#include <mpi.h>

#include <functional>

#include "HYPRE.h"
#include "HYPRE_parcsr_ls.h"
#include "_hypre_parcsr_ls.h"  // AMG hierarchy internals, for complexities
#include "sma_common.hpp"

using namespace sma;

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
    if (c.section == "solver" || c.section == "precond") { ss >> c.value; out.push_back(c); continue; }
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
HYPRE_Real* real_array(const std::string& v) {
  auto e = split_list(v);
  HYPRE_Real* a = hypre_CTAlloc(HYPRE_Real, e.size(), HYPRE_MEMORY_HOST);
  for (size_t i = 0; i < e.size(); ++i) a[i] = to_real(e[i]);
  return a;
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

// ---------------------------------------------------------------- MGR (hypre multigrid reduction)
struct Mgr {
  HYPRE_Solver s = nullptr;
  std::vector<HYPRE_Solver> amg;  // per block (split order): its BoomerAMG, or nullptr
  std::vector<std::pair<std::string, int>> role;  // per block: ("F", level) | ("coarse", nlevels) | ("", -1)
  void destroy() {
    if (s) { HYPRE_MGRDestroy(s); s = nullptr; }  // user sub-solvers are not destroyed by MGR
    for (auto& a : amg)
      if (a) { HYPRE_BoomerAMGDestroy(a); a = nullptr; }
  }
};

struct HypreDriver {
  HYPRE_IJMatrix ijA = nullptr;
  HYPRE_IJVector ijb = nullptr, ijx = nullptr;
  HYPRE_ParCSRMatrix A = nullptr;
  HYPRE_ParVector b = nullptr, x = nullptr;
  HYPRE_Int n = 0;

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
    gpu::release(d_rows); gpu::release(d_b); gpu::release(d_zero);
  }

  void zero_x() { HYPRE_ParVectorSetConstantValues(x, 0.0); }

  std::vector<double> x_host() {  // the device data of x, copied to the host (after the solve completes)
    std::vector<double> hx(n);
    gpu::sync();
    gpu::to_host(hx.data(), hypre_VectorData(hypre_ParVectorLocalVector((hypre_ParVector*)x)), n * sizeof(HYPRE_Real));
    return hx;
  }

  template <class S>
  static void complexities(HYPRE_Solver amg, S& st) {
    auto* data = (hypre_ParAMGData*)amg;
    int L = hypre_ParAMGDataNumLevels(data);
    hypre_ParCSRMatrix** As = hypre_ParAMGDataAArray(data);
    double nnz0 = 0, nnz = 0, rows0 = 0, rows = 0;
    for (int l = 0; l < L; ++l) {
      hypre_ParCSRMatrixSetDNumNonzeros(As[l]);
      double z = hypre_ParCSRMatrixDNumNonzeros(As[l]);
      double r = (double)hypre_ParCSRMatrixGlobalNumRows(As[l]);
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
    std::string solver_name, precond_name = "boomeramg";
    std::vector<std::vector<std::string>> mgr_levels;
    for (auto& c : cfg) {
      if (c.section == "solver") solver_name = c.value;
      if (c.section == "precond") precond_name = c.value;
      if (c.section == "mgr_level") {
        size_t i = (size_t)to_int(c.key);
        if (mgr_levels.size() <= i) mgr_levels.resize(i + 1);
        mgr_levels[i] = split_list(c.value);
      }
    }
    if (solver_name.empty()) throw std::runtime_error("config has no 'solver' line");
    if (precond_name != "boomeramg" && precond_name != "mgr" && precond_name != "fsai")
      throw std::runtime_error("unknown hypre precond '" + precond_name + "' (boomeramg mgr fsai)");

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
    const bool use_mgr = precond_name == "mgr", use_fsai = precond_name == "fsai";
    if (use_mgr && (bj.split.size() < 2 || mgr_levels.empty()))
      throw std::runtime_error("precond mgr needs a split and mgr_level lines");
    if (use_fsai && !bj.split.empty()) throw std::runtime_error("precond fsai takes no split");
    Mgr mgr;
    std::vector<bool> has_block_params(bj.split.size(), false);
    for (auto& c : cfg)
      if (c.section == "block_param") has_block_params[block_index[c.block]] = true;
    if (use_mgr) {  // roles of the blocks (as sma/deck.py mgr_roles)
      mgr.role.assign(bj.split.size(), {"", -1});
      mgr.amg.assign(bj.split.size(), nullptr);
      std::vector<std::string> prev;
      for (auto& b : bj.split) prev.push_back(b.name);
      for (size_t l = 0; l < mgr_levels.size(); ++l) {
        std::vector<std::string> elim;
        for (auto& n : prev) {
          if (!block_index.count(n)) throw std::runtime_error("mgr_level: unknown block '" + n + "'");
          if (std::find(mgr_levels[l].begin(), mgr_levels[l].end(), n) == mgr_levels[l].end()) elim.push_back(n);
        }
        if (elim.size() == 1) mgr.role[block_index[elim[0]]] = {"F", (int)l};
        prev = mgr_levels[l];
      }
      if (prev.size() == 1) mgr.role[block_index[prev[0]]] = {"coarse", (int)mgr_levels.size()};
      for (size_t i = 0; i < bj.split.size(); ++i)
        if (has_block_params[i] && mgr.role[i].second < 0)
          throw std::runtime_error("block_param for '" + bj.split[i].name + "': with MGR only a block eliminated "
                                   "alone at a level (F-solver) or left alone at the end (coarse solver) has a BoomerAMG");
    }

    RunStats st;
    Measure m(rq);
    MemSampler mem(std::stol(rq.get("mem_sample_us", "1000")));
    mem.start();
    st.mem_baseline = mem.baseline();
    std::unique_ptr<Krylov> k;
    HYPRE_Solver amg = nullptr, fsai = nullptr;
    bool first = true;
    int nsetup = 0;  // the first m.warmup setups are warm-up ones (their solve records the residual history)
    const double bnorm = norm2(hb);
    auto release = [&] {
      if (amg) { HYPRE_BoomerAMGDestroy(amg); amg = nullptr; }
      if (fsai) { HYPRE_FSAIDestroy(fsai); fsai = nullptr; }
      mgr.destroy();
      bj.destroy();
      if (k) { k->destroy(); k.reset(); }
    };
    auto new_amg = [&](HYPRE_Solver& s) {
      check(HYPRE_BoomerAMGCreate(&s), "BoomerAMGCreate");
      HYPRE_BoomerAMGSetTol(s, 0.0);  // one V-cycle per application (override with MaxIter/Tol)
      HYPRE_BoomerAMGSetMaxIter(s, 1);
    };
    auto setup = [&] {
      k = std::make_unique<Krylov>(Krylov{solver_name});
      k->create();
      double t_blocks = 0;  // extraction of the diagonal blocks is part of the setup
      if (use_mgr) {
        check(HYPRE_MGRCreate(&mgr.s), "MGRCreate");
        HYPRE_MGRSetTol(mgr.s, 0.0);  // one MGR cycle per application
        HYPRE_MGRSetMaxIter(mgr.s, 1);
        // C-points first: it also sets the number of levels, which the per-level setters read
        const HYPRE_Int nb = (HYPRE_Int)bj.split.size(), nl = (HYPRE_Int)mgr_levels.size();
        std::vector<HYPRE_BigInt> starts(nb);
        for (HYPRE_Int i = 0; i < nb; ++i) starts[i] = (HYPRE_BigInt)bj.split[i].start;
        std::vector<std::vector<HYPRE_Int>> idx(nl);
        std::vector<HYPRE_Int> ncpt(nl);
        std::vector<HYPRE_Int*> idxp(nl);
        for (HYPRE_Int l = 0; l < nl; ++l) {
          for (auto& n : mgr_levels[l]) idx[l].push_back((HYPRE_Int)block_index[n]);
          ncpt[l] = (HYPRE_Int)idx[l].size();
          idxp[l] = idx[l].data();
        }
        check(HYPRE_MGRSetCpointsByContiguousBlock(mgr.s, nb, nl, starts.data(), ncpt.data(), idxp.data()),
              "MGRSetCpointsByContiguousBlock");
        HYPRE_MGRSetNonCpointsToFpoints(mgr.s, 1);
        for (HYPRE_Int i = 0; i < nb; ++i)
          if (has_block_params[i]) new_amg(mgr.amg[i]);
      } else if (use_fsai) {
        check(HYPRE_FSAICreate(&fsai), "FSAICreate");
        HYPRE_FSAISetTolerance(fsai, 0.0);  // one application per call
        HYPRE_FSAISetMaxIterations(fsai, 1);
        HYPRE_FSAISetZeroGuess(fsai, 1);
      } else if (bj.split.empty()) {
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
          if (use_mgr) set_param(mgr_table(), "MGR", mgr.s, c.key, c.value);
          else if (use_fsai) set_param(fsai_table(), "FSAI", fsai, c.key, c.value);
          else set_amg_param(amg, c.key, c.value);
        }
        if (c.section == "block_param") {
          size_t bi = block_index[c.block];
          set_amg_param(use_mgr ? mgr.amg[bi] : bj.amg[bi], c.key, c.value);
        }
      }
      if (use_mgr)  // the blocks' BoomerAMGs as MGR sub-solvers (after the per-level parameters)
        for (size_t i = 0; i < mgr.amg.size(); ++i) {
          if (!mgr.amg[i]) continue;
          if (mgr.role[i].first == "F") check(HYPRE_MGRSetFSolverAtLevel(mgr.s, mgr.amg[i], mgr.role[i].second),
                                              "MGRSetFSolverAtLevel");
          else check(HYPRE_MGRSetCoarseSolver(mgr.s, HYPRE_BoomerAMGSolve, HYPRE_BoomerAMGSetup, mgr.amg[i]),
                     "MGRSetCoarseSolver");
        }
      if (nsetup++ < m.warmup) {  // warm-up: per-iteration norms printed (and parsed) for the residual history
        k->set("PrintLevel", "2");
        k->set("Logging", "1");
      }
      if (use_mgr) k->set_precond(mgr.s, HYPRE_MGRSolve, HYPRE_MGRSetup);
      else if (use_fsai) k->set_precond(fsai, HYPRE_FSAISolve, HYPRE_FSAISetup);
      else if (bj.split.empty()) k->set_precond(amg);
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
          if (amg) complexities(amg, st);
          for (size_t b = 0; b < bj.split.size(); ++b) {
            BlockStats bs;
            bs.name = bj.split[b].name;
            bs.start = bj.split[b].start;
            bs.end = bj.split[b].end;
            if (use_mgr) {
              const auto& r = mgr.role[b];
              bs.precond = r.first == "F" ? "MGR F-points, level " + std::to_string(r.second)
                                          : r.first == "coarse" ? std::string("MGR coarse grid") : std::string("MGR");
              if (mgr.amg[b]) {
                bs.precond = "BoomerAMG (" + bs.precond + ")";
                complexities(mgr.amg[b], bs);
              }
            } else {
              bs.precond = "BoomerAMG";
              complexities(bj.amg[b], bs);
            }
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
    j.str("solver", solver_name).str("precond", precond_name).boolean("driver_restart", global_set);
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
