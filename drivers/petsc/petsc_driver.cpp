// PETSc KSP + PCGAMG bench server (GPU matrices: aijkokkos / aijcusparse, 1 MPI rank in v1).
// Config: one line of PETSc options (written by sma/deck.py), inserted into the global options
// database for the duration of one request. mat_type (always given: sma/deck.py defaults it to aijkokkos)
// and vec_type choose the GPU backend; one matrix per mat_type is cached so the CSR is uploaded once per type.
#include <petscksp.h>

#include <cstdarg>

#include "sma_common.hpp"

using namespace sma;

namespace {

void ck(PetscErrorCode e, const char* what) {
  if (e) throw std::runtime_error(std::string("PETSc error in ") + what + " (code " + std::to_string(e) + ")");
}

// Levels of a PCGAMG / PCMG preconditioner, finest first. False if pc is not multigrid.
bool mg_info(PC pc, int& levels, std::vector<double>& rows_out, std::vector<double>& nnz_out, double& gc_out,
             double& oc_out) {
  PetscBool is_mg = PETSC_FALSE;
  PetscObjectTypeCompareAny((PetscObject)pc, &is_mg, PCGAMG, PCMG, "");
  if (!is_mg) return false;
  PetscInt L;
  PCMGGetLevels(pc, &L);
  levels = (int)L;
  PetscReal gc, oc;
  if (PCMGGetGridComplexity(pc, &gc, &oc) == 0) { gc_out = gc; oc_out = oc; }
  for (PetscInt l = L - 1; l >= 0; --l) {  // PCMG numbers the coarsest level 0: report finest first
    KSP lk;
    Mat Al;
    PetscInt rows;
    MatInfo info;
    if (PCMGGetSmoother(pc, l, &lk) || KSPGetOperators(lk, &Al, nullptr) || MatGetSize(Al, &rows, nullptr) ||
        MatGetInfo(Al, MAT_GLOBAL_SUM, &info))
      break;
    rows_out.push_back((double)rows);
    nnz_out.push_back(info.nz_used);
  }
  return true;
}

struct PetscDriver {
  std::map<std::string, Mat> mats;  // by mat_type
  std::vector<PetscInt> coo_i, coo_j;
  std::vector<PetscScalar> vals, hb;
  PetscInt n = 0;

  void load(const Csr& h, const std::vector<double>& b) {
    n = (PetscInt)h.nrows;
    coo_i.resize(h.nnz);
    coo_j.resize(h.nnz);
    vals.assign(h.values.begin(), h.values.end());
    for (int64_t i = 0; i < h.nrows; ++i)
      for (int64_t k = h.rowptr[i]; k < h.rowptr[i + 1]; ++k) { coo_i[k] = (PetscInt)i; coo_j[k] = (PetscInt)h.colind[k]; }
    hb.assign(b.begin(), b.end());
    get_mat("aijkokkos");  // default backend uploaded at load time
  }

  // Cached matrix of this type (built without reading options, so no request's matrix options leak into it).
  Mat get_mat(const std::string& type) {
    auto it = mats.find(type);
    if (it != mats.end()) return it->second;
    Mat A = new_mat(type, false);
    mats[type] = A;
    return A;
  }

  // with_options: MatSetFromOptions after the type, for matrix options such as -mat_cusparse_spmv_alg
  // (they are read only there, and keep their last value as default: hence a fresh, uncached matrix).
  Mat new_mat(const std::string& type, bool with_options) {
    Mat A;
    ck(MatCreate(PETSC_COMM_WORLD, &A), "MatCreate");
    ck(MatSetSizes(A, n, n, PETSC_DETERMINE, PETSC_DETERMINE), "MatSetSizes");
    ck(MatSetType(A, type.c_str()), "MatSetType");
    if (with_options) ck(MatSetFromOptions(A), "MatSetFromOptions");
    ck(MatSetPreallocationCOO(A, (PetscCount)coo_i.size(), coo_i.data(), coo_j.data()), "MatSetPreallocationCOO");
    ck(MatSetValuesCOO(A, vals.data(), INSERT_VALUES), "MatSetValuesCOO");
    ck(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY), "MatAssemblyBegin");
    ck(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY), "MatAssemblyEnd");
    return A;
  }

  // Any -mat_* option other than -mat_type (matrix options, e.g. -mat_cusparse_spmv_alg)?
  static bool has_mat_options(const std::string& opts) {
    std::istringstream ss(opts);
    std::string t;
    while (ss >> t)
      if (t.rfind("-mat_", 0) == 0 && t != "-mat_type") return true;
    return false;
  }

  static std::string opt_string(const char* name, const char* def) {
    char buf[256];
    PetscBool set = PETSC_FALSE;
    PetscOptionsGetString(nullptr, nullptr, name, buf, sizeof buf, &set);
    return set ? std::string(buf) : std::string(def);
  }

  Json run(const Request& rq, const Csr& hA, const std::vector<double>& hbv) {
    double tol = std::stod(rq.need("tol"));
    std::ifstream in(rq.need("config"));
    std::string opts((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    // PetscOptionsInsertString splits on spaces only: a newline would end up inside the last value.
    for (char& c : opts)
      if (c == '\n' || c == '\r' || c == '\t') c = ' ';

    ck(PetscOptionsClear(nullptr), "PetscOptionsClear");
    ck(PetscOptionsInsertString(nullptr, opts.c_str()), "PetscOptionsInsertString");
    std::string mat_type = opt_string("-mat_type", "aijkokkos");
    std::string vec_type = opt_string("-vec_type", "");
    const bool own_mat = has_mat_options(opts);
    Mat A = own_mat ? new_mat(mat_type, true) : get_mat(mat_type);
    // -log_view: PETSc reads it only at PetscInitialize; this server turns logging on for this request and
    // prints the log into lib.log after the timed runs (timings then include the logging overhead).
    // GPU events have no time in the log ("n/a") unless GPU timing is on (-log_view_gpu_time, read only at
    // PetscInitialize too): turned on with -log_view (the process restarts after a log_view request anyway).
    PetscBool log_view = PETSC_FALSE;
    PetscOptionsHasName(nullptr, nullptr, "-log_view", &log_view);
    if (log_view) {
      PetscBool gpu_time_set = PETSC_FALSE;
      PetscOptionsHasName(nullptr, nullptr, "-log_view_gpu_time", &gpu_time_set);  // marks it used
      PetscLogGpuTime();  // error only if already on (a second log_view in the same process): ignored
      ck(PetscLogDefaultBegin(), "PetscLogDefaultBegin");
    }
    Vec x, b;
    ck(MatCreateVecs(A, &x, &b), "MatCreateVecs");
    if (!vec_type.empty()) { ck(VecSetType(x, vec_type.c_str()), "VecSetType"); ck(VecSetType(b, vec_type.c_str()), "VecSetType"); }
    {
      PetscScalar* p;
      ck(VecGetArrayWrite(b, &p), "VecGetArrayWrite");
      std::copy(hb.begin(), hb.end(), p);
      ck(VecRestoreArrayWrite(b, &p), "VecRestoreArrayWrite");
    }

    // deck split: one IS per block, named like the deck (options fieldsplit_<name>_...)
    std::vector<Block> split = read_split(rq, hA.nrows);
    RunStats st;
    Measure m(rq);
    std::string ksp_type, pc_type, reason_str;
    MemSampler mem(std::stol(rq.get("mem_sample_us", "1000")));
    mem.start();
    st.mem_baseline = mem.baseline();
    KSP ksp = nullptr;
    PC pc = nullptr;
    bool first = true;
    // deck `nullspace: constant`: the constant vector is removed from b by this driver, in the timed region of
    // every solve (from a copy b0 of the original b), and set as the null space of A, so that KSP removes it from
    // the iterates (A is cached: detached after the run). Not as the transpose null space: with it, PETSc's
    // KSPSolve duplicates, copies and projects its right-hand side on EVERY KSPSolve, including each smoother
    // solve on the finest level (same matrix); with VecKokkos each duplicate zero-initialises host and device
    // arrays and fences (PETSc 3.26: 213 ms instead of 43 ms per solve on an 8M-row GAMG case).
    const bool nullspace = rq.get("nullspace") == "constant";
    MatNullSpace ns = nullptr;
    Vec b0 = nullptr;
    if (nullspace) {
      ck(MatNullSpaceCreate(PETSC_COMM_WORLD, PETSC_TRUE, 0, nullptr, &ns), "MatNullSpaceCreate");
      ck(MatSetNullSpace(A, ns), "MatSetNullSpace");
      ck(VecDuplicate(b, &b0), "VecDuplicate");
      ck(VecCopy(b, b0), "VecCopy");
    }
    auto release = [&] {
      if (ksp) KSPDestroy(&ksp);
      ksp = nullptr;
      pc = nullptr;
    };
    auto setup = [&] {
      ck(KSPCreate(PETSC_COMM_WORLD, &ksp), "KSPCreate");
      ck(KSPSetOperators(ksp, A, A), "KSPSetOperators");
      ck(KSPSetFromOptions(ksp), "KSPSetFromOptions");  // ksp_rtol: the deck's, else the campaign tol (sma/deck.py)
      if (!split.empty()) {
        PC pc0;
        PetscBool is_fs = PETSC_FALSE;
        ck(KSPGetPC(ksp, &pc0), "KSPGetPC");
        PetscObjectTypeCompare((PetscObject)pc0, PCFIELDSPLIT, &is_fs);
        if (!is_fs) throw std::runtime_error("deck has split: but pc_type is not fieldsplit");
        for (const Block& bl : split) {
          IS is;
          ck(ISCreateStride(PETSC_COMM_WORLD, (PetscInt)(bl.end - bl.start), (PetscInt)bl.start, 1, &is), "ISCreateStride");
          ck(PCFieldSplitSetIS(pc0, bl.name.c_str(), is), "PCFieldSplitSetIS");
          ISDestroy(&is);
        }
      }
      ck(VecSet(x, 0.0), "VecSet");
      gpu::sync();
      double t0 = now();
      ck(KSPSetUp(ksp), "KSPSetUp");
      ck(KSPGetPC(ksp, &pc), "KSPGetPC");
      ck(PCSetUp(pc), "PCSetUp");
      // sub-solvers of block PCs (fieldsplit, bjacobi, asm) are set up here, else lazily in the first KSPSolve
      ck(KSPSetUpOnBlocks(ksp), "KSPSetUpOnBlocks");
      // PCMG / GAMG set up their level smoothers (Chebyshev eigenvalue estimates, Jacobi diagonals, ...) lazily,
      // at the first application of the preconditioner: that work lands in the first timed solve, and the
      // common timing contract charges it to the setup (t_setup_eff, sma_common.hpp fill_result), as for the
      // other libraries. Nothing is applied here.
      gpu::sync();
      return now() - t0;
    };
    std::vector<PetscReal> hist(RESIDUAL_HISTORY_MAX);
    auto solve = [&](int i) {
      ck(VecSet(x, 0.0), "VecSet");
      // warm-up solve (untimed): record the residual history of the monitored norm
      if (i < 0) ck(KSPSetResidualHistory(ksp, hist.data(), (PetscCount)hist.size(), PETSC_TRUE), "KSPSetResidualHistory");
      gpu::sync();
      double t0 = now();
      if (nullspace) {
        ck(VecCopy(b0, b), "VecCopy");
        ck(MatNullSpaceRemove(ns, b), "MatNullSpaceRemove");
      }
      ck(KSPSolve(ksp, b, x), "KSPSolve");
      gpu::sync();
      double tv = now() - t0;
      if (i < 0) {
        const PetscReal* a = nullptr;
        PetscInt na = 0;
        if (KSPGetResidualHistory(ksp, &a, &na) == 0 && na > 0 && a[0] > 0) {
          st.residual_history.assign(a, a + na);
          for (double& v : st.residual_history) v /= a[0];
          KSPNormType nt;
          KSPGetNormType(ksp, &nt);
          st.residual_history_norm = KSPNormTypes[nt];
        }
        return tv;
      }
      PetscInt it;
      KSPGetIterationNumber(ksp, &it);
      st.iters_all.push_back((int)it);
      KSPConvergedReason reason;
      KSPGetConvergedReason(ksp, &reason);
      st.lib_converged = reason > 0;
      reason_str = KSPConvergedReasons[reason];
      const PetscScalar* px;
      ck(VecGetArrayRead(x, &px), "VecGetArrayRead");
      std::vector<double> hx(px, px + n);
      ck(VecRestoreArrayRead(x, &px), "VecRestoreArrayRead");
      st.relres_true.push_back(true_relres(hA, hx, hbv));
      if (first) {
        first = false;
        KSPType kt;
        PCType pt;
        KSPGetType(ksp, &kt);
        PCGetType(pc, &pt);
        ksp_type = kt;
        pc_type = pt;
        mg_info(pc, st.levels, st.level_rows, st.level_nnz, st.grid_complexity, st.op_complexity);
        if (!split.empty()) {  // per-split sub-preconditioner hierarchies
          PetscInt nsub = 0;
          KSP* sub = nullptr;
          if (PCFieldSplitGetSubKSP(pc, &nsub, &sub) == 0) {
            for (PetscInt i = 0; i < nsub && i < (PetscInt)split.size(); ++i) {
              BlockStats bs;
              bs.name = split[i].name;
              bs.start = split[i].start;
              bs.end = split[i].end;
              PC spc;
              PCType spt;
              KSPGetPC(sub[i], &spc);
              PCGetType(spc, &spt);
              bs.precond = spt;
              mg_info(spc, bs.levels, bs.level_rows, bs.level_nnz, bs.grid_complexity, bs.op_complexity);
              st.blocks.push_back(bs);
            }
            PetscFree(sub);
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
    if (log_view) {
      fflush(stdout);
      PetscLogView(PETSC_VIEWER_STDOUT_WORLD);
      fflush(stdout);
    }

    // Options given but never queried: typos or options that do not apply (reported to the agent).
    PetscInt nleft;
    char** names;
    char** values;
    std::string unused;
    if (PetscOptionsLeftGet(nullptr, &nleft, &names, &values) == 0) {
      for (PetscInt i = 0; i < nleft; ++i) unused += (unused.empty() ? "-" : " -") + std::string(names[i]);
      PetscOptionsLeftRestore(nullptr, &nleft, &names, &values);
    }
    VecDestroy(&x);
    VecDestroy(&b);
    if (nullspace) {
      MatSetNullSpace(A, nullptr);
      MatNullSpaceDestroy(&ns);
      VecDestroy(&b0);
    }
    if (own_mat) MatDestroy(&A);
    ck(PetscOptionsClear(nullptr), "PetscOptionsClear");

    char ver[256];
    PetscGetVersion(ver, sizeof ver);
    Json j;
    fill_result(j, rq, "petsc", ver, st, tol);
    j.str("ksp_type", ksp_type).str("pc_type", pc_type).str("mat_type", mat_type);
    j.str("converged_reason", reason_str).str("unused_options", unused);
    if (log_view) j.boolean("driver_restart", true);  // logging stays on in this process: start fresh
    return j;
  }
};

// ------------------------------------------------------------------ parameter catalogue
// --catalog DIR: for each scenario (every registered KSP type; every registered PC type under
// richardson; GAMG variants with level smoothers), run KSPSetFromOptions + KSPSetUp with -help on a
// small 2D Laplacian and capture PETSc's help text into DIR/petsc_help.txt. Each scenario has its
// own options prefix "sN_" (PETSc prints a help block only once per title + prefix).
// sma/catalog.py parses the text into petsc.json.
std::string g_help;
PetscErrorCode capture_help(MPI_Comm, const char fmt[], ...) {
  va_list ap;
  va_start(ap, fmt);
  char buf[16384];
  vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  g_help += buf;
  return PETSC_SUCCESS;
}

std::vector<std::string> list_names(PetscFunctionList fl) {
  const char** names = nullptr;
  int n = 0;
  PetscFunctionListGet(fl, &names, &n);
  std::vector<std::string> out(names, names + n);
  PetscFree(names);
  return out;
}

int catalog(const std::string& dir) {
  ck(KSPInitializePackage(), "KSPInitializePackage");
  ck(PCInitializePackage(), "PCInitializePackage");
  const PetscInt m = 32, N = m * m;  // 2D 5-point Laplacian, enough rows for >= 2 GAMG levels
  std::vector<PetscInt> I, J;
  std::vector<PetscScalar> V;
  for (PetscInt r = 0; r < N; ++r) {
    PetscInt i = r / m, j = r % m;
    auto add = [&](PetscInt c, double v) { I.push_back(r); J.push_back(c); V.push_back(v); };
    add(r, 4.0);
    if (i > 0) add(r - m, -1.0);
    if (i < m - 1) add(r + m, -1.0);
    if (j > 0) add(r - 1, -1.0);
    if (j < m - 1) add(r + 1, -1.0);
  }
  Mat A;
  ck(MatCreate(PETSC_COMM_WORLD, &A), "MatCreate");
  ck(MatSetSizes(A, N, N, PETSC_DETERMINE, PETSC_DETERMINE), "MatSetSizes");
  ck(MatSetType(A, MATAIJKOKKOS), "MatSetType");
  ck(MatSetPreallocationCOO(A, (PetscCount)I.size(), I.data(), J.data()), "MatSetPreallocationCOO");
  ck(MatSetValuesCOO(A, V.data(), INSERT_VALUES), "MatSetValuesCOO");
  ck(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY), "MatAssemblyBegin");
  ck(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY), "MatAssemblyEnd");

  std::vector<std::string> scen;
  for (auto& k : list_names(KSPList)) scen.push_back("-ksp_type " + k + " -pc_type jacobi");
  for (auto& p : list_names(PCList)) scen.push_back("-ksp_type richardson -pc_type " + p);
  for (std::string g : {"agg", "classical"})
    for (std::string lk : {"chebyshev", "richardson", "cg"})
      for (std::string lp : {"jacobi", "pbjacobi", "sor", "bjacobi"})
        scen.push_back("-ksp_type cg -pc_type gamg -pc_gamg_type " + g + " -mg_levels_ksp_type " + lk +
                       " -mg_levels_pc_type " + lp);
  // fieldsplit (2 contiguous blocks named b0, b1; the IS are set below), every composition type
  const size_t first_fs = scen.size();
  for (std::string t : {"additive", "multiplicative", "symmetric_multiplicative", "schur"})
    scen.push_back("-ksp_type gmres -pc_type fieldsplit -pc_fieldsplit_type " + t +
                   " -fieldsplit_b0_ksp_type preonly -fieldsplit_b0_pc_type gamg"
                   " -fieldsplit_b1_ksp_type preonly -fieldsplit_b1_pc_type jacobi");
  scen.push_back("-ksp_type cg -pc_type fieldsplit -pc_fieldsplit_type additive"
                 " -fieldsplit_b0_ksp_type preonly -fieldsplit_b0_pc_type hypre"
                 " -fieldsplit_b1_ksp_type preonly -fieldsplit_b1_pc_type gamg");

  PetscHelpPrintf = capture_help;
  std::ofstream out(dir + "/petsc_help.txt");
  int ok = 0;
  for (size_t i = 0; i < scen.size(); ++i) {
    std::string pre = "s" + std::to_string(i) + "_";
    std::string opts = "-help";  // prefix every scenario option
    std::istringstream ss(scen[i]);
    std::string tok;
    while (ss >> tok) opts += " " + (tok[0] == '-' ? "-" + pre + tok.substr(1) : tok);
    g_help.clear();
    std::string err;
    KSP ksp = nullptr;
    try {
      ck(PetscOptionsClear(nullptr), "PetscOptionsClear");
      ck(PetscOptionsInsertString(nullptr, opts.c_str()), "PetscOptionsInsertString");
      ck(KSPCreate(PETSC_COMM_WORLD, &ksp), "KSPCreate");
      ck(KSPSetOptionsPrefix(ksp, pre.c_str()), "KSPSetOptionsPrefix");
      ck(KSPSetOperators(ksp, A, A), "KSPSetOperators");
      ck(KSPSetFromOptions(ksp), "KSPSetFromOptions");
      if (i >= first_fs) {
        PC pc;
        ck(KSPGetPC(ksp, &pc), "KSPGetPC");
        for (int b = 0; b < 2; ++b) {
          IS is;
          ck(ISCreateStride(PETSC_COMM_WORLD, N / 2, b * (N / 2), 1, &is), "ISCreateStride");
          ck(PCFieldSplitSetIS(pc, ("b" + std::to_string(b)).c_str(), is), "PCFieldSplitSetIS");
          ISDestroy(&is);
        }
      }
      ck(KSPSetUp(ksp), "KSPSetUp");
      ++ok;
    } catch (std::exception& e) {
      err = e.what();
    }
    if (ksp) KSPDestroy(&ksp);
    out << "### SCENARIO " << pre << " " << scen[i] << "\n";
    if (!err.empty()) out << "### ERROR " << err << "\n";
    out << g_help << "\n";
  }
  ck(PetscOptionsClear(nullptr), "PetscOptionsClear");
  MatDestroy(&A);
  fprintf(stderr, "petsc catalogue: %d/%zu scenarios set up\n", ok, scen.size());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  // No PETSc options on the command line: each request brings its own.
  int pargc = 1;
  if (PetscInitialize(&pargc, &argv, nullptr, nullptr)) return 1;
  int rc;
  if (argc == 3 && std::string(argv[1]) == "--catalog") {
    rc = catalog(argv[2]);
    PetscFinalize();
    return rc;
  }
  {
    PetscDriver d;
    rc = serve(d, argc, argv);
    for (auto& kv : d.mats) MatDestroy(&kv.second);
  }
  PetscFinalize();
  return rc;
}
