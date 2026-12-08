// MueLu + Belos bench server on Tpetra (Kokkos device node; Epetra is deprecated and not used).
// Request keys: solver (Belos name), prec_side (left | right), belos_xml, muelu_xml, split (sma/deck.py:
// CG-family solvers get MueLu as LEFT preconditioner, the others RIGHT, so that GMRES and BiCGStab
// monitor the unpreconditioned residual).
// MueLu "half precision" (true): handled HERE, not by MueLu. Upstream it is implemented only in the
// Stratimikos adapter (Thyra_MueLuPreconditionerFactory_def.hpp), which CreateTpetraPreconditioner
// does not use (it accepts the key and ignores it). The driver does what that adapter does: float
// copy of A, MueLu hierarchy in float, applied inside the double-precision Krylov (HalfPrecOp).
// Split (request key "split", deck split:): Teko block preconditioner built from the Stratimikos-style
// ParameterList in muelu_xml ("Inverse Type" + "Inverse Factory Library"; inverses of Type MueLu use the
// MueLu Stratimikos adapter, which also implements "half precision"), on a Teko BlockedTpetraOperator
// made of the contiguous row blocks; applied as a monolithic Tpetra operator inside the same Belos solve.
// Native Belos-Tpetra solvers ("TPETRA CG SINGLE REDUCE", ...: BelosTpetra::Impl::SolverManagerBase) do not
// implement reset() but read X and B from the LinearProblem at every solve(): for them the driver calls
// setProblem() again instead of reset(Belos::Problem).
// Timers: with the deck's MueLu "verbosity" medium (MueLu Timings0: totals) or high / extreme (+ per level),
// the Teuchos TimeMonitor summary of the request (setup, warm-up and every timed solve; zeroed at its
// start) is printed into lib.log. Host timers without fences: asynchronous GPU work can be charged to a
// later timer.
#include <BelosLinearProblem.hpp>
#include <BelosSolverFactory.hpp>
#include <BelosTpetraAdapter.hpp>
#include <Belos_Tpetra_SolverManagerBase.hpp>
#include <Teuchos_TimeMonitor.hpp>
#include <Amesos2.hpp>
#include <Ifpack2_Parameters.hpp>
#include <MueLu_CreateTpetraPreconditioner.hpp>
#include <MueLu_MasterList.hpp>
#include <MueLu_Hierarchy.hpp>
#include <MueLu_Level.hpp>
#include <MueLu_TpetraOperator.hpp>
#include <Xpetra_Matrix.hpp>
#include <Teuchos_XMLParameterListHelpers.hpp>
#include <Tpetra_Core.hpp>
#include <Tpetra_CrsMatrix.hpp>
#include <Tpetra_MultiVector.hpp>
#include <Trilinos_version.h>
#include <Stratimikos_DefaultLinearSolverBuilder.hpp>
#include <Stratimikos_MueLuHelpers.hpp>
#include <Teko_BlockedTpetraOperator.hpp>
#include <Teko_InverseLibrary.hpp>
#include <Teko_PreconditionerFactory.hpp>
#include <Teko_TpetraInverseFactoryOperator.hpp>

#include <algorithm>

#include "sma_common.hpp"

using namespace sma;

namespace {

using SC = double;
using map_t = Tpetra::Map<>;
using LO = map_t::local_ordinal_type;
using GO = map_t::global_ordinal_type;
using NO = map_t::node_type;
using crs_t = Tpetra::CrsMatrix<SC, LO, GO, NO>;
using mv_t = Tpetra::MultiVector<SC, LO, GO, NO>;
using op_t = Tpetra::Operator<SC, LO, GO, NO>;
using SCf = float;
using mvf_t = Tpetra::MultiVector<SCf, LO, GO, NO>;
using opf_t = Tpetra::Operator<SCf, LO, GO, NO>;

// Double-precision view of a float preconditioner: X (double) -> float, apply, -> Y (double).
class HalfPrecOp : public op_t {
 public:
  explicit HalfPrecOp(Teuchos::RCP<opf_t> p) : P_(p) {}
  Teuchos::RCP<const map_t> getDomainMap() const override { return P_->getDomainMap(); }
  Teuchos::RCP<const map_t> getRangeMap() const override { return P_->getRangeMap(); }
  bool hasTransposeApply() const override { return false; }
  void apply(const mv_t& X, mv_t& Y, Teuchos::ETransp mode = Teuchos::NO_TRANS, SC alpha = 1.0,
             SC beta = 0.0) const override {
    if (mode != Teuchos::NO_TRANS) throw std::runtime_error("half precision preconditioner: no transpose apply");
    const size_t nv = X.getNumVectors();
    if (Xf_.is_null() || Xf_->getNumVectors() != nv) {
      Xf_ = Teuchos::rcp(new mvf_t(P_->getDomainMap(), nv));
      Yf_ = Teuchos::rcp(new mvf_t(P_->getRangeMap(), nv));
      T_ = Teuchos::null;
    }
    Tpetra::deep_copy(*Xf_, X);
    P_->apply(*Xf_, *Yf_);
    if (alpha == 1.0 && beta == 0.0) {
      Tpetra::deep_copy(Y, *Yf_);
      return;
    }
    if (T_.is_null()) T_ = Teuchos::rcp(new mv_t(Y.getMap(), nv));
    Tpetra::deep_copy(*T_, *Yf_);
    Y.update(alpha, *T_, beta);  // beta == 0: Y is not read
  }

 private:
  Teuchos::RCP<opf_t> P_;
  mutable Teuchos::RCP<mvf_t> Xf_, Yf_;
  mutable Teuchos::RCP<mv_t> T_;
};

struct MueLuDriver {
  Teuchos::RCP<const Teuchos::Comm<int>> comm = Tpetra::getDefaultComm();
  Teuchos::RCP<crs_t> A;
  Teuchos::RCP<mv_t> X, B;

  void load(const Csr& h, const std::vector<double>& hb) {
    if (h.nrows > INT32_MAX) throw std::runtime_error("too many rows for LO=int");
    auto map = Teuchos::rcp(new map_t((Tpetra::global_size_t)h.nrows, 0, comm));
    using graph_t = crs_t::local_graph_device_type;
    typename graph_t::row_map_type::non_const_type rowptr("rowptr", h.nrows + 1);
    typename graph_t::entries_type::non_const_type colind("colind", h.nnz);
    typename crs_t::local_matrix_device_type::values_type::non_const_type values("values", h.nnz);
    auto hr = Kokkos::create_mirror_view(rowptr);
    auto hc = Kokkos::create_mirror_view(colind);
    auto hv = Kokkos::create_mirror_view(values);
    for (int64_t i = 0; i <= h.nrows; ++i) hr(i) = (size_t)h.rowptr[i];
    for (int64_t k = 0; k < h.nnz; ++k) { hc(k) = (LO)h.colind[k]; hv(k) = h.values[k]; }
    Kokkos::deep_copy(rowptr, hr);
    Kokkos::deep_copy(colind, hc);
    Kokkos::deep_copy(values, hv);
    // 1 rank: column map == row map, local column ids == global ids.
    A = Teuchos::rcp(new crs_t(map, map, rowptr, colind, values));
    A->expertStaticFillComplete(map, map);
    X = Teuchos::rcp(new mv_t(map, 1));
    B = Teuchos::rcp(new mv_t(map, 1));
    {
      auto bv = B->getLocalViewHost(Tpetra::Access::OverwriteAll);
      for (int64_t i = 0; i < h.nrows; ++i) bv(i, 0) = hb[i];
    }
    Kokkos::fence();
  }

  // Operator / grid complexity from the level matrices. (Hierarchy::GetOperatorComplexity returns 0
  // when coarse operators have no global constants computed, which happens in normal runs.)
  template <class S>
  static void complexities(MueLu::Hierarchy<S, LO, GO, NO>& h, RunStats& st) {
    using xmat_t = Xpetra::Matrix<S, LO, GO, NO>;
    double nnz = 0, nnz0 = 0, rows = 0, rows0 = 0;
    int L = h.GetNumLevels();
    for (int l = 0; l < L; ++l) {
      auto lvl = h.GetLevel(l);
      if (!lvl->IsAvailable("A")) break;
      auto A = Teuchos::rcp_dynamic_cast<xmat_t>(lvl->template Get<Teuchos::RCP<Xpetra::Operator<S, LO, GO, NO>>>("A"));
      if (A.is_null()) break;
      double z = (double)A->getLocalNumEntries(), r = (double)A->getLocalNumRows();  // 1 rank in v1
      if (l == 0) { nnz0 = z; rows0 = r; }
      nnz += z; rows += r;
      st.level_rows.push_back(r); st.level_nnz.push_back(z);
    }
    st.levels = L;
    st.op_complexity = nnz0 > 0 ? nnz / nnz0 : NAN;
    st.grid_complexity = rows0 > 0 ? rows / rows0 : NAN;
  }

  std::vector<double> x_host() {
    auto xv = X->getLocalViewHost(Tpetra::Access::ReadOnly);
    std::vector<double> hx(xv.extent(0));
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = xv(i, 0);
    return hx;
  }

  Json run(const Request& rq, const Csr& hA, const std::vector<double>& hb) {
    double tol = std::stod(rq.need("tol"));
    std::string solver_name = rq.need("solver");
    auto belos_params = Teuchos::getParametersFromXmlFile(rq.need("belos_xml"));
    auto muelu_xml = rq.need("muelu_xml");
    std::string side = rq.need("prec_side");
    std::vector<Block> split = read_split(rq, hA.nrows);

    RunStats st;
    Measure m(rq);
    MemSampler mem(std::stol(rq.get("mem_sample_us", "1000")));
    mem.start();
    st.mem_baseline = mem.baseline();
    Belos::SolverFactory<SC, mv_t, op_t> factory;
    Teuchos::RCP<MueLu::TpetraOperator<SC, LO, GO, NO>> prec;   // double hierarchy
    Teuchos::RCP<MueLu::TpetraOperator<SCf, LO, GO, NO>> precf;  // float hierarchy ("half precision")
    Teuchos::RCP<op_t> precOp;                                   // what Belos applies
    bool half = false;
    Teuchos::RCP<Belos::SolverManager<SC, mv_t, op_t>> solver;
    Teuchos::RCP<Belos::LinearProblem<SC, mv_t, op_t>> problem;
    bool first = true;
    bool native = false;  // BelosTpetra::Impl::SolverManagerBase (no reset())
    std::string verbosity;
    {
      auto top = Teuchos::getParametersFromXmlFile(muelu_xml);
      if (top->isType<std::string>("verbosity")) verbosity = top->get<std::string>("verbosity");
    }
    const bool timers = verbosity == "medium" || verbosity == "high" || verbosity == "extreme";
    Teuchos::TimeMonitor::zeroOutTimers();
    auto release = [&] {
      solver = Teuchos::null;
      problem = Teuchos::null;
      precOp = Teuchos::null;
      prec = Teuchos::null;
      precf = Teuchos::null;
      Kokkos::fence();
    };
    auto setup = [&] {
      // Fresh copy each time: MueLu may annotate/modify the parameter list it is given.
      auto muelu_params = Teuchos::getParametersFromXmlFile(muelu_xml);
      half = !split.empty() ? false
                            : muelu_params->isParameter("half precision") && muelu_params->get<bool>("half precision");
      if (split.empty() && muelu_params->isParameter("half precision")) muelu_params->remove("half precision");
      X->putScalar(0.0);
      Kokkos::fence();
      double t0 = now();
      if (!split.empty()) {  // Teko on the contiguous blocks (block maps and sub-matrices: part of the setup)
        std::vector<std::vector<GO>> vars(split.size());
        for (size_t b = 0; b < split.size(); ++b)
          for (int64_t g = split[b].start; g < split[b].end; ++g) vars[b].push_back((GO)g);
        Teuchos::RCP<const op_t> Ac = A;
        auto blockedA = Teuchos::rcp(new Teko::TpetraHelpers::BlockedTpetraOperator(vars, Ac));
        auto builder = Teuchos::rcp(new Stratimikos::DefaultLinearSolverBuilder);
        if (!builder->getValidParameters()->sublist("Preconditioner Types").isParameter("MueLu"))
          Stratimikos::enableMueLu<SC, LO, GO, NO>(*builder);
        if (!muelu_params->isParameter("Inverse Type") || !muelu_params->isSublist("Inverse Factory Library"))
          throw std::runtime_error("block deck: precond_params needs \"Inverse Type\" and \"Inverse Factory Library\"");
        auto lib = Teko::InverseLibrary::buildFromParameterList(muelu_params->sublist("Inverse Factory Library"), builder);
        auto inv = lib->getInverseFactory(muelu_params->get<std::string>("Inverse Type"));
        if (inv.is_null()) throw std::runtime_error("Teko: unknown \"Inverse Type\"");
        auto teko = Teuchos::rcp(new Teko::TpetraHelpers::InverseFactoryOperator(inv));
        teko->buildInverseOperator(Teuchos::rcp_implicit_cast<const op_t>(blockedA));
        precOp = teko;
      } else if (half) {  // the float copy of A is part of the setup (as in the Stratimikos adapter)
        Teuchos::RCP<opf_t> Af = A->convert<SCf>();
        precf = MueLu::CreateTpetraPreconditioner(Af, *muelu_params);
        precOp = Teuchos::rcp(new HalfPrecOp(precf));
      } else {
        Teuchos::RCP<op_t> Aop = A;
        prec = MueLu::CreateTpetraPreconditioner(Aop, *muelu_params);
        precOp = prec;
      }
      Kokkos::fence();
      double ts = now() - t0;
      // Belos objects are built outside the timers (no numerical work).
      auto params = Teuchos::rcp(new Teuchos::ParameterList(*belos_params));
      solver = factory.create(solver_name, params);
      native = !Teuchos::rcp_dynamic_cast<BelosTpetra::Impl::SolverManagerBase<SC, mv_t, op_t>>(solver).is_null();
      problem = Teuchos::rcp(new Belos::LinearProblem<SC, mv_t, op_t>(A, X, B));
      if (side == "left") problem->setLeftPrec(precOp);
      else problem->setRightPrec(precOp);
      // The problem is set (r0, first preconditioner application) in the timed solve, not here.
      solver->setProblem(problem);
      return ts;
    };
    auto solve = [&](int i) {
      X->putScalar(0.0);
      auto os = Teuchos::rcp(new std::ostringstream);
      if (i < 0) {  // warm-up (untimed; its solver is released after): status test output for the residual history
        auto p = Teuchos::rcp(new Teuchos::ParameterList(*belos_params));
        p->set("Verbosity", (int)(Belos::Errors + Belos::Warnings + Belos::StatusTestDetails));
        p->set("Output Frequency", 1);
        // also "Output Style": only then is the status-test output rebuilt (the one built with the solver prints
        // the Passed state only, i.e. just the last iteration)
        p->set("Output Style", (int)Belos::General);
        p->set("Output Stream", Teuchos::rcp_static_cast<std::ostream>(os));
        solver->setParameters(p);
      }
      Kokkos::fence();
      // Timed window (sma_common.hpp, measure()): from (b, x0 = 0) to x. Belos keeps the problem; after
      // resetting X, LinearProblem::setProblem() recomputes the initial residual (and, with a left
      // preconditioner, applies it once): solve work, timed like hypre's and PETSc's Solve, which compute r0
      // inside. reset(Belos::Problem) calls it (every Belos SolMgr); native solvers have no reset().
      double t0 = now();
      if (native) {
        if (!problem->setProblem()) throw std::runtime_error("Belos setProblem failed");
        solver->setProblem(problem);
      } else {
        solver->reset(Belos::Problem);
      }
      Belos::ReturnType ret = solver->solve();
      Kokkos::fence();
      double tv = now() - t0;
      if (i < 0) {
        std::string out = os->str();
        fwrite(out.data(), 1, out.size(), stdout);  // into lib.log too
        fflush(stdout);
        st.residual_history = parse_belos_history(out);
        st.residual_history_norm = "Belos convergence test (residual scaled as the test does)";
        return tv;
      }
      st.iters_all.push_back(solver->getNumIters());
      st.lib_converged = ret == Belos::Converged;
      st.relres_true.push_back(true_relres(hA, x_host(), hb));
      if (first) {
        if (!split.empty()) {  // Teko owns the per-block hierarchies: only the blocks are reported
          for (const Block& bl : split) {
            BlockStats bs;
            bs.name = bl.name;
            bs.start = bl.start;
            bs.end = bl.end;
            bs.precond = "Teko";
            st.blocks.push_back(bs);
          }
        } else if (half) complexities(*precf->GetHierarchy(), st);
        else complexities(*prec->GetHierarchy(), st);
        first = false;
      }
      return tv;
    };
    try {
      measure(m, st, setup, solve, release);
    } catch (std::exception& e) {
      st.error = e.what();
    }
    if (timers) {
      std::ostringstream os;
      os << "\n=== Teuchos TimeMonitor summary (MueLu verbosity " << verbosity << "): setup, warm-up and timed "
         << "solves of this request; host timers without fences (GPU work may be charged to a later timer)\n";
      Teuchos::TimeMonitor::summarize(os);
      std::string out = os.str();
      fwrite(out.data(), 1, out.size(), stdout);  // into lib.log
      fflush(stdout);
    }
    mem.stop();
    st.mem_peak = mem.peak();
    Json j;
    fill_result(j, rq, "muelu", TRILINOS_VERSION_STRING, st, tol);
    j.str("solver", solver_name).str("prec_side", side).boolean("half_precision", half);
    return j;
  }
};

// ------------------------------------------------------------------ parameter catalogue
// --catalog DIR: the libraries' own lists of valid parameters, with defaults and doc strings:
//   muelu_master.xml  MueLu::MasterList (every MueLu parameter and its default)
//   ifpack2.xml       Ifpack2::getValidParameters (smoother parameters, "smoother: params")
//   belos_<i>.xml     getValidParameters() of every registered Belos solver (names in belos.txt)
//   amesos2.txt       coarse direct solvers: name and whether this build provides it
//   teko.txt          "type <name>": Teko block preconditioners; "inverse <name>": inverse types of an
//                     inverse library built from Stratimikos with MueLu enabled (as for a split deck)
// sma/catalog.py turns them into muelu.json.
int catalog(const std::string& dir) {
  Teuchos::writeParameterListToXmlFile(*MueLu::MasterList::List(), dir + "/muelu_master.xml");
  Teuchos::ParameterList ifp;
  Ifpack2::getValidParameters(ifp);
  Teuchos::writeParameterListToXmlFile(ifp, dir + "/ifpack2.xml");
  Belos::SolverFactory<SC, mv_t, op_t> factory;
  std::ofstream names(dir + "/belos.txt");
  int i = 0;
  // supportedSolverNames() omits the native Belos-Tpetra solvers (packages/belos/tpetra/src/solvers), which
  // create() accepts: probe them too.
  std::vector<std::string> solvers;
  for (auto& n : factory.supportedSolverNames()) solvers.push_back(n);
  for (const char* n : {"TPETRA CG", "TPETRA CG PIPELINE", "TPETRA CG SINGLE REDUCE", "TPETRA GMRES",
                        "TPETRA GMRES PIPELINE", "TPETRA GMRES SINGLE REDUCE", "TPETRA GMRES S-STEP", "TPETRA GMRES(S)"})
    if (std::find(solvers.begin(), solvers.end(), n) == solvers.end()) solvers.push_back(n);
  for (auto& n : solvers) {
    try {
      auto solver = factory.create(n, Teuchos::parameterList());
      Teuchos::writeParameterListToXmlFile(*solver->getValidParameters(), dir + "/belos_" + std::to_string(i) + ".xml");
      names << i << " " << n << "\n";
    } catch (std::exception& e) {
      std::string msg = e.what();
      for (char& c : msg)
        if (c == '\n') c = ' ';
      names << "- " << n << " ERROR " << msg << "\n";
    }
    ++i;
  }
  std::ofstream am(dir + "/amesos2.txt");
  for (const char* n : {"KLU2", "Basker", "ShyLU_Basker", "Tacho", "cuSOLVER", "SuperLU", "SuperLUMT", "SuperLUDist",
                        "Umfpack", "Cholmod", "MUMPS", "PardisoMKL", "Lapack", "STRUMPACK", "CSS_MKL"})
    am << n << " " << (Amesos2::query(n) ? 1 : 0) << "\n";
  std::ofstream tk(dir + "/teko.txt");
  std::vector<std::string> types;
  Teko::PreconditionerFactory::getPreconditionerFactoryNames(types);
  for (auto& n : types) tk << "type " << n << "\n";
  auto builder = Teuchos::rcp(new Stratimikos::DefaultLinearSolverBuilder);
  Stratimikos::enableMueLu<SC, LO, GO, NO>(*builder);
  std::ostringstream inv;
  Teko::InverseLibrary::buildFromStratimikos(*builder)->PrintAvailableInverses(inv);
  std::istringstream lines(inv.str());
  for (std::string l; std::getline(lines, l);)  // one 'name = "<inverse>"' line per inverse, then its parameters
    if (l.rfind("name = \"", 0) == 0) tk << "inverse " << l.substr(8, l.size() - 9) << "\n";
  fprintf(stderr, "muelu catalogue written to %s\n", dir.c_str());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Tpetra::ScopeGuard scope(&argc, &argv);
  if (argc == 3 && std::string(argv[1]) == "--catalog") return catalog(argv[2]);
  MueLuDriver d;
  int rc = serve(d, argc, argv);
  d.A = Teuchos::null; d.X = Teuchos::null; d.B = Teuchos::null;
  return rc;
}
