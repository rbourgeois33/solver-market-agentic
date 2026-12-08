// Shared pieces of the SMA bench drivers (header-only).
//
// Server protocol (driven by the Python dispatcher, sma/worker):
//   driver --system DIR       loads DIR/A.csr and DIR/b.vec ONCE, uploads to the GPU,
//                             prints "READY <load json>" on stdout
//   stdin : one request file path per line ("QUIT" to exit)
//   stdout: "DONE <result json path>" after each request
// Request file: "key value" lines (value = rest of the line):
//   id, out (result json path), tol (true relative residual target), timeout (seconds, for the dispatcher),
//   warmup (untimed setup + solve first), setup_repeats S, solve_repeats N (see measure()), mem_sample_us,
//   split (file of 'split <name> <start> <end>' lines), plus library-specific keys (config, solver,
//   prec_side, belos_xml, muelu_xml).
#pragma once

#include "sma_gpu.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <regex>
#include <thread>
#include <vector>

#include <unistd.h>

namespace sma {

// ------------------------------------------------------------------ binary CSR / vector
struct Csr {
  int64_t nrows = 0, ncols = 0, nnz = 0;
  std::vector<int64_t> rowptr;
  std::vector<int64_t> colind;  // widened to 64-bit on read; drivers narrow as needed
  std::vector<double> values;
};

inline void read_at(FILE* f, uint64_t off, void* dst, size_t bytes, const std::string& path) {
  if (fseeko(f, (off_t)off, SEEK_SET) != 0 || fread(dst, 1, bytes, f) != bytes)
    throw std::runtime_error("short read in " + path);
}

inline Csr read_csr(const std::string& path) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open " + path);
  unsigned char h[128];
  read_at(f, 0, h, 128, path);
  if (std::memcmp(h, "SMACSR01", 8) != 0) throw std::runtime_error(path + ": bad magic");
  uint32_t version, idx_bytes;
  uint64_t nrows, ncols, nnz, o_r, o_c, o_v;
  std::memcpy(&version, h + 8, 4);
  std::memcpy(&idx_bytes, h + 12, 4);
  std::memcpy(&nrows, h + 16, 8);
  std::memcpy(&ncols, h + 24, 8);
  std::memcpy(&nnz, h + 32, 8);
  std::memcpy(&o_r, h + 40, 8);
  std::memcpy(&o_c, h + 48, 8);
  std::memcpy(&o_v, h + 56, 8);
  if (version != 1) throw std::runtime_error(path + ": unsupported version");
  Csr A;
  A.nrows = (int64_t)nrows; A.ncols = (int64_t)ncols; A.nnz = (int64_t)nnz;
  A.rowptr.resize(nrows + 1);
  A.values.resize(nnz);
  A.colind.resize(nnz);
  read_at(f, o_r, A.rowptr.data(), 8 * (nrows + 1), path);
  if (idx_bytes == 8) {
    read_at(f, o_c, A.colind.data(), 8 * nnz, path);
  } else {
    std::vector<int32_t> c32(nnz);
    read_at(f, o_c, c32.data(), 4 * nnz, path);
    std::copy(c32.begin(), c32.end(), A.colind.begin());
  }
  read_at(f, o_v, A.values.data(), 8 * nnz, path);
  fclose(f);
  return A;
}

inline std::vector<double> read_vec(const std::string& path) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open " + path);
  unsigned char h[128];
  read_at(f, 0, h, 128, path);
  if (std::memcmp(h, "SMAVEC01", 8) != 0) throw std::runtime_error(path + ": bad magic");
  uint64_t n, off;
  std::memcpy(&n, h + 16, 8);
  std::memcpy(&off, h + 24, 8);
  std::vector<double> v(n);
  read_at(f, off, v.data(), 8 * n, path);
  fclose(f);
  return v;
}

// ------------------------------------------------------------------ timing
inline double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline double median(std::vector<double> v) {
  if (v.empty()) return NAN;
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// ------------------------------------------------------------------ GPU memory sampler
// Polls the device free/total memory every period_us (request key mem_sample_us, default 1000; 0 = no
// polling, only the values at start and stop) on a background thread: peak device memory in use (all
// processes on this GPU; the dispatcher runs one benchmark at a time).
class MemSampler {
 public:
  explicit MemSampler(long period_us = 1000) : period_us_(period_us) { baseline_ = used(); }
  static size_t used() {
    size_t free_b = 0, total_b = 0;
    gpu::mem_info(&free_b, &total_b);
    return total_b - free_b;
  }
  static size_t total() {
    size_t free_b = 0, total_b = 0;
    gpu::mem_info(&free_b, &total_b);
    return total_b;
  }
  void start() {
    baseline_ = used();
    peak_ = baseline_;
    if (period_us_ <= 0) return;
    run_ = true;
    th_ = std::thread([this] {
      while (run_) {
        size_t u = used();
        size_t p = peak_.load();
        while (u > p && !peak_.compare_exchange_weak(p, u)) {}
        std::this_thread::sleep_for(std::chrono::microseconds(period_us_));
      }
    });
  }
  void stop() {
    run_ = false;
    if (th_.joinable()) th_.join();
    size_t u = used();
    if (u > peak_) peak_ = u;
  }
  size_t baseline() const { return baseline_; }
  size_t peak() const { return peak_; }

 private:
  long period_us_ = 1000;
  std::atomic<bool> run_{false};
  std::atomic<size_t> peak_{0};
  size_t baseline_ = 0;
  std::thread th_;
};

// ------------------------------------------------------------------ true residual (host, independent of libs)
inline double norm2(const std::vector<double>& v) {
  long double s = 0;
  for (double x : v) s += (long double)x * x;
  return std::sqrt((double)s);
}

inline double true_relres(const Csr& A, const std::vector<double>& x, const std::vector<double>& b) {
  long double s = 0;
#pragma omp parallel for reduction(+ : s)
  for (int64_t i = 0; i < A.nrows; ++i) {
    double r = b[i];
    for (int64_t k = A.rowptr[i]; k < A.rowptr[i + 1]; ++k) r -= A.values[k] * x[A.colind[k]];
    s += (long double)r * r;
  }
  double nb = norm2(b);
  return std::sqrt((double)s) / (nb > 0 ? nb : 1.0);
}

// ------------------------------------------------------------------ request / result
struct Request {
  std::map<std::string, std::string> kv;
  std::string get(const std::string& k, const std::string& def = "") const {
    auto it = kv.find(k);
    return it == kv.end() ? def : it->second;
  }
  std::string need(const std::string& k) const {
    auto it = kv.find(k);
    if (it == kv.end()) throw std::runtime_error("request misses key '" + k + "'");
    return it->second;
  }
};

inline Request read_request(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open request " + path);
  Request r;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    auto sp = line.find(' ');
    if (sp == std::string::npos) r.kv[line] = "";
    else r.kv[line.substr(0, sp)] = line.substr(sp + 1);
  }
  return r;
}

// Contiguous row blocks of a split (deck `split:`): request key "split" = file of
// "split <name> <start> <end>" lines, end excluded, in row order. Empty when the deck has no split.
struct Block {
  std::string name;
  int64_t start = 0, end = 0;
};

inline std::vector<Block> read_split(const Request& rq, int64_t nrows) {
  std::vector<Block> out;
  std::string f = rq.get("split");
  if (f.empty()) return out;
  std::ifstream in(f);
  if (!in) throw std::runtime_error("cannot open split file " + f);
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream ss(line);
    std::string tag;
    Block b;
    ss >> tag >> b.name >> b.start >> b.end;
    if (tag != "split" || b.name.empty()) throw std::runtime_error("bad split line: " + line);
    int64_t prev = out.empty() ? 0 : out.back().end;
    if (b.start != prev || b.end <= b.start) throw std::runtime_error("split blocks must be contiguous, in row order: " + line);
    out.push_back(b);
  }
  if (!out.empty() && out.back().end != nrows)
    throw std::runtime_error("split does not cover all " + std::to_string(nrows) + " rows");
  return out;
}

// Per-block hierarchy information (result.json "blocks": [{name, rows, ...}, ...]).
struct BlockStats {
  std::string name, precond;
  int64_t start = 0, end = 0;
  int levels = -1;
  double op_complexity = NAN, grid_complexity = NAN;
  std::vector<double> level_rows, level_nnz;
};

inline std::string jstr(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') { o += '\\'; o += c; }
    else if (c == '\n') o += "\\n";
    else if ((unsigned char)c < 0x20) o += ' ';
    else o += c;
  }
  return o + "\"";
}

inline std::string jnum(double v) {
  if (!std::isfinite(v)) return "null";
  char b[64];
  snprintf(b, sizeof b, "%.9g", v);
  return b;
}

// Minimal ordered JSON object writer.
class Json {
 public:
  Json& num(const std::string& k, double v) { return raw(k, jnum(v)); }
  Json& integer(const std::string& k, long long v) { return raw(k, std::to_string(v)); }
  Json& str(const std::string& k, const std::string& v) { return raw(k, jstr(v)); }
  Json& boolean(const std::string& k, bool v) { return raw(k, v ? "true" : "false"); }
  Json& vec(const std::string& k, const std::vector<double>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + jnum(v[i]);
    return raw(k, s + "]");
  }
  Json& raw(const std::string& k, const std::string& v) {
    items_.emplace_back(k, v);
    return *this;
  }
  std::string dump() const {
    std::string s = "{\n";
    for (size_t i = 0; i < items_.size(); ++i)
      s += "  " + jstr(items_[i].first) + ": " + items_[i].second + (i + 1 < items_.size() ? ",\n" : "\n");
    return s + "}\n";
  }
  void write(const std::string& path) const {
    std::string tmp = path + ".tmp";
    { std::ofstream o(tmp); o << dump(); }
    std::rename(tmp.c_str(), path.c_str());  // atomic for readers polling the file
  }

 private:
  std::vector<std::pair<std::string, std::string>> items_;
};

inline std::string gpu_name() { return gpu::device_name(); }

// Common result fields filled by every driver.
struct RunStats {
  std::vector<double> t_setup, t_solve;
  std::vector<double> relres_true;
  std::vector<int> iters_all;
  int iters = -1;
  bool lib_converged = false;
  size_t mem_baseline = 0, mem_peak = 0;
  double op_complexity = NAN, grid_complexity = NAN;
  int levels = -1;
  std::vector<double> level_rows, level_nnz;  // per level, finest first (from the first timed solve)
  std::vector<BlockStats> blocks;              // block preconditioners: one entry per block
  // Residual norms of the (untimed) warm-up solve, relative to the first one (||r_0|| = ||b||, x0 = 0):
  // entry k is iteration k (entry 0 = 1). residual_history_norm says which norm the library monitored.
  std::vector<double> residual_history;
  std::string residual_history_norm;
  std::string error;
};

// ------------------------------------------------------------------ residual history helpers
constexpr size_t RESIDUAL_HISTORY_MAX = 1000;  // entries kept in result.json

inline void cap_history(std::vector<double>& h) {
  if (h.size() > RESIDUAL_HISTORY_MAX) h.resize(RESIDUAL_HISTORY_MAX);
}

// Captures what the process writes on fd 1 (C stdio and std::cout) between start() and stop(); stop()
// writes it back to stdout (so it still reaches lib.log) and returns it.
class StdoutCapture {
 public:
  void start() {
    fflush(stdout);
    std::cout.flush();
    tmp_ = tmpfile();
    if (!tmp_) return;
    saved_ = dup(1);
    dup2(fileno(tmp_), 1);
  }
  std::string stop() {
    if (!tmp_) return "";
    fflush(stdout);
    std::cout.flush();
    dup2(saved_, 1);
    close(saved_);
    std::string s;
    rewind(tmp_);
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, tmp_)) > 0) s.append(buf, n);
    fclose(tmp_);
    tmp_ = nullptr;
    fwrite(s.data(), 1, s.size(), stdout);
    fflush(stdout);
    return s;
  }

 private:
  FILE* tmp_ = nullptr;
  int saved_ = -1;
};

// hypre Krylov tables printed with PrintLevel >= 2: "<iter> <norm> <conv.rate> [<norm/||b||>]" per line.
// With the 4th column, it is the relative norm; else the norm is divided by bnorm.
inline std::vector<double> parse_hypre_history(const std::string& text, double bnorm) {
  static const std::regex row(R"(^\s*(\d+)\s+([-+0-9.eE]+|[-+]?nan|[-+]?inf)\s+([-+0-9.eE]+|[-+]?nan|[-+]?inf)(?:\s+([-+0-9.eE]+|[-+]?nan|[-+]?inf))?\s*$)");
  std::vector<double> h{1.0};
  std::istringstream in(text);
  std::string line;
  std::smatch mm;
  while (std::getline(in, line)) {
    if (!std::regex_match(line, mm, row)) continue;
    size_t it = std::stoul(mm[1]);
    double v = mm[4].matched ? std::atof(mm[4].str().c_str()) : std::atof(mm[2].str().c_str()) / (bnorm > 0 ? bnorm : 1);
    if (it == 0) { h[0] = v; continue; }
    if (it != h.size()) continue;  // tables of other solves (e.g. inner) would break the sequence: skip them
    h.push_back(v);
  }
  if (h.size() == 1) h.clear();
  cap_history(h);
  return h;
}

// Belos StatusTestDetails output: one "residual [ 0 ] = <value> > <tol>" line per status check
// (the value is the residual scaled as the convergence test does, relative by default).
inline std::vector<double> parse_belos_history(const std::string& text) {
  static const std::regex row(R"(residual \[ 0 \] = ([-+0-9.eE]+|[-+]?nan|[-+]?inf))");
  std::vector<double> h;
  for (std::sregex_iterator it(text.begin(), text.end(), row), end; it != end; ++it)
    h.push_back(std::atof((*it)[1].str().c_str()));
  cap_history(h);
  return h;
}

inline void fill_result(Json& j, const Request& rq, const std::string& lib, const std::string& lib_version,
                        const RunStats& s, double tol) {
  double rr = s.relres_true.empty() ? NAN : *std::max_element(s.relres_true.begin(), s.relres_true.end());
  bool ok = s.error.empty() && std::isfinite(rr) && rr <= tol;
  j.str("id", rq.get("id")).str("lib", lib).str("lib_version", lib_version).str("gpu", gpu_name());
  j.boolean("converged", ok).boolean("lib_converged", s.lib_converged).integer("iterations", s.iters);
  j.num("true_relres", rr).num("tol", tol);
  auto mn = [](const std::vector<double>& v) { return v.empty() ? NAN : *std::min_element(v.begin(), v.end()); };
  auto mx = [](const std::vector<double>& v) { return v.empty() ? NAN : *std::max_element(v.begin(), v.end()); };
  // Timing contract (docs/design.md): the first timed solve after the (last) setup carries what the library
  // defers to its first application (lazy smoother setup, first-apply allocations): it is reported apart
  // (t_solve_first) and its excess over the steady solves is charged to the setup (t_setup_eff).
  // t_solve_median / min / max are over the steady solves (2..N; all of them when N = 1).
  std::vector<double> steady = s.t_solve.size() > 1 ? std::vector<double>(s.t_solve.begin() + 1, s.t_solve.end())
                                                    : s.t_solve;
  double first = s.t_solve.empty() ? NAN : s.t_solve.front();
  double excess = s.t_solve.size() > 1 ? std::max(0.0, first - median(steady)) : 0.0;
  j.num("t_setup_median", median(s.t_setup)).num("t_solve_median", median(steady));
  j.num("t_solve_first", first).num("t_setup_eff", median(s.t_setup) + excess);
  j.num("t_setup_min", mn(s.t_setup)).num("t_setup_max", mx(s.t_setup));
  j.num("t_solve_min", mn(steady)).num("t_solve_max", mx(steady));
  j.vec("t_setup", s.t_setup).vec("t_solve", s.t_solve);
  std::vector<double> its(s.iters_all.begin(), s.iters_all.end());
  j.vec("iterations_all", its);
  j.integer("gpu_mem_baseline_bytes", (long long)s.mem_baseline);
  j.integer("gpu_mem_peak_bytes", (long long)s.mem_peak);
  j.integer("gpu_mem_peak_delta_bytes", (long long)(s.mem_peak - std::min(s.mem_peak, s.mem_baseline)));
  j.integer("gpu_mem_total_bytes", (long long)MemSampler::total());
  j.num("operator_complexity", s.op_complexity).num("grid_complexity", s.grid_complexity);
  j.integer("levels", s.levels);
  j.vec("level_rows", s.level_rows).vec("level_nnz", s.level_nnz);
  if (!s.residual_history.empty())
    j.vec("residual_history", s.residual_history).str("residual_history_norm", s.residual_history_norm);
  if (!s.blocks.empty()) {
    std::string a = "[";
    for (size_t i = 0; i < s.blocks.size(); ++i) {
      const BlockStats& b = s.blocks[i];
      Json o;
      o.str("name", b.name).raw("rows", "[" + std::to_string(b.start) + "," + std::to_string(b.end) + "]");
      o.str("precond", b.precond).integer("levels", b.levels);
      o.num("operator_complexity", b.op_complexity).num("grid_complexity", b.grid_complexity);
      o.vec("level_rows", b.level_rows).vec("level_nnz", b.level_nnz);
      std::string d = o.dump();
      for (char& c : d) if (c == '\n') c = ' ';
      a += (i ? ", " : "") + d;
    }
    j.raw("blocks", a + "]");
  }
  j.str("error", s.error);
}

// ------------------------------------------------------------------ measurement protocol
// warmup x (setup + solve), untimed; then S timed setups (each a fresh preconditioner; all but
// the last are released), then N timed solves from x0 = 0 reusing the last setup. The matrix is
// never reloaded. The true relative residual is checked after every timed solve.
// Timed windows, the same in every driver (docs/design.md, "Timing contract"):
//   setup: from the operator on the device to a preconditioner/solver ready to apply, device fenced; nothing
//          is applied in it (deferred work shows in the first solve, see fill_result: t_setup_eff).
//   solve: from (b, x0 = 0) to x: the initial residual and every per-solve preparation of the library are
//          inside; only zeroing x is outside. Device fenced at both ends.
//   setup()   -> seconds (device synchronized); builds the preconditioner/solver state
//   solve(i)  -> seconds (device synchronized); i < 0 for warm-up; records iterations / residual
//   release() -> frees what setup() built; must be safe to call when nothing is built (idempotent)
struct Measure {
  int warmup = 5, setups = 1, solves = 10;
  explicit Measure(const Request& rq)
      : warmup(std::stoi(rq.get("warmup", "5"))), setups(std::stoi(rq.get("setup_repeats", "1"))),
        solves(std::stoi(rq.get("solve_repeats", "10"))) {
    if (setups < 1 || solves < 1 || warmup < 0) throw std::runtime_error("bad repeat counts");
  }
};
template <class Setup, class Solve, class Release>
void measure(const Measure& m, RunStats& st, Setup setup, Solve solve, Release release) {
  try {
    for (int w = 0; w < m.warmup; ++w) { setup(); solve(-1); release(); }
    for (int s = 0; s < m.setups; ++s) {
      st.t_setup.push_back(setup());
      if (s + 1 < m.setups) release();
    }
    for (int i = 0; i < m.solves; ++i) st.t_solve.push_back(solve(i));
  } catch (...) { release(); throw; }
  release();
  if (!st.iters_all.empty()) st.iters = *std::max_element(st.iters_all.begin(), st.iters_all.end());
}

// ------------------------------------------------------------------ server loop
// Each driver provides: load(Csr, b) once, then run(Request) -> Json for each request.
template <class Driver>
int serve(Driver& d, int argc, char** argv) {
  std::string system;
  for (int i = 1; i < argc; ++i)
    if (std::string(argv[i]) == "--system" && i + 1 < argc) system = argv[++i];
  if (system.empty()) { fprintf(stderr, "usage: %s --system DIR\n", argv[0]); return 2; }
  double t0 = now();
  Csr A = read_csr(system + "/A.csr");
  std::vector<double> b = read_vec(system + "/b.vec");
  double t_read = now() - t0;
  t0 = now();
  d.load(A, b);
  double t_upload = now() - t0;
  printf("READY {\"t_read\": %s, \"t_upload\": %s, \"nrows\": %lld, \"nnz\": %lld}\n", jnum(t_read).c_str(),
         jnum(t_upload).c_str(), (long long)A.nrows, (long long)A.nnz);
  fflush(stdout);
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line == "QUIT") break;
    if (line.empty()) continue;
    Request rq;
    std::string out;
    try {
      rq = read_request(line);
      out = rq.need("out");
      Json j = d.run(rq, A, b);
      j.write(out);
    } catch (std::exception& e) {
      // Errors must not kill the server (the matrix stays loaded): report and continue.
      Json j;
      j.str("id", rq.get("id")).boolean("converged", false).str("error", e.what());
      if (out.empty()) out = line + ".result.json";
      j.write(out);
    }
    printf("DONE %s\n", out.c_str());
    fflush(stdout);
  }
  return 0;
}

}  // namespace sma
