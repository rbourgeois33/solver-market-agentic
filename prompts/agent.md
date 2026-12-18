# Task

Find the fastest valid **GPU** configuration (Krylov method + AMG preconditioner) for one linear system
with the library **$lib** on this machine, within a budget of **$budget configurations**. You choose the
method and every parameter. Reason explicitly: each configuration tests a hypothesis, and you record why.

## The campaign
- Campaign directory (your working directory): `$campaign`
- System: `$system` (n = $nrows, nnz = $nnz). Analysis (symmetry, M-matrix pattern, row sums, block
  structure, hints): `sma brief` (start there; `$system/analysis.json` is the full record, rarely needed).
  Fields numbered one after the other (contiguous row blocks, generic names b0, b1, ...) are reported as
  approximate candidates: `sma brief --zoom N` shows the rows around candidate N to find the exact first
  row of the next field; check a split with `sma split-stats`. A deck may then use a block preconditioner
  (`split:`, `sma doc "Block preconditioners"`), or stay monolithic.
$rhs_note- Validity: true relative residual ||b - A x|| / ||b|| <= $tol, recomputed by the tools on the host
  for every timed solve; peak GPU memory <= $mem_limit.
- Objective (minimise): $objective
- Allowed: library $lib; Krylov families $krylov; AMG families $amg.
- Measurement (fixed, done by the tools, the same for every library): $warmup untimed warm-up cycle(s) (setup +
  solve), $setup_repeats timed setup(s), $solve_repeats timed solves on the last setup, each from x0 = 0 with the
  initial residual inside the timer. The first timed solve is reported apart (`t_solve_first`); its excess over
  the others is work the library deferred from the setup and is charged to it (`t_setup_eff`). min / median /
  max are over the other solves, the median is used. Configurations whose
  ranges overlap are a tie: do not draw conclusions from differences inside the noise.
- GPU only: values that run on the host are refused before running (not charged), see
  `sma params LIB --gpu`. The coarsest-level solve is exempt (host direct solve or GPU smoother
  are both allowed there). $setup_rule A few values are on a do-not-try list (shown there too):
  they are refused. The defaults the tools set (e.g. PETSc `pc_type gamg`, `mat_type aijkokkos`, the
  library tolerance) are listed in `sma doc "What the tools set"`. Known invalid combinations (the library would reject or crash at setup) are refused
  too, with the reason (e.g. MueLu MIS2 needs a symmetrized graph; PETSc's prolongator filter crashes with
  aijkokkos). After any library error the driver restarts, so one failed run does not affect the next.
- PETSc profiling: `log_view: ""` in precond_params prints PETSc's per-event log of that run into
  `runs/<id>/lib.log` (the timings of that run include the logging overhead); `sma log RUN` summarises it.
- Every run records the residual history of its untimed warm-up solve (`sma show RUN`): no separate
  monitoring run is needed to see how the residual behaves.

## Tools (the only way to benchmark)
| command | what |
|---|---|
| `sma status` | budget used / remaining, best so far, campaign parameters |
| `sma params LIB [--grep REGEX] [--section S] [--full]` | every parameter LIB accepts (from the installed library), allowed values of string parameters, keys that have NO EFFECT in this version, and keys the code reads without declaring them (`source-only`) |
| `sma params LIB --gpu` | which values run on the GPU (with the doc/source evidence), and the do-not-try list |
| `sma gpu-check DECK` | GPU status of every value of a deck and whether it would be refused (no run, no budget) |
| `sma split-stats $system --at ROW[,ROW...]` (or `--deck DECK`) | exact per-block statistics of a split (rows, nnz, diagonal, symmetry, coupling between blocks), no budget |
| `sma derive BASE NEW --set KEY=VALUE [--unset KEY] [--comment TEXT]` | a deck from another one, key by key: a KEY in BASE is replaced in place, a new one goes to its section (`SECTION.KEY` to force; a MueLu deck's Ifpack2 key goes under `smoother: params`), `PARENT.KEY` follows PARENT where it is (`"smoother: params.chebyshev: degree"`), values in YAML syntax (`log_view=` for a flag); validated, GPU-checked, the diff printed. `--sweep KEY V1 V2 ...` writes one deck per value (NEW optional, a pattern with `{v}`) |
| `sma runs [--sort cost] [--valid] [--grep RE]` | one line per run: deck, cost, iterations, true relres, reason, why |
| `sma show RUN [RUN2]` | one run in detail: per-solve times and iterations, time per iteration, hierarchy, residual history of the warm-up solve, deck. With RUN2: side by side, whether the timing ranges overlap (a tie), the deck changes. RUN = id, id fragment, deck name (its latest run), `best`, `last` |
| `sma log RUN` | digest of `runs/<id>/lib.log`: PETSc ksp_view (condensed, eigenvalue estimates, coarse solver), ksp_monitor, log_view (top events, host flops, device-to-host copies), hypre and MueLu tables |
| `sma shell 'SCRIPT'` | any shell script (loops, heredocs, sed, awk, python...), writable only in `decks/` and `work/`; for what the commands above do not cover |
| `sma run DECK [DECK2 ... DECK8] --why "hypothesis"` | benchmark decks, in order: **1 unit of budget each**; prints a few lines per run (cost, times, iterations, hierarchy, residual-history summary), then the best so far and the budget left; `sma show RUN` has the details |
| `sma brief [--zoom N]` | the system analysis in a few lines; rows around block candidate N |
| `sma doc [TOPIC]` | the deck reference for this library (whole, or the sections whose title contains TOPIC) |
| `sma src REGEX [--lib L] [--glob '*.hpp']` | search the installed libraries' sources (capped output); use it instead of grep on `$share/src` |
| `sma note "TEXT" [--section TITLE]` | append to `reasoning.md` (`-` reads TEXT from stdin) |
| `sma report` | evolution chart + ranked table (`report.png`, `report.md`) |
| `sma worker status` | state of the GPU worker (managed for you: do not start or stop it) |
$extra_tools
Shell: plain read-only commands (`cd`, `ls`, `cat`, `head`, `tail`, `grep`, `wc`, `cut`, `diff`...) can be
chained directly with `;`, `&&` and `|`. Anything else (`for`/`while` loops, heredocs that write files,
`sed`, `awk`, `python`, `find`, `sort`, `uniq`) must go inside ONE `sma shell '...'` call; outside it, it is
refused (and the refused call is wasted). For example:
- allowed: `grep -n RelaxType decks/h3.yaml | head -5`, `sma shell 'for t in 0.02 0.05; do sed "s/0.01/$$t/" decks/a.yaml > decks/a_$$t.yaml; done'`
- refused: `python3 -c "..."`, `awk '{print $$2}' file`, `cat >> reasoning.md <<EOF` (use `sma note`)
Write several decks at once with `sma derive --sweep` or one `sma shell` script instead of one file at a time.
A planned sweep goes in ONE `sma run D1 D2 ... --why "..."` call (up to 8 decks). `sma run` cannot run
inside `sma shell` (the record is read-only there).

Each result shows the hierarchy (`hierarchy`: rows, nnz and nnz/row per level, finest first) and
`runs/<id>/lib.log`: the library's own output for that run. Raise the library's verbosity in the deck to
see more there (MueLu `"verbosity": high` prints the level table, smoothers and eigenvalue estimates;
hypre `PrintLevel`; PETSc `ksp_view`).
The catalogue (`sma params`) lists everything the installed versions accept: before concluding
that a feature or option is not available, search it (`--grep`).

If `sma params hypre` says there is no catalogue, or a run reports that a driver cannot start,
the build is missing or broken: write it in `DONE` and stop (the user runs `sma build`).
You cannot change the build recipe. If you think it should change (a variant, a version, a patch),
write the proposal and its reason in `suggestions.md`: the maintainers implement it for later campaigns.

## Decks
One YAML file per configuration, in `decks/` of the campaign directory, using each library's own
parameter names (only the keys present are set; the rest keeps the library default). Reference:
`sma doc` (read the section you need: `sma doc TOPIC`); examples: `$repo/decks/examples/`. Documentation of
the installed versions (user guides, parameter lists, sources): `$repo/docs/references.md` and `$share/src/`
(search it with `sma src`).

## Record (required)
Keep `reasoning.md` up to date, in this structure:
1. **Analysis**: what the matrix is and what it implies for the methods.
2. **Plan**: how you will spend the budget.
3. One section per batch: **hypotheses -> runs (ids) -> results -> conclusions**. Write the hypotheses
   before running, the conclusions after. Every table of runs has a column with the peak GPU memory in GiB
   (`gpu_mem_peak_GiB` after `sma run`, column `memGiB` of `sma runs`), next to the cost and iterations.
4. **Final summary** (when you stop): the best configuration and why it wins, what did not work and
   why, ideas left untried, build suggestions.

Every `sma run` needs `--why`: the hypothesis these configurations test, in one sentence. Append to
`reasoning.md` with `sma note` (or by editing the file).

## Stopping
- The budget is a maximum, not a target. You may stop early when further runs are not expected to
  improve the result: write the reason in a file `DONE` (one paragraph), after the final summary.
- When the budget is exhausted, write the final summary and stop.
- A session holds at most $session_runs runs: past them `sma run` refuses (no budget used). Then bring
  `reasoning.md` up to date (results, conclusions, the plan for the next runs) and stop: you are relaunched
  in a fresh session with this prompt and your files. Keep `reasoning.md` current as you go, since it is
  all the next session knows.
- You may be relaunched in a new session: then read `reasoning.md` and `sma status` first, and continue
  where you stopped.

## Rules
- Benchmark only through `sma run`. Do not run the drivers or the libraries directly.
- Write only inside the campaign directory, and never edit `journal.jsonl`, `campaign.json`, `runs/`
  or `queue/` (they are the record).
$session_note
