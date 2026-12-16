# LadderGP

The workspace is organized by responsibility:

```text
proposed/laddergp/    Proposed algorithm (Python package: laddergp)
baseline/            Classical and external comparison methods
experiments/         Batch runners, analysis, certification, and audits
results/             Saved reports, figures, and per-run artifacts
  baselines/         Baseline reports, JSON summaries, and plots
papers/              Reference/baseline papers (A*/A/Q1), see papers/README.md
data/                Comparison data gathered from baseline repos, see data/README.md
docs/                Architecture, metrics, and source notes
pyproject.toml       Installation and CLI configuration
```

Start with [the proposed algorithm](proposed/README.md),
[baseline catalog](baseline/README.md), [experiment commands](experiments/README.md),
or [saved results](results/README.md). Run installation and commands from this
workspace root; the former `laddergp-repo/` wrapper has been removed.

LadderGP is a research prototype for amplifier-aware genetic programming of
compact numerical approximations. An individual is a core DAG, an amplifier
DAG, and a maximum repetition count. The evaluator fits constants and scores
the resulting accuracy-versus-operation-count ray.

The implementation is split into small modules by responsibility and can be
used as an installable Python project. Search fitting and candidate selection use
sampled `float64` grids and must not themselves be treated as proofs; post-hoc
rigorous interval certification (adaptive degree-10 Taylor Models in `mpmath.iv`, `dps=60`)
and `float64` ULP verification are available separately via
`experiments/certify_programs.py`.

Search defaults to `--mode zero-knowledge`: both Core and Amplifier start as
the identity (`return x`), with no target-name branches, hand-seeded amplifier
forms, or target-specific candidate filters. A generic fold can extract
repeated self-product tails already discovered in Core and represent them as
amplifier rungs. Two explicit comparison modes are also provided on the same
engine:

- `--mode theory-guided`: seeds Amplifier with an algebraic target recurrence
  whose constants remain free fit parameters.
- `--mode no-amp` (or `--no-amp`): disables the amplifier (`K=0`, no
  fold/unfold), recovering the single-DAG AutoNumerics-Zero search space with
  the LM/Lawson inner loop.

- `--precision {f64,dd}`: chooses `float64` or 106-bit `double-double` polish & unseen evaluation (`--no-lawson --precision dd`).
- `--opt {lm,powell,cmaes}` & `--snapshots <secs>`: selects inner optimizer and records immutable unseen-test HV trajectories along a single run (e.g. `--snapshots 60,150,300,600,900,1200`).

Selection uses generic constant regularization across all modes.

## Install

Use Python 3.9 or newer. Installation exposes `laddergp`, `baseline`, and
`experiments` without moving their source folders onto `PYTHONPATH` manually.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[all]"
```

The base install includes NumPy and SciPy. The `all` extra adds mpmath for the
fixed-structure exponential refit and Matplotlib for plots. From a source
checkout, install the project first, then use `python -m laddergp ...`.

## Commands

```powershell
python -m laddergp tests
python -m laddergp paper
python -m laddergp table1 --kmax 5
python -m laddergp table2
python -m laddergp search --target exp2 --mode zero-knowledge --workers 8 --budget 300 --seeds 10 --resume
python -m laddergp search --target exp2 --mode theory-guided --workers 8 --budget 300 --seeds 5 --resume
python -m laddergp search --target exp2 --no-amp --workers 8 --budget 300 --seeds 10 --resume
python -m laddergp plot --budget 40 --outdir figs
python -m laddergp pareto --budget 40 --outdir figs
python -m baseline.run_baselines --help
python -m baseline.run_external --help
python -m experiments.run_component_ablation --help
```

After installation, `laddergp ...` is available as a console command too.

The built-in `tests` command is a small smoke-check routine in the script, not
a comprehensive test suite. Search output reports each seed separately and
the median and IQR of the discrete hypervolume. `--budget` is wall-clock seconds
per seed. Use the same target, budget, hardware, and command options when
comparing runs.

## Metric protocol

- Seven standard targets are configured in `TARGETS`: `exp2`, `tanh`, `log1p` (maximum
  relative error) and `cos`, `erf`, `airy` (`Ai(-7x)`), `bessel` (`I_{1/2}(x)`,
  using `{+, -, *, /, sqrt}`) (maximum absolute error), plus two wide-domain stress
  targets (`exp2_wide` on `(0, 8]`, `cos_wide` on `[-pi, pi]`). Do not pool relative
  and absolute errors into a single cross-function score.
- `python -m laddergp paper` re-evaluates all 23 published hardware-agnostic
  programs from AutoNumerics-Zero Appendix D under the exact LadderGP float64
  test grids (and in 60-digit `mpmath` precision) and reports their reference
  discrete hypervolumes.
- The search fits on Chebyshev nodes; for `exp2`, logarithmic points toward
  zero are added. Candidate error is then a sampled maximum on a uniform grid
  plus logarithmic stress points. The mathematical target remains `(0, 1]`;
  a finite grid is not a certificate over that interval.
- Search fitting and candidate selection use float64 real-arithmetic error.
  No float32 casting or hardware-aware ULP objective is used by the search.
- Search hypervolume is reported as both high-accuracy windowed `HV(cmin..cmax)`
  (matching published AutoNumerics-Zero operation ranges via `HIGH_ACC_CMIN`,
  default `--cmax 16`) and full-range `HV(1..cmax)`, with accuracy reference
  `a = -log10(error) = 0`. Keep `--cmin`, `--cmax`, `--K`, `--LA`, `--budget`,
  and `--workers` fixed across comparisons.
- Table 1 compares sampled refit estimates with published proof bounds. These
  values have different evidence status and are not a like-for-like comparison.
- Table 2 reports sampled float64 absolute errors on a uniform grid. No
  interval bounds are calculated by this implementation.

Full details and caveats are in [DATA_AND_METRICS.md](docs/DATA_AND_METRICS.md).
The module responsibilities and dependency flow are in [ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Repository map

- `proposed/laddergp/dag.py`: straight-line program representation and mutation operators.
- `proposed/laddergp/targets.py`: target functions and evaluation grids.
- `proposed/laddergp/fitting.py`: LM/Lawson fitting, pull-back and numerical metrics.
- `proposed/laddergp/dd.py`: vectorized 106-bit `double-double` (`--precision dd`) evaluation and residual-scaled QR/SVD LM polish.
- `proposed/laddergp/fingerprints.py`: prime-field family fingerprints.
- `proposed/laddergp/search.py`: ray evaluation, archive and outer search.
- `proposed/laddergp/benchmarks.py`: Table 1 and Table 2 reproductions.
- `proposed/laddergp/plots.py`: plot generation and Pareto summaries.
- `proposed/laddergp/cli.py`: command-line orchestration.
- `proposed/laddergp/selftest.py`: built-in smoke checks.
- `experiments/analyze_10seeds.py`: multi-seed Median/IQR, Holm-Bonferroni Mann-Whitney U, Bootstrap 95% CI Cliff's delta, matched-N `tg` report, and Pareto tables.
- `experiments/certify_programs.py`: post-hoc adaptive degree-10 Taylor Model (`mpmath.iv`, 60-digit) pole-freeness/error certification and `float64` ULP checker.
- `experiments/run_component_ablation.py` / `experiments/run_exp2_dd.py` / `experiments/run_cluster_b_overnight.py`: 19-run `N=10` component ablation suite, `106-bit double-double` `exp2` >10 ops + `60s–1200s` time-scaling curve (`18.55` digits certified), `cos dd`, and `N=10` `k>0` diagnostics.
- `experiments/run_batch_10seeds_300s.py` / `experiments/run_batch_10seeds_600s.py` / `experiments/run_wide_stress_test.py` / `experiments/run_remaining_and_tg.py`: resumable sequential batch runners.
- `baseline/`: categorized taxonomy (`taxonomy.py`) of all 12 baseline groups — classical human-crafted families (`poly_minimax`, `pade`, `rational_minimax`, `continued_fraction`, `scaling_squaring`; [`results/baselines/HUMAN_BASELINES_SUMMARY.md`](results/baselines/HUMAN_BASELINES_SUMMARY.md)) and equal-budget external baselines (`AN0-CMAES k=0`, `PyOperon` raw & `+f64 LM polish`; [`baseline/run_external.py`](baseline/run_external.py), [`results/baselines/EXTERNAL_BASELINES_SUMMARY.md`](results/baselines/EXTERNAL_BASELINES_SUMMARY.md)).
- `results/MASTER_SUMMARY.md` & `results/LadderGP_Master_Summary_GECCO2027.pdf`: consolidated single-source-of-truth experimental reports (backed by detailed logs in [`results/README.md`](results/README.md)).
- `docs/`: architecture, metric definitions, data provenance notes, and source history.
- `CONTRIBUTING.md`: reproducibility requirements for future changes.

## License

No license was specified for the supplied source. This repository therefore
does not grant permission for redistribution or reuse beyond rights you already
hold. Add a license after choosing the intended terms.
