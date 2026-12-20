# LadderGP & PULSE

**LadderGP** is a genetic programming framework for synthesizing compact, high-accuracy numerical approximations of transcendental functions using hardware primitives `{+, -, *, /}` (plus `sqrt` for `bessel`). Programs are structured as an inner core DAG composed with a repeated amplifier DAG, $f = A_\beta^k \circ C_\theta$.

**PULSE (Pull-back Ladder Screening and Evolution)** is the proposed algorithm for **GECCO 2027**: it decouples discrete amplifier selection from core evolution via two-stage pull-back rational surrogate screening (531 target-agnostic amplifiers), monotone submodular portfolio selection, Horner core seeding, and flat core-GP with analytical Levenberg–Marquardt, Lazy Lawson polishing, and successive halving.

## Key Results (GECCO 2027, Held-out Seeds `100..109`, `300s × 8` Workers)

- **Higher median than `FlatGP`, `Legacy`, `screen_only`, and all 5 `Human Baselines` on 9/9 targets** (`exp2`, `cos`, `erf`, `tanh`, `log1p`, `bessel`, `airy`, `exp2_wide`, `cos_wide`), and higher than **every** equal-budget baseline on **8/9 targets** (tying statistically with the experimental `LadderGP-AOS (full)` variant on `exp2_wide`: `74.55` vs `84.59`, `p_Holm = 0.4727`, bimodal IQR `58.29–84.62`). Statistically significant wins (`p_Holm ≤ 0.0108`) on **7/9** vs `FlatGP`, **8/9** vs `Legacy LadderGP`, and **7/9** vs `LadderGP-AOS (full)`.
- **GP evolution adds +6.48 to +89.21 HV** over pure surrogate Horner seeds (`screen_only`) on **90/90** runs.
- **Independent amplifier gain proven**: `pulse` beats `pulse_noscreen` (`FlatGP + same Horner seeds`) by **+14.63 HV** (`p_Holm = 0.0040`, `δ = +0.880`) on `exp2_wide`.
- **99.0% continuously pole-free** (`195/197` ASTs; **70/70 = 100%** on main PULSE) certified by degree-10 Taylor Models (`mpmath.iv`, 60 digits).

See the full reports:
- **PULSE Method & Analysis**: [`docs/PULSE.md`](docs/PULSE.md)
- **Full Statistical Tables**: [`results/SUMMARY_SEARCH_TECHNIQUES_300s.md`](results/SUMMARY_SEARCH_TECHNIQUES_300s.md)
- **Taylor Model Pole Audit**: [`results/AUDIT_POLES_PULSE.md`](results/AUDIT_POLES_PULSE.md)

---

## Quick Start

Requires **Python 3.9+**. Run all commands from the repository root.

```powershell
# 1. Create virtual environment and install package
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[all]"

# 2. Verify installation (built-in smoke tests)
python -m laddergp tests

# 3. Run PULSE on a single target (e.g., exp2_wide, 60s, 8 workers)
python -m laddergp search --target exp2_wide --mode pulse --K 6 --LA 3 --cmax 16 --workers 8 --budget 60 --seed 100
```

> The base install includes `numpy` and `scipy`; `.[all]` adds `mpmath` (interval certification & 60-digit refits) and `matplotlib` (plots). After installation, `laddergp ...` is also available as a console command.

---

## Reproducing the GECCO 2027 Study

All multi-seed runs are **resumable** (`--resume`). Run with `--jobs 1 --workers 8` to preserve wall-clock fairness.

```powershell
# Main 9-target comparison: PULSE vs Legacy vs FlatGP (270 runs, held-out seeds 100..109)
python experiments/run_search_techniques.py --phase pulse_main --jobs 1 --workers 8

# Component ablations: noscreen, nohalving, noseeds on 4 targets (120 runs)
python experiments/run_search_techniques.py --phase pulse_ablation --jobs 1 --workers 8

# Deterministic Horner surrogate seeds without GP evolution (9 runs)
python experiments/run_search_techniques.py --phase screen_only --workers 8

# Online adaptation comparison: LadderGP-AOS (full) on 9 targets (90 runs)
python experiments/run_search_techniques.py --phase main --jobs 1 --workers 8

# Rebuild statistical report from saved JSONs without re-running
python experiments/run_search_techniques.py --report-only

# Continuous degree-10 Taylor Model pole-free certification across PULSE ASTs
python experiments/audit_poles_and_dd.py --pulse --workers 8
```

Other utilities & baselines:

```powershell
python -m laddergp paper                  # Verify 23 published AutoNumerics-Zero Appendix D programs
python -m laddergp table1 --kmax 5        # Table 1 fixed-structure exp2 refits
python -m laddergp table2                 # Table 2 cosine ladder errors
python -m baseline.run_baselines --help   # 5 classical human-crafted approximation families
python -m baseline.run_external --help    # External equal-budget baselines (AN0-CMAES, PyOperon)
```

---

## Search Modes

All modes share the same DAG representation, 3-tier evaluation grids, and generic constant regularization:

| Mode / Flags | Description |
|---|---|
| `--mode pulse` | **Proposed (PULSE)**: Pull-back screening (531 amplifiers) → submodular portfolio → Horner seeding (disable with `--no-seeds` for from-scratch core GP) → flat core-GP + Lazy Lawson + successive halving (`--no-screen`, `--no-halving`, `--portfolio N`). |
| `--mode zero-knowledge` | **Legacy LadderGP**: Joint Core + Amplifier evolution from `identity()` with fixed 60/40 stream split. Add `--aos --lazy-lawson --stagnation 60` for **LadderGP-AOS** ([`docs/SEARCH_TECHNIQUES.md`](docs/SEARCH_TECHNIQUES.md)). |
| `--mode no-amp` (`--no-amp`) | **FlatGP**: Amplifier disabled (`K=0`), single-DAG search with analytical LM/Lawson. |
| `--mode theory-guided` | Seeds Amplifier with an algebraic target recurrence (constants remain free). |

Additional CLI options: `--precision {f64,dd}` (`f64` or 106-bit double-double polish, supported across both `pulse` and legacy modes), `--opt {lm,powell,cmaes}`, and `--snapshots <secs>` (e.g. `60,150,300`).

---

## Evaluation Protocol

- **9 targets** in `TARGETS`: 7 standard (`exp2`, `tanh`, `log1p` with max relative error; `cos`, `erf`, `airy` (`Ai(-7x)`), `bessel` (`I_{1/2}(x)`) with max absolute error) + 2 wide-domain stress targets (`exp2_wide` on `(0, 8]`, `cos_wide` on `[-pi, pi]`). Relative and absolute errors are never pooled.
- **3-tier split** $\mathcal{T} \subset \mathcal{V} \subset \mathcal{U}$: Chebyshev fitting nodes $\mathcal{T}$, validation grid $\mathcal{V}$ (`4,001` pts) for archive selection, and dense unseen test grid $\mathcal{U}$ (`100,001` pts + `2,001` log points near $0^+$) for final discrete hypervolume `HV(cmin..cmax)` (`cmax=16`, `airy=20`).
- **Statistical testing**: Two-sided Mann–Whitney U with Holm–Bonferroni correction per comparison family, plus Cliff's $\delta$ with 95% bootstrap CI (`B=4,000`).
- **Formal certification**: Search uses sampled `float64` grids (not proofs); post-hoc continuous pole-free and error bounds are certified separately via degree-10 Taylor Models (`mpmath.iv`, 60 digits) in `experiments/certify_programs.py` and `experiments/audit_poles_and_dd.py`.

Full details are in [`docs/DATA_AND_METRICS.md`](docs/DATA_AND_METRICS.md) and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Repository Structure

```text
proposed/laddergp/    Core Python package (`laddergp`)
  screen.py           PULSE amplifier enumeration (531), pull-back surrogate, Horner seeds, portfolio
  pulse.py            PULSE flat core-GP per ladder, Lazy Lawson, successive halving
  dag.py              Straight-line DAG representation, cost accounting, mutation, fold/unfold
  targets.py          9 benchmark targets and 3-tier fitting/validation/unseen grids
  fitting.py          Forward-mode analytical Jacobian, pull-back inverse, LM/Lawson/Powell/CMA-ES
  search.py           Legacy ray search, dual-niche archive, LadderGP-AOS (`--aos`, `--stagnation`)
  dd.py               Vectorized 106-bit double-double arithmetic and QR/SVD LM polish
  fingerprints.py     Prime-field parameter-rank fingerprints (legacy search)
  benchmarks.py       AutoNumerics-Zero Appendix D, Table 1, and Table 2 reproductions
  plots.py            Pareto plotting and atomic JSON serialization
  cli.py              CLI orchestration (`python -m laddergp`)
  selftest.py         Built-in integration smoke tests

experiments/          Study runners, statistics, and formal certification (see experiments/README.md)
  run_search_techniques.py   Resumable runner & Holm/Cliff report builder for all PULSE/AOS studies
  analyze_10seeds.py         Statistical helpers (Holm-Bonferroni, Cliff's delta, bootstrap CI)
  audit_poles_and_dd.py      Parallel Taylor Model pole-free audit (`--pulse`)
  certify_programs.py        Degree-10 Taylor Model (`mpmath.iv`) certifier & float64 ULP checker

baseline/             12-group baseline taxonomy, 5 human-crafted families, external baselines
results/              GECCO 2027 statistical/audit reports & baseline summaries (see results/README.md)
docs/                 Method, architecture, metrics, and search-technique documentation
data/                 Reference data from external benchmarks (see data/README.md)
papers/               Reference papers catalog (see papers/README.md)
```

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for reproducibility guidelines and [`CHANGELOG.md`](CHANGELOG.md) for release history (legacy `v0.3.5` reports and batch scripts remain preserved in Git tag `v0.3.5`).

## License

No license was specified for the supplied source. This repository therefore does not grant permission for redistribution or reuse beyond rights you already hold. Add a license after choosing the intended terms.
