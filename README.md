# LadderGP & PULSE-Ray

**LadderGP** is a genetic programming framework for synthesizing compact, high-accuracy numerical approximations of transcendental functions using hardware primitives `{+, -, *, /}` (plus `sqrt` for `bessel` and `airy`). Programs are structured as an inner rational/DAG core composed with a repeated amplifier, $f(x) = A_\beta^{(k)}(C_\theta(x))$.

**PULSE-Ray (Pull-back Ladder Screening, Continued-Fraction Seeding, and Ray-Aware Evolution)** is the frozen system evaluated for **GECCO 2027** (algorithm frozen at commit `7422ec0`, pre-registered evaluation harness tagged `freeze-200-209` at `f7a7eb2`):
1. **Precision-Matched Pull-Back Screening:** Enumerates 531 target-agnostic single-input amplifiers ($\le 3$ ops, $\le 1$ constant), computes pull-back rational surrogates with first-order rounding cutoff $E_{\text{round}}(k)$ in target precision (`float64` or vectorized `106-bit dd`).
2. **Submodular Portfolio Selection:** Greedily selects up to $m=4$ amplifier rays with marginal predicted HV gain $\ge 1.0$; falls back to flat search (`P = {flat}`) when amplification is unhelpful.
3. **Euclidean CF Seeding & Ray-Aware Core Evolution:** Converts rational surrogates to canonical monic continued-fraction DAGs (`cf_core`) and evolves cores while sweeping full rays $k = 1..K$ using analytical Levenberg–Marquardt, Lazy Lawson polishing, and successive halving.

> **Knowledge-Level Transparency:** PULSE-Ray is *not* zero-knowledge; it embeds target-agnostic numerical priors (531-amplifier library, even/odd rational surrogates, Euclidean CF realization, and analytical LM). Our study isolates each knowledge tier from scratch (`flat_clean`) through CF-seeded GP (`noscreen_cf`) and static CF+S&S controls (`screen_only`, `full_nm`, `polish_300s`, pole-filtered `polish_300s_pf`) to full ray-aware evolution (`PULSE-Ray`).

---

## Results Directory (Organized by Evaluation Category)

All verified results are stored in dedicated, auditable tables under [`results/`](results/README.md):

| Category | Report | Scope & Key Verified Numbers |
|---|---|---|
| **0. Initial Algorithm (`100..109`)** | [`results/TABLE_0_INITIAL_PULSE_100_109.md`](results/TABLE_0_INITIAL_PULSE_100_109.md) | Historical baseline of original `PULSE` (Horner), `Legacy`, old `FlatGP`, and `AOS` on `100..109` (diagnostic basis for `PULSE-Ray`; preserved in [`SUMMARY_SEARCH_TECHNIQUES_300s.md`](results/SUMMARY_SEARCH_TECHNIQUES_300s.md)). |
| **1. Main 9/9 `f64` (`200..209`)** | [`results/TABLE_1_MAIN_9TARGETS_F64_200_209.md`](results/TABLE_1_MAIN_9TARGETS_F64_200_209.md) | Untouched `200..209` (`N=10`, `300s × 8` CPU), Raw HV & **Full-Front `TaylorModel` Certified HV** (`410` fronts), `mannwhitneyu(method="exact")`, Holm (`m=9`). **Core finding:** `noscreen_cf` (CF seeding + GP) is the broadest contributor (achieving 4 of the 5 `Best Classical` wins); screening + ray-aware evolution acts as a domain/precision specialist (significant on `exp2_wide` `+30.79` Cert HV and `exp2 dd` `+16.01`, neutral on flat targets, harmful on `log1p` `-8.79`, `p_Holm=0.031`). |
| **2. External SOTA Context & Fair Static** | [`results/TABLE_2_EXTERNAL_SOTA_AND_FAIR_STATIC.md`](results/TABLE_2_EXTERNAL_SOTA_AND_FAIR_STATIC.md) | **Certified op-by-op `exp2` vs Certified `AN0`:** `AN0` passes `9/9` (`132.67` on 100k grid / `132.48` proof bounds); `PULSE-Ray` (`129.14` = **97.3%**) trails AN0 on all published `c = 7..10` (`-0.79` to `-1.91` dig). **Strongest Static Control (`max(polish_300s_pf, Best Classical)`, `N=5` on $2^x$, `8` certifiable regimes):** Exact two-sample MWU (`10 vs 5`, Holm `m=3`) on $2^x$ confirms substantial significant GP lift only on **`exp2_wide` (`+9.88`, `p_Holm=0.0020`, `δ=+1.000`)** and **`exp2 dd` (`+10.16`, `p_Holm=0.0020`, `δ=+1.000`)**, while `exp2 f64` (`+9.77`, `p_Holm=0.0753`, `δ=+0.600`) is ns; across the remaining 5 narrow `f64` targets (`Holm m=8`), small wins on `erf` (`+1.80`) and `cos_wide` (`+2.36`, both matched by `noscreen_cf`), ns on `cos` (`-5.64`, `2/10`), and losses on `tanh` (`-0.40`, `0/10`) and `log1p` (`-16.67`, `0/10`). Unfiltered static fronts collapse on $2^x$ (`21.55`/`45.99`/`87.29`, pole-filter hazard). **External SR (`300s×8`, `N=5`):** small-budget `AN0 8acf6c8`; official **`Operon 0.6.1` native `f64`** (`17.94–58.36` Cert, `332/332`) vs `f32` (`18.28–67.64` Cert) + exploratory `Operon 10^8` (`64.05`), `PySR f64` (`61.88`), `eggp` (`48.87`). |
| **3. Independent Classical (`C1–C4`)** | [`results/TABLE_3_CLASSICAL_INDEPENDENT_F64.md`](results/TABLE_3_CLASSICAL_INDEPENDENT_F64.md) | Zero-shared-code `C1` Taylor, `C2` Minimax CF, `C3` Chebyshev/AAA, `C4` S&S across all 9 `f64` targets + `exp2 dd`, pole-filtered via `TaylorModel`. |
| **4. Extended `106-bit dd` & Audit** | [`results/TABLE_4_EXTENDED_DD_AND_AUDIT.md`](results/TABLE_4_EXTENDED_DD_AND_AUDIT.md) | Separated `exp2 dd` regime (`pulse_ray_cf dd` **`144.73` raw / `143.16` cert**, `18.50` certified digits, **`16.0×` `ns/eval` overhead** vs `f64`), `mpmath (dps=60)` + dense `f64` removable CF singularity audit, and **Ray Slope Law (H4)** + `f32`/`f64`/`dd106` crossover map. |
| **5. *A Priori* H4 & AN0 DAG Analysis** | [`results/ANALYSIS_H4_APRIORI_AND_AN0_DAG.md`](results/ANALYSIS_H4_APRIORI_AND_AN0_DAG.md) | Pre-registered *a priori* H4 check ([`PREREGISTRATION_H4_COS_TANH.md`](docs/PREREGISTRATION_H4_COS_TANH.md), `edd0851`) passes **`12/12`** on `cos` (`|A|=3, α=2`, `-0.60` dig/rung `f64` floor loss) and `tanh` (`|A|=4, α=1`, contractive floor). Algebraic analysis of AN0's 7-op core (`u=x+c3/x`): palindromic `(4,4)` rational in 7 DAG ops, **`9.20×` smaller $|x^7|$ error** than `[3/3]` Padé (`+0.97` dig), and **`79`-op tree blowup** at `c=10`. |

Pre-registration & freeze record: [`docs/PREREGISTRATION_200_209.md`](docs/PREREGISTRATION_200_209.md)

---

## Quick Start

Requires **Python 3.10+**. Run all commands from the repository root.

```powershell
# 1. Create virtual environment and install package
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[all]"

# 2. Verify installation (14/14 built-in integration & unit tests)
python -m laddergp tests

# 3. Run PULSE-Ray on a single target (e.g., exp2_wide, 60s, 8 workers)
python -m laddergp search --target exp2_wide --mode pulse --K 6 --ray --seed-style cf --cmax 16 --workers 8 --budget 60 --seed 200
```

---

## Reproducing the GECCO 2027 Confirmation Study (`seeds 200..209`)

All multi-seed runners enforce `--plot-seeds`, BLAS single-thread pinning, Windows sleep prevention, and automatic resume (`--resume`):

```powershell
# 1. Main 9-target f64 + exp2 dd confirmation (Batch 1, 2, 2b, 3 on seeds 200..209)
python experiments/run_confirm_200_209.py --batch all --workers 8

# 2. Full-front TaylorModel Certified HV (DEG=10, dps=60) & exact Mann-Whitney / Holm (m=9)
python experiments/compute_certified_hv.py --workers 8

# 3. Uniform best_program TaylorModel audit & vectorized ns/eval benchmark (dd vs f64)
python experiments/audit_confirm_200_209.py

# 4. Fair static equal-budget baselines (full (n,m), 300s polish, and pole-filtered polish_300s_pf)
python baseline/fair_static_baselines.py --mode full_nm --targets exp2_wide exp2 --precision f64
python baseline/fair_static_baselines.py --mode polish_300s_pf --targets exp2_wide exp2 cos erf tanh cos_wide log1p --precision f64 --budget 300

# 5. Standalone independent classical baselines (C1-C4) & certified AN0 reproduction
python baseline/classical_independent.py
python experiments/eval_harness.py --reproduce-an0 --out figs/ch1_an0_reproduction.md
python experiments/certify_an0_published.py

# 6. External SR context (Operon 0.6.1 f32/f64, PySR, eggp, & official AN0 8acf6c8 via WSL2)
python baseline/run_external.py --methods pyoperon --targets exp2 cos erf exp2_wide tanh --seed0 200 --seeds 5 --budget 300 --workers 8
python baseline/run_operon_f64_wsl.py --targets exp2 cos erf exp2_wide tanh --seed0 200 --seeds 5 --budget 300 --workers 8
python baseline/run_an0_official.py --targets exp2 exp2_wide erf --seed0 200 --seeds 5 --budget 300 --workers 8

# 7. A priori H4 verification (cos/tanh), H4 crossover, AN0 7-op DAG analysis, & 4 ACM PDF figures
python experiments/verify_slope_law_h4.py
python experiments/verify_h4_apriori_cos_tanh.py
python experiments/analyze_an0_shared_dag.py
python experiments/make_paper_figures.py
```

---

## Repository Structure

```text
proposed/laddergp/               Frozen core algorithm package (commit 7422ec0)
  screen.py                      531-amp pull-back screening, f64 & dd Stage-2, Horner/CF seeds, ray portfolio
  pulse.py                       PULSE-Ray core-GP, Lazy Lawson, successive halving, dd polish
  dag.py                         Straight-line DAG representation, cost accounting, mutation, fold/unfold
  targets.py                     9 benchmark targets and 3-tier fitting/validation/unseen grids
  fitting.py                     Forward-mode analytical Jacobian, pull-back inverse, LM/Lawson/CMA-ES
  search.py                      Ray search, dual-niche archive, Legacy LadderGP & AOS
  dd.py                          Vectorized 106-bit double-double arithmetic and QR/SVD LM polish
  benchmarks.py                  AutoNumerics-Zero Appendix D, Table 1, and Table 2 reproductions
  selftest.py                    14/14 built-in unit and determinism tests

experiments/                     Confirmation runners, unified harness, and TaylorModel certification
  run_confirm_200_209.py         Official resumable runner for seeds 200..209 (410 runs)
  eval_harness.py                Unified evaluator, AN0 reproduction, dual L_inf rescoring, ns/eval
  compute_certified_hv.py        Full-front TaylorModel Certified HV & exact nonparametric stats
  audit_confirm_200_209.py       Peak-program TaylorModel audit & dd vs f64 ns/eval benchmark
  certify_an0_published.py       TaylorModel certification of AN0 published programs (exp2, cos, erf)
  certify_programs.py            Degree-10 Taylor Model (mpmath.iv, dps=60) interval certifier
  verify_slope_law_h4.py         Ray Slope Law (H4) & domain x precision crossover sweep
  verify_h4_apriori_cos_tanh.py  Pre-registered a priori H4 verification on cos and tanh (12/12 PASS)
  analyze_an0_shared_dag.py      Algebraic & tree-blowup analysis of AN0's 7-op shared-DAG core
  make_paper_figures.py          Generates all 4 ACM 2-column vector PDF figures
  run_search_techniques.py       Historical seeds 100..109 study runner

baseline/                        External SOTA & standalone classical baselines
  classical_independent.py       Zero-shared-code C1-C4 classical baselines (pole-filtered)
  fair_static_baselines.py       Full (n,m) surrogate sweep & 300s equal-budget polish baselines
  run_an0_official.py            Official google-deepmind/autonumerics_zero (8acf6c8) WSL2 runner
  run_external.py                PyOperon (0.6.1 f32), AN0-CMAES, PySR & eggp equal-budget external runner
  run_operon_f64_wsl.py          Reproducible native float64 Operon 0.6.1 (-DUSE_SINGLE_PRECISION=OFF) runner

results/                         Modular summary tables (Table 0 through Table 4 + historical reports)
docs/                            Pre-registration record, method, architecture, and metrics docs
data/                            Reference external benchmark definitions
papers/                          Reference papers catalog
```

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for reproducibility guidelines and [`CHANGELOG.md`](CHANGELOG.md) for release history.

## License

No license was specified for the supplied source. This repository therefore does not grant permission for redistribution or reuse beyond rights you already hold. Add a license after choosing the intended terms.
