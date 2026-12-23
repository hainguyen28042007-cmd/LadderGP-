# Table 2 — External SOTA (`AN0 8acf6c8`, `Operon 0.6.1`) & Fair Static Baselines (`full_nm`, `polish_300s`)

## 1. External SOTA Competitors (`300s × 8` CPU, `seeds 200..204`, `N = 5`)

| Target (Window) | `PULSE-Ray` (`Cert` / `Raw`, `N=10`) | `AN0` Published (~6,000 core-days) | `AN0` Official `8acf6c8` (`300s×8`, `N=5`) | `Operon 0.6.1` Raw (`300s×8`, `N=5`) | `Operon 0.6.1` +$L_\infty$ Polish | `PULSE-Ray` vs `Operon+pol` (`Holm m=5`) |
|---|---:|---:|---:|---:|---:|---|
| `exp2` (`7..16`) | **129.14** / 132.31 | **132.67** *(flat after $c=10$)* | 12.11 / 12.11 | 65.01 (62.44–66.47) | 67.64 (66.90–68.55) | `+61.50` HV, $\delta=+1.000$, `p_Holm=0.0033` |
| `exp2_wide` (`7..16`) | **90.53** / 91.68 | — | 1.27 / 1.27 | 9.58 (9.07–10.05) | 18.76 (18.28–18.86) | `+71.77` HV, $\delta=+1.000$, `p_Holm=0.0033` |
| `cos` (`7..16`) | **111.79** / 118.45 | 113.33 `(0,pi/2]` / 110.63 `[0,pi/2]` | *N/A (not in `8acf6c8`)* | 40.18 (39.36–41.09) | 40.67 (40.28–42.09) | `+71.12` HV, $\delta=+1.000$, `p_Holm=0.0033` |
| `erf` (`5..16`) | **77.75** / 77.75 | *(1 printed 5-op point only)* | 5.53 / 9.02 | 36.54 (35.01–37.16) | 37.14 (35.71–37.74) | `+40.61` HV, $\delta=+1.000$, `p_Holm=0.0033` |
| `tanh` (`7..16`) | **129.15** / 129.15 | — | *N/A (not in `8acf6c8`)* | 27.23 (27.17–27.23) | 49.72 (49.54–50.60) | `+79.43` HV, $\delta=+1.000$, `p_Holm=0.0033` |

### Transparency Notes on External SOTA
- **Official `AutoNumerics-Zero` (`google-deepmind/autonumerics_zero`, commit `8acf6c8`):** Compiled and executed unmodified via Bazel/Clang in WSL2 Ubuntu-24.04 (`baseline/run_an0_official.py`). Under the small equal budget (`300s × 8` CPU — roughly 5 orders of magnitude below the ~6,000 core-days of the ICML 2026 paper), JAX JIT compilation + full CMA-ES from scratch limits search to `1,888–5,322` evaluations (`max_ops = 3–6`). Sensitivity check increasing `parent_population_size` from `5` to `32`, enabling `use_elitism: true`, and `insert: 3.0` on `exp2 s200` (`3,530` evals in `319s`) yielded the identical `12.11` HV (`max_ops = 3`).
- **Op-by-Op `exp2` (`f64`, `c = 7..16`) — True `PULSE-Ray` Front vs Published `AN0`:**

| Cost $c$ | `PULSE-Ray f64` Med (Min–Max) | `AN0` Published | Diff (`PULSE-Ray − AN0`) |
|---:|---:|---:|---:|
| 7 | 8.27 (7.76–9.25) | **9.08** | -0.81 |
| 8 | 8.97 (8.97–10.08) | **10.88** | -1.91 |
| 9 | 11.52 (10.17–12.85) | **12.68** | -1.16 |
| 10 | 13.50 (11.94–14.42) | **14.29** | -0.79 |
| 11 | 14.26 (13.58–14.49) | **15.05** | -0.79 |
| 12 | 14.87 (14.26–14.90) | **15.05** | -0.18 |
| 13–16 | **15.35** (15.34–15.35) | 15.05 | **+0.30** |

  *At $c \le 10$, AN0's shared-DAG 7-op core ($u = x + c_3/x$) remains `0.79–1.91` digits ahead.*

- **`Operon` (`pyoperon 0.6.1`, GECCO 2020 Companion):** Executed via `baseline/run_external.py` (`population_size=1000`, `optimizer="lm"`, `25` LM iters, `local_search=1.0`, `lamarckian=1.0`, `8` threads, `300s`). Post-hoc stripping of Operon's outer `a + b*(...)` linear scaling wrapper changed HV by `+0.00` on 4/5 targets and `+1.95` on `erf` (`37.14 -> 39.09`); setting `add_model_scale_term=False` is overridden back to `True` by `pyoperon` itself for `rmse`. The `40–79` HV gap reflects Operon's internal `float32` precision ceiling (~7 digits), tree representation without DAG sharing, and $L_2$ RMSE without scaling-and-squaring.

---

## 2. Fair Static & Equal-Budget (`300s`) Polish Baselines (`baseline/fair_static_baselines.py`)

To test whether `PULSE-Ray`'s gain over static `screen_only` is merely due to a limited `(n,m)` grid or shorter runtime, we compare against:
- `full_nm`: Exhaustive extended `(n,m)` rational-to-CF sweep ($n+m \le 11$) across all portfolio amplifiers and $k = 0..K_{\max}$ with LM+Lawson minimax fitting.
- `polish_300s`: Multi-restart randomized hill-climbing + LM/Lawson polishing starting from `full_nm` for the full **`300s`** wall-clock budget (no GP structural search).

| Regime (`2^x`) | `screen_only` (old) | `full_nm` (all `(n,m)`) | `polish_300s` (`300s`) | `PULSE-Ray` (`N=10`, Raw / Cert) | Gain vs `polish_300s` (Raw, `Holm m=3`) |
|---|---:|---:|---:|---:|---|
| `exp2_wide` (`f64`) | 87.22 | 87.69 (`32.8s`) | 87.89 (`3,016` evals) | **91.68** / 90.53 (min 89.48) | **+3.79 HV** (`10/10`, `p_Holm=0.0059`) |
| `exp2` (`f64`) | 117.10 | 126.03 (`31.4s`) | 127.57 (`3,395` evals) | **132.31** / 129.14 (min 129.13) | **+4.74 HV** (`10/10`, `p_Holm=0.0059`) |
| `exp2` (`106-bit dd`) | 139.59 | 139.59 (`62.9s`) | 139.60 (`933` evals) | **144.73** / 143.16 (min 143.81) | **+5.13 HV** (`10/10`, `p_Holm=0.0059`) |

*Conclusion: The GP structural lift over an equal-budget `300s` static polish baseline is modest (~`3.8–5.1` HV) but completely consistent (`10/10` seeds across all three regimes).*
