# Table 2 — External SOTA Context (`AN0`, `Operon`) & Fair Static Baselines (`full_nm`, `polish_300s`)

> **Interpretation Guardrails:**
> 1. **Metric consistency:** Our primary metric is **Full-Front `TaylorModel` Certified HV (`Cert HV`)**. Below we report `Raw` and `Cert` explicitly with separate `Min–Max` bounds so raw and certified values are never conflated.
> 2. **External SR context:** Small-budget `AN0 8acf6c8` (`300s × 8` CPU, ~5 orders of magnitude below the ICML 2026 paper's ~6,000 core-days) and general-purpose symbolic regression engines (`Operon 0.6.1` in both `float32` and native `float64`) are reported as **empirical context for the problem regime**, *not* as claims of algorithmic superiority over general SR frameworks designed for noisy/empirical parsimony rather than $10^{-15}$ numerical library synthesis.

---

## 1. Op-by-Op `exp2` (`f64`, `c = 7..16`): Certified-Only `PULSE-Ray` Front vs Certified Published `AN0`

Under the primary **Certified HV** metric (`DEG=10, dps=60`), **9/9** of AN0's published `exp2` programs (`c = 2..10`) pass `TaylorModel` certification (`experiments/certify_an0_published.py`, `CERTIFIED_AN0_PUBLISHED.json`: **`Cert HV = 132.67`** on our identical `unseen_test(100_001)` grid; **`132.48`** from AN0's slightly conservative printed proof bounds `PROVEN_EXP2`). Thus the comparison is **strictly Cert-vs-Cert**: `PULSE-Ray` (`Med Cert HV = 129.14`, **97.3%** of `132.67`, `Min–Max 111.49–134.48`) **trails AN0 across the entire published range $c \in [7, 10]$ (`-0.79` to `-1.91` digits)**, ties AN0's extended `c = 10` bound at `c = 11` (`14.26` vs `14.29`), and exceeds AN0's `c = 10` flat extension only at `c = 12..16` (`14.87` vs `14.29`, `+0.58` digits; AN0 publishes no `exp2` programs above `c = 10`):

| Cost $c$ | `PULSE-Ray f64` **Certified-Only** Med (Min–Max) | `PULSE-Ray f64` Raw Med *(incl. uncertified)* | `AN0` Published **Certified** (`c <= 10`, flat past 10) | **Cert Diff (`PULSE-Ray − AN0`)** |
|---:|---:|---:|---:|---:|
| 7 | 8.27 (7.76–9.25) | 8.27 | **9.08** | -0.81 |
| 8 | 8.97 (7.76–10.08) | 8.97 | **10.88** | -1.91 |
| 9 | 11.52 (8.97–12.85) | 11.52 | **12.68** | -1.16 |
| 10 | 13.50 (11.89–14.42) | 13.50 | **14.29** | -0.79 |
| 11 | 14.26 (11.89–14.49) | 14.26 | **14.29** *(flat ext.)* | -0.03 |
| 12 | **14.87** (11.89–14.90) | 14.87 | 14.29 *(flat ext.)* | **+0.58** |
| 13–16 | **14.87** (11.89–14.90) | 15.35 *(0/10 certified at `c=13`)* | 14.29 *(flat ext.)* | **+0.58** |

*Note: On `cos` (closed `[0, pi/2]`), AN0's published `c = 7, 11, 13` pass `TaylorModel`, while `c = 9` (interior pole at `x ≈ 1.05`) and `c = 15, 17` (removable division by `c4 * x^2` at `x = 0`) fail identically to our removable CF zeros—demonstrating symmetric enforcement of `Cert HV` across both methods. On `exp2`, `PULSE-Ray`'s raw `15.35`-digit peak at `c = 13` fails `TaylorModel` on 10/10 seeds due to `v1 = x - 0.4757`, dropping certified `c = 12..16` to `14.87` digits (sum `9.08+10.88+12.68+7×14.29 = 132.67` for AN0 vs `129.14` median for `PULSE-Ray`).*

---

## 2. Fair Static & Equal-Budget (`300s`) Polish Baselines (`baseline/fair_static_baselines.py`)

| Regime (`2^x`) | `screen_only` (rebuilt Raw / **Cert**) | `full_nm` (`ext=581–593`) Raw / **Cert** | `polish_300s` (`300s`, `ext=581–593`) Raw / **Cert** | **`polish_300s_pf`** (pole-filtered) Raw = **Cert** | `PULSE-Ray` (`N=10`) **Raw** (Min–Max) | `PULSE-Ray` (`N=10`) **Cert** (Min–Max) | `Best Classical` (Valid Cert) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `exp2_wide` (`f64`) | 87.69 / **21.54** *(orig `87.22`)* | 87.80 / **21.54** *(fail `7..16`, `780` evals)* | 87.92 / **21.55** *(fail `7..16`, `2,263` evals)* | **80.65** | **91.68** (`89.48–96.91`) | **90.53** (`86.20–95.83`) | 78.15 |
| `exp2` (`f64`) | 126.03 / **45.99** *(orig `117.10`)* | 127.04 / **45.99** *(fail `6..13`, `769` evals)* | 127.53 / **45.99** *(fail `6..13`, `2,900` evals)* | **119.38** | **132.31** (`129.13–136.39`) | **129.14** (`111.49–134.48`) | 113.26 |
| `exp2` (`106-bit dd`) | 139.59 / **87.27** *(fail `6..13`)* | 139.60 / **87.28** *(fail `6..13`, `773` evals)* | 139.60 / **87.29** *(fail `6..13`, `1,065` evals)* | **133.00** | **144.73** (`143.81–151.81`) | **143.16** (`137.83–150.95`) | 103.88 *(Padé-0)* |

### Key Findings from Fair Static Comparison (Raw vs Cert)
1. **Primary static comparison: pole-filtered `polish_300s_pf` (Cert vs Cert).** Per cost, candidates are tried from most accurate down (at most 30) and only `TaylorModel` pole-free ones enter the front; polishing accepts a candidate only if it also passes. `PULSE-Ray` median lift:

   | Regime | `polish_300s_pf` Cert | `PULSE-Ray` median Cert | Lift | Seeds above baseline | exact sign test `p` | `p_Holm` (`m=3`) |
   |---|---:|---:|---:|---:|---:|---:|
   | `exp2_wide f64` | 80.65 | 90.53 | **+9.88** | 10/10 | 0.0020 | **0.0059** |
   | `exp2 f64` | 119.38 | 129.14 | **+9.76** | 8/10 | 0.1094 | 0.1094 *(not significant)* |
   | `exp2 dd` | 133.00 | 143.16 | **+10.17** | 10/10 | 0.0020 | **0.0059** |

   The pole-filtered baseline also exceeds `Best Classical` on all three regimes (`80.65` vs `78.15`, `119.38` vs `113.26`, `133.00` vs `103.88`), so it, not `Best Classical`, is the strongest static control here.
2. **Unfiltered static CF baselines (illustration of a deployment hazard, not the headline lift):** `screen_only`, `full_nm` and `polish_300s` collapse to `21.55` / `45.99` / `87.29` Cert HV because Chebyshev-centred Euclidean CF places a partial denominator `v1 = x - mid` inside the domain (see `FAILING_ASTS_STATIC_CF.json`). The corresponding `+68.98 / +83.15 / +55.87` differences measure the missing pole filter, **not** search quality. Their Raw HV (`87.92 / 127.53 / 139.60`) trails `PULSE-Ray` Raw by `+3.76 / +4.78 / +5.13`, but includes uncertifiable points; filtering costs the baseline `7.27 / 8.15 / 6.60` HV.
3. **Exp2 `f64` Cert min:** `exp2` `Cert HV` has `min = 111.49` (`s205 = 112.33`, `s209 = 111.49`); these two seeds fall below both `polish_300s_pf` (`119.38`) and `Best Classical` (`113.26`).
4. **Caveats on `polish_300s_pf`:** designed *after* seeing the unfiltered collapse (not pre-registered); `N = 1` baseline seed (`200`) against `10` `PULSE-Ray` seeds; its `300 s` polish clock starts after filtering, so total wall-clock is `700–830 s` (favours the baseline); polishing added only `+0.01 / +0.29 / +0.00` HV over filtering alone.

### Five further targets (`polish_300s_pf` vs the strongest static control)

Strongest static = the higher of `polish_300s_pf` and `Best Classical`. Exact two-sided sign test, Holm over `m=8` (these five plus the three `2^x` regimes above; this supersedes the `m=3` values in finding 1: `0.0059` becomes `0.0156`, `0.109` becomes `0.219`).

| Regime | `polish_300s_pf` Cert | `Best Classical` | `PULSE-Ray` median (Min–Max) | Lift vs strongest static | Seeds above | `p_Holm` |
|---|---:|---:|---:|---:|---:|---:|
| `cos f64` | 117.43 | 114.67 | 111.79 (`110.36–120.80`) | **-5.64** | 2/10 | 0.219 |
| `erf f64` | 75.93 | 75.95 | 77.75 (`77.51–77.79`) | **+1.80** | 10/10 | 0.0156 |
| `tanh f64` | 129.55 | 126.47 | 129.15 (`129.01–129.29`) | **-0.40** | 0/10 | 0.0156 |
| `cos_wide f64` | 89.95 | 88.66 | 92.31 (`91.12–93.86`) | **+2.36** | 10/10 | 0.0156 |
| `log1p f64` | 58.34 | 90.92 | 74.25 (`65.28–84.62`) | **-16.67** | 0/10 | 0.0156 |

- Significant wins remain only on `exp2_wide`, `exp2 dd`, `erf`, `cos_wide` (the last two are small and matched by `noscreen_cf`); significant losses on `tanh` and `log1p`; `exp2` and `cos` are not significant.
- `polish_300s_pf` is weak on `log1p` (58.34), so `Best Classical` is the control there (`polish_300s_pf` is post hoc, `N = 1`, total wall clock `350–830 s`).
- **Root cause & limitation on `log1p`:** `VARIABLES` in `laddergp.screen`/`fair_static_baselines.py` only sweeps `R(x)`, `R(x²)`, and `x·R(x²)`—omitting the asymmetric zero-at-origin family `x·R(x)` that `Best Classical C2` hardcodes (`classical_independent.py:470`, a target-specific choice) for relative error on `[1e-6, 1]`. This handicaps both `PULSE-Ray`/`noscreen_cf` and `polish_300s_pf`: at the rational-fit stage alone (no CF core or full pipeline), `(3,3)` gives `3.81` digits as `R(x)` vs `9.02` as `x·R(x)` (`(2,2)`: `2.90` vs `6.28`; `(4,4)`: `4.32` vs `11.76`). Moreover, in `polish_300s_pf` without `x·R(x)`, all deep unfactored Chebyshev-centered CF cores in `x` contain `v1 = x - 0.5` and fail `TaylorModel`, leaving only even-cost unfactored polynomials/shallow rationals (`c = 2, 4, 6, 8, 10, 16`) capped at `6.71` digits (whereas GP organically evolves `x·R(x)` / `c1/x` pole-free DAGs).
- `bessel`/`airy` are not covered: `TaylorModel` has no `sqrt`.

---

## 3. External SR Benchmarks (`300s × 8` CPU, `seeds 200..204`, `N = 5`)

| Target (Window) | `PULSE-Ray` (`Cert`, `N=10`) | `flat_clean` (`Cert`, `N=10`) | `AN0` Published (~6,000 core-days) | `AN0 8acf6c8` Small-Budget (`300s×8`, `N=5`) | `Operon 0.6.1` **Native `f64`** Raw / +$L_\infty$ (**Cert**) | `Operon 0.6.1` `f32` (PyPI+AsmJit) Raw / +$L_\infty$ (**Cert**) |
|---|---:|---:|---:|---:|---:|---:|
| `exp2` (`7..16`) | 129.14 | 93.01 | **132.67** | 12.11 / 12.11 *(max_ops 3–4)* | 55.01 / **58.36** *(31/31)* | 65.01 / **67.64** *(40/40)* |
| `exp2_wide` (`7..16`) | **90.53** | 54.80 | — | 1.27 / 1.27 *(max_ops 4–5)* | 8.63 / **17.94** *(35/35)* | 9.07 / **18.28** *(36/40)* |
| `cos` (`7..16`) | 111.79 | 102.98 | 113.33 open / 110.63 closed | *N/A (not in `8acf6c8`)* | 36.55 / **37.40** *(38/38)* | 40.18 / **40.67** *(52/52)* |
| `erf` (`5..16`) | **77.75** | 59.68 | *(1 printed 5-op point only)* | 5.53 / 9.02 *(max_ops 3–6)* | 33.63 / **34.34** *(32/32)* | 36.54 / **37.14** *(45/45)* |
| `tanh` (`7..16`) | **129.15** | 109.15 | — | *N/A (not in `8acf6c8`)* | 0.00 / **39.27** *(20/20)* | 27.23 / **49.72** *(40/40)* |

- **Caveat on `AN0 8acf6c8` (`300s × 8`):** Unmodified DeepMind binary compiled in WSL2 (`baseline/run_an0_official.py`). Increasing `parent_population_size` from `5` to `32` + `use_elitism: true` on `exp2 s200` (`3,530` evals) still produced `12.11` (`max_ops = 3`). This documents that JAX JIT + from-scratch CMA-ES cannot scale down by $10^5\times$ to `300s × 8` CPU; it is reported strictly as empirical context, **not** as search superiority over AN0.
- **Controlled `Operon 0.6.1` `float32` vs Native `float64` Audit (`baseline/run_operon_f64_wsl.py`):** To test whether the gap with PyPI `pyoperon 0.6.1` (`float32` + AsmJit) was merely a 7-digit precision artifact, we compiled official `heal-research/operon` (`d4b53a63`) + `pyoperon 0.6.1` from source with **`-DUSE_SINGLE_PRECISION=OFF -DUSE_ASMJIT=OFF`** (Eve SIMD, verified `Dataset.Values.dtype == float64`, reaching up to `9.97` digits at `c=16` on `exp2`). Across all 5/5 targets (`332/332` front points `TaylorModel`-certified), native `float64` Operon scores **`17.94–58.36` Cert HV**—slightly *below* `float32` Operon (`18.28–67.64`) because disabling `USE_ASMJIT` (which Operon restricts to `float32` at `CMakeLists.txt:312`) lowers evaluations per 300s. Independent adapter checks confirm fair evaluation (unseen 100k grid, $L_\infty$ polish, `sympy` algebraic simplification of `w*X1` changes total ops by only `-4%` and `HV(7..16)` by `0.00`, and stripping the outer linear scaling wrapper changes HV by `+0.00` on 4/5 targets). Thus, `float32` precision is **not** the cause of the gap: general-purpose SR systems optimize RMSE + parsimony on 300 points without rational/CF or scaling-and-squaring priors and naturally operate in the `6–9` digit regime—a property of the $10^{-15}$ numerical-synthesis problem rather than a deficiency of Operon.
- **Exploratory Budget & Engine Sensitivity on `exp2` (`figs/trial_sota_new/CERTIFIED_HV_TRIAL.json`, all 100% `TaylorModel`-certified):** Increasing `Operon` to its `10^8`-evaluation cap (`561–724s` actual wall time, `N = 3` seeds `200..202`) yields `61.41` raw / **`64.05`** polish Cert HV (`8.12–8.27` peak digits—confirming plateau vs `67.64` at `300s`). Single-seed `300s` probes of **`PySR` (`Float64`, `s200`)** (`54.45` raw / **`61.88`** polish, `10/10` certified, `8.3` peak dig) and **`eggp` (`s200`)** (`37.12` raw / **`48.87`** polish, `8/8` certified, `5.6` peak dig) independently reinforce the same ~`6–9` digit plateau across general-purpose SR frameworks.
