# Table 2 — External SOTA Context (`AN0`, `Operon`) & Fair Static Baselines (`full_nm`, `polish_300s`)

> **Interpretation Guardrails:**
> 1. **Metric consistency:** Our primary metric is **Full-Front `TaylorModel` Certified HV (`Cert HV`)**. Below we report `Raw` and `Cert` explicitly with separate `Min–Max` bounds so raw and certified values are never conflated.
> 2. **External SR context:** Small-budget `AN0 8acf6c8` (`300s × 8` CPU, ~5 orders of magnitude below the ICML 2026 paper's ~6,000 core-days) and general-purpose symbolic regression engines (`Operon 0.6.1` in both `float32` and native `float64`) are reported as **empirical context for the problem regime**, *not* as claims of algorithmic superiority over general SR frameworks designed for noisy/empirical parsimony rather than $10^{-15}$ numerical library synthesis.

---

## 1. Op-by-Op `exp2` (`f64`, `c = 7..16`): Certified-Only `PULSE-Ray` Front vs Published `AN0`

Under the primary **Certified HV** metric (excluding any front point that fails `TaylorModel`), `PULSE-Ray` (`Med Cert HV = 129.14`, **97.3%** of AN0's `132.67`, `Min–Max 111.49–134.48`) **does not surpass published `AN0` at any operation count $c \in [7, 16]$**:

| Cost $c$ | `PULSE-Ray f64` **Certified-Only** Med (Min–Max) | `PULSE-Ray f64` Raw Med *(incl. uncertified)* | `AN0` Published (`c <= 10`, flat after 10) | **Cert Diff (`PULSE-Ray − AN0`)** |
|---:|---:|---:|---:|---:|
| 7 | 8.27 (7.76–9.25) | 8.27 | **9.08** | -0.81 |
| 8 | 8.97 (7.76–10.08) | 8.97 | **10.88** | -1.91 |
| 9 | 11.52 (8.97–12.85) | 11.52 | **12.68** | -1.16 |
| 10 | 13.50 (11.89–14.42) | 13.50 | **14.29** | -0.79 |
| 11 | 14.26 (11.89–14.49) | 14.26 | **15.05** | -0.79 |
| 12 | 14.87 (11.89–14.90) | 14.87 | **15.05** | -0.18 |
| 13–16 | **14.87** (11.89–14.90) | 15.35 *(0/10 certified at `c=13`)* | **15.05** | **-0.18** |

*Note: AN0's `HV(7..16) = 132.67` extends its 10-op program (`14.29` / `15.05` digits) flat across `c = 11..16`. The `+0.30` digit raw advantage at `c = 13..16` (`15.35` vs `15.05`) disappears completely under `TaylorModel` certification because the `c = 13` CF peak contains an interior removable denominator zero (`v1 = x - 0.4757`, which fails under `-ffast-math` or non-IEEE reordering).*

---

## 2. Fair Static & Equal-Budget (`300s`) Polish Baselines (`baseline/fair_static_baselines.py`)

| Regime (`2^x`) | `screen_only` Raw / **Cert** | `full_nm` Raw / **Cert** | `polish_300s` Raw / **Cert** (`300s`) | `PULSE-Ray` (`N=10`) **Raw** (Min–Max) | `PULSE-Ray` (`N=10`) **Cert** (Min–Max) | `Best Classical` (Valid Cert) |
|---|---:|---:|---:|---:|---:|---:|
| `exp2_wide` (`f64`) | 87.22 / — | 87.69 / **21.54** *(fail `7..16`)* | 87.89 / **21.55** *(fail `7..16`)* | **91.68** (`89.48–96.91`) | **90.53** (`86.20–95.83`) | 78.15 |
| `exp2` (`f64`) | 117.10 / — | 126.03 / **45.99** *(fail `6..13`)* | 127.57 / **45.99** *(fail `6..13`, `4,208` evals)* | **132.31** (`129.13–136.39`) | **129.14** (`111.49–134.48`) | 113.26 |
| `exp2` (`106-bit dd`) | 139.59 / **87.27** *(fail `6..13`)* | 139.59 / **87.28** *(fail `6..13`)* | 139.60 / **87.29** *(fail `6..13`, `1,480` evals)* | **144.73** (`143.81–151.81`) | **143.16** (`137.83–150.95`) | 103.88 *(Padé-0)* |

### Key Findings from Fair Static Comparison (Raw vs Cert)
1. **Raw HV lift over `polish_300s` (`300s`):** `PULSE-Ray` adds **`+3.79` (`exp2_wide`), `+4.74` (`exp2 f64`), and `+5.13` (`exp2 dd`)** Raw HV (`10/10` raw seeds, `p_Holm(m=3) = 0.0059`).
2. **Cert-vs-Cert collapse of ALL unguarded static CF baselines (`21.55` / `45.99` / `87.29`):** Standard Chebyshev-centered Euclidean CF (`cf_core`) places the innermost partial denominator at `v1 = x - mid` (`x - 3.996` on `[0, 8]`, `x - 0.5` on `[0, 1]`), creating an interior zero at nearly every op count `c = 6..16`. Crucially, **300s of continuous LM+Lawson+jitter polishing (`polish_300s`) cannot fix this structural pole** (`21.55 / 45.99 / 87.29` Cert HV, identical to `full_nm` `21.54 / 45.99 / 87.28` and `screen_only_ray_cf_dd` `87.27`). Structural GP mutation in `PULSE-Ray` mutates away the midpoint shift (e.g., to `c1 / x`), retaining **`90.53` / `129.14` / `143.16` Cert HV** (`+68.98 / +83.15 / +55.87` Cert HV over `polish_300s`, `10/10` seeds, `p_Holm(m=3) = 0.0059`, and `+12.38` above pole-filtered `Best Classical` `78.15` on `exp2_wide`).
3. **Exp2 `f64` Cert min reconciliation:** `exp2` `Cert HV` has `min = 111.49` (`s205 = 112.33`, `s209 = 111.49`), which matches **`8/10`** wins vs `Best Classical 113.26` in Table 1 (`p_sign = 0.1094`). Note that if a pole-aware classical CF pipeline filtered removable zeros upfront, the remaining gap vs uncertified `polish_300s` Raw (`127.57`) is modest (`+1.57` HV).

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
