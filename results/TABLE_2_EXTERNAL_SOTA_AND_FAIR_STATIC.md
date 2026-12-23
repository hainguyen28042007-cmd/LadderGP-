# Table 2 — External SOTA Context (`AN0`, `Operon`) & Fair Static Baselines (`full_nm`, `polish_300s`)

> **Interpretation Guardrails:**
> 1. **Metric consistency:** Our primary metric is **Full-Front `TaylorModel` Certified HV (`Cert HV`)**. Below we report `Raw` and `Cert` explicitly with separate `Min–Max` bounds so raw and certified values are never conflated.
> 2. **External SOTA caveats:** Small-budget `AN0 8acf6c8` (`300s × 8` CPU, ~5 orders of magnitude below the ICML 2026 paper's ~6,000 core-days) and `Operon 0.6.1` (internal `float32` ~7-digit precision ceiling) are reported as **empirical context**, *not* as claims of equal-precision or equal-compute search superiority.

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

| Regime (`2^x`) | `screen_only` Raw | `full_nm` Raw / **Cert** | `polish_300s` Raw (`300s`) | `PULSE-Ray` (`N=10`) **Raw** (Min–Max) | `PULSE-Ray` (`N=10`) **Cert** (Min–Max) | `Best Classical` (Valid Cert) |
|---|---:|---:|---:|---:|---:|---:|
| `exp2_wide` (`f64`) | 87.22 | 87.69 / **21.54** *(fail `7..16`)* | 87.89 (`3,016` evals) | **91.68** (`89.48–96.91`) | **90.53** (`86.20–95.83`) | 78.15 |
| `exp2` (`f64`) | 117.10 | 126.03 / **45.99** *(fail `6..13`)* | 127.57 (`3,395` evals) | **132.31** (`129.13–136.39`) | **129.14** (`111.49–134.48`) | 113.26 |
| `exp2` (`106-bit dd`) | 139.59 | 139.59 / **87.28** *(fail `6..13`)* | 139.60 (`933` evals) | **144.73** (`143.81–151.81`) | **143.16** (`137.83–150.95`) | 103.88 *(Padé-0)* |

### Key Findings from Fair Static Comparison (Raw vs Cert)
1. **Raw HV lift over `polish_300s` (`300s`):** `PULSE-Ray` adds **`+3.79` (`exp2_wide`), `+4.74` (`exp2 f64`), and `+5.13` (`exp2 dd`)** Raw HV (`10/10` raw seeds, `p_Holm(m=3) = 0.0059`).
2. **Why `full_nm` Cert HV collapses (`21.54` / `45.99` / `87.28`):** Standard Chebyshev-centered Euclidean CF (`cf_core`) places the innermost partial denominator at `v1 = x - mid` (`x - 3.996` on `[0, 8]`, `x - 0.5` on `[0, 1]`), creating an interior zero at nearly every op count `c = 6..16`. Because `full_nm` keeps only the single lowest-raw-error structure per `c` without structural mutation, its unguarded CF front fails `TaylorModel`. In contrast, GP in `PULSE-Ray` structurally mutates away the midpoint shift (e.g., `c1 / x` on `exp2_wide`), achieving **`90.53` Cert HV** vs `78.15` pole-filtered `Best Classical` (`10/10` seeds) and **`143.16` Cert HV** on `exp2 dd`.
3. **Exp2 `f64` Cert min reconciliation:** `exp2` `Cert HV` has `min = 111.49` (`s205 = 112.33`, `s209 = 111.49`), which matches **`8/10`** wins vs `Best Classical 113.26` in Table 1 (`p_sign = 0.1094`). On `exp2 f64`, `PULSE-Ray Cert` (`129.14`) vs `polish_300s Raw` (`127.57`) is only `+1.57` HV (and `s205, s209` fall below `127.57` after certification).

---

## 3. External SR Context Benchmarks (`300s × 8` CPU, `seeds 200..204`, `N = 5`)

| Target (Window) | `PULSE-Ray` (`Cert`, `N=10`) | `AN0` Published (~6,000 core-days) | `AN0 8acf6c8` Small-Budget Context (`300s×8`, `N=5`) | `Operon 0.6.1` (`float32` Core) Raw | `Operon 0.6.1` (`float32` Core) +$L_\infty$ Polish |
|---|---:|---:|---:|---:|---:|
| `exp2` (`7..16`) | 129.14 | **132.67** | 12.11 / 12.11 *(max_ops 3–4)* | 65.01 | 67.64 |
| `exp2_wide` (`7..16`) | **90.53** | — | 1.27 / 1.27 *(max_ops 4–5)* | 9.58 | 18.76 |
| `cos` (`7..16`) | 111.79 | 113.33 open / 110.63 closed | *N/A (not in `8acf6c8`)* | 40.18 | 40.67 |
| `erf` (`5..16`) | **77.75** | *(1 printed 5-op point only)* | 5.53 / 9.02 *(max_ops 3–6)* | 36.54 | 37.14 |
| `tanh` (`7..16`) | **129.15** | — | *N/A (not in `8acf6c8`)* | 27.23 | 49.72 |

- **Caveat on `AN0 8acf6c8` (`300s × 8`):** Unmodified DeepMind binary compiled in WSL2 (`baseline/run_an0_official.py`). Increasing `parent_population_size` from `5` to `32` + `use_elitism: true` on `exp2 s200` (`3,530` evals) still produced `12.11` (`max_ops = 3`). This documents that JAX JIT + from-scratch CMA-ES cannot scale down by $10^5\times$ to `300s × 8` CPU; it should **not** be read as search superiority over AN0.
- **Caveat on `Operon 0.6.1` (`pyoperon`):** Executed at `pop=1000, LM=25, 8 threads, 300s` (`baseline/run_external.py`). Post-hoc stripping of Operon's mandatory linear scaling wrapper (`a + b*(...)`) changed HV by `+0.00` on 4/5 targets (`+1.95` on `erf`). Because `pyoperon`'s C++ engine evaluates in `float32` (~7-digit ceiling), the `40–79` HV gap primarily reflects **arithmetic precision and tree/L2 design**, not an equal-precision search comparison.
