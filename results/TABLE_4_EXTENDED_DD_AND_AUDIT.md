# Table 4 — Extended Precision (`106-bit dd`), `ns/eval` Overhead, `TaylorModel` Audit & Slope Law H4

## 1. Extended-Precision Regime: `exp2` in `106-bit dd` (`seeds 200..209`, `N = 10`)

> **Important Separation Rule:** Because each `106-bit dd` operation costs **11.9×–44.0×** more wall-clock time than `float64` (and `16.0×` on the identical `pulse_ray_cf dd` AST), `HV_dd` is **never** compared directly against `float64` `AN0` (`132.67`). Projected to `f64`, `pulse_ray_cf dd` (`127.42`) trails `AN0` (`132.67`); its contribution lies strictly in the extended-precision region (`> 10` ops, up to `18.50` certified digits).

| Method (`exp2 dd`, `7..16`) | Med `Raw HV_dd` | Med `Cert HV_dd` | Projected `HV_f64` | Max Dig | `ns/eval` (`f64` $\to$ `dd`) | Overhead (`dd/f64`) | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **`pulse_ray_cf dd`** (`N=10`) | **144.73** (143.81–151.81) | **143.16** | 127.42 | **18.50** | 80.9 $\to$ 1,295.7 | **16.0×** | 10/10 inherit 15-op `18.50`-dig certified peak; GP lifts `7..14` ops |
| **`polish_300s_pf dd`** (`N=5`, pole-filt.) | 133.01 | **133.01** *(133.00–133.14, 0 fail)* | 117.14 | 18.50 | — | — | Strongest static Cert control (`624–764s`; **`+10.16` Cert lift** for `PULSE-Ray`, MWU `p_Holm=0.0020`, $\delta=+1.000$) |
| `polish_300s dd` (unfiltered, `300s`) | 139.60 | **87.29** *(fail `6..13`)* | 123.12 | 18.50 | — | — | `1,065` evals (`ext=592`) / `300.3s` (`+5.13` raw vs `PULSE-Ray`; collapse reflects missing pole filter) |
| `screen_only_ray_cf_dd` | 139.59 | **87.27** *(fail `6..13`)* | 123.12 | 18.50 | 83.1 $\to$ 1,601.5 | **19.3×** | Strongest static minimax+CF+S&S baseline in `dd` (unguided CF fails `6..13`) |
| `pulse_noscreen_cf dd` (`N=10`) | 132.28 | 127.15 | 125.48 | 17.81 | 85.8 $\to$ 1,342.2 | **15.7×** | `+16.01` Cert HV in `dd`, only `+1.94` in `f64` |
| `flat_clean dd` (`N=10`) | 120.41 | 120.14 | 117.86 | 15.25 | 83.5 $\to$ 997.0 | **11.9×** | From-scratch flat GP in `dd` |
| `legacy dd` (no-Lawson, `N=10`) | 119.55 | 119.55 | 110.72 | 17.39 | 18.7 $\to$ 823.0 | **44.0×** | Legacy joint search with Lawson disabled |
| `C4 Padé-CF dd` | 103.88 | — | — | 17.96 | — | — | Padé-at-0 only (no minimax polish) |

*(For reference, `exp2_f64_pulse_ray_cf` and `exp2_wide_f64_pulse_ray_cf` run at `21.5 ns/eval` and `18.9 ns/eval` in `f64`.)*

---

## 2. Removable Continued-Fraction Singularity Audit (`TaylorModel` vs `mpmath` & Dense `f64`)

- **100% Certified Peak Programs (`best_program`):** `exp2_dd_pulse_ray_cf` (`10/10` PASS, certified interval bound **`18.50` digits**), `erf` (`20/20`), `tanh` (`20/20`), `screen_only_flat_cf` (`7/7` non-`sqrt`).
- **Peak CF Programs Failing Interval Certification (`best_program`):** `exp2_f64_pulse_ray_cf` (`0/10`), `exp2_wide_f64_pulse_ray_cf` (`0/10`), `cos_f64_pulse_ray_cf` (`3/10`).
- **Direct Root Cause Verification (`exp2 s200` `c=13`, root `0.47568291779358257`; `exp2_wide s200` `c=16`, root `3.962711578933192`):**
  - **`mpmath (dps=60)` at `root ± 1e-3, 1e-6, 1e-9, 1e-12`:** relative error stays constant at `3.875e-19` (`18.41` dig) and `4.098e-16` (`15.39` dig) $\implies$ mathematically **removable singularity** of an intermediate CF partial denominator (`v1 = x + c1`).
  - **Dense `float64` window (`root ± 1e-6`, step `1e-9`, plus `±1e-12, ±1e-14, ±1e-15, 0.0`):** `n_nonfinite = 0` on both, max finite error `3.194e-16` (`15.50` dig) and `2.734e-15` (`14.56` dig) because IEEE-754 `c2 / 0.0 = +inf -> c4 / (+inf) = 0.0` cancels cleanly.
  - **Methodological & Deployment Implication:** Relying on IEEE-754 `c2 / 0 = inf -> c4 / inf = 0` is a real deployment hazard (it breaks under `-ffast-math`, aggressive compiler reordering, or non-IEEE GPU execution), and interval arithmetic (`TaylorModel`) cannot pass through `1/0` (identical to AN0's 9-op `cos` program at `x ≈ 1.0535`). Therefore, **Full-Front Certified HV** (`Table 1`) is enforced as the primary metric across all claims.

---

## 3. Post-Hoc Ray Slope Consistency Law (H4) & Domain × Precision Crossover

For a rational core of type $(n,m)$ (local order $q = n + m + 1$) and an amplifier with contraction factor $\beta$, op cost $|A|$, and derivative amplification exponent $\alpha_{\text{amp}}$, Padé truncation + squaring error analysis gives the post-hoc slope consistency relation:
$$s_{\text{ray}}(q, \beta, |A|, \alpha_{\text{amp}}) = \frac{(q - \alpha_{\text{amp}})\log_{10}(\beta)}{|A|} \quad [\text{digits/op}].$$
- **5-op `(2,2)` CF core ($q=5, \beta=2, |A|=1, \alpha_{\text{amp}}=1$):** predicts `1.2041` dig/op; measured on `200..209` as `1.199–1.202` (median step `1.204`, within `0.1%`, $R^2 = 1.0000$).
- **7-op `(3,3)` core ($q=7$):** predicts `1.8062` dig/op; measured on the two highest-HV `200..209` runs as `1.749` (`exp2_wide s204`, `-3.2%`) and `1.782` (`exp2_dd s203`, `-1.3%`), matching within `1–3%`.
- **Empirical Domain × Precision Crossover (`2^x` on `[0, R]`, `c = 7..16`, `verify_slope_law_h4.py`):**
  - `f32`: `+0.00` HV gain on `[0, 0.5]`; amplification only beats flat for $R \ge 4$ (`+10.18 -> +40.15` HV).
  - `f64`: amplification advantage grows smoothly from `+4.75` (`[0, 0.5]`) to `+65.04` (`[0, 8]`).
  - `dd106`: amplification dominates even on narrow `[0, 0.5]` (`+36.48`) and `[0, 1]` (`+42.28`).
