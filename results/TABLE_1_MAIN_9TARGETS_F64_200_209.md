# Table 1 — Main 9-Target Confirmation (`float64`, Untouched `seeds 200..209`, `N = 10`)

- **Frozen algorithm commit:** `7422ec0` (evaluation freeze tag: `freeze-200-209` at `f7a7eb2`)
- **Pre-registration:** [`docs/PREREGISTRATION_200_209.md`](../docs/PREREGISTRATION_200_209.md)
- **Budget:** `300s × 8` CPU workers per run (`410` total seed fronts certified across `9` `f64` targets + `exp2 dd`)
- **Primary Metric:** Full-Front **TaylorModel Certified HV** (`DEG=10, dps=60`, excluding any front point failing interval certification; `bessel`/`airy` reported as Raw HV since `TaylorModel` does not cover `sqrt`)
- **Statistics:** Exact two-sided Mann–Whitney U (`scipy.stats.mannwhitneyu(..., method="exact")`), exact two-sided sign test (`binomtest`), Cliff's $\delta$, and step-down Holm–Bonferroni across all $m = 9$ targets.

## 1. Full-Front Raw HV vs TaylorModel Certified HV (9/9 `f64` Targets, `N = 10`)

| Target (Window) | Metric | `pulse_ray_cf` (Raw $\to$ **Cert**) | `pulse_noscreen_cf` (Cert) | `flat_clean` (Cert) | `legacy` (Cert) | `Best Classical` (Valid) | `pulse_ray_cf` Front Pts Passed / Checked |
|---|---:|---:|---:|---:|---:|---:|---:|
| `exp2_wide` (`7..16`) | Cert HV | 91.68 $\to$ **90.53** | 59.74 | 54.80 | 51.55 | 78.15 | 152 / 170 |
| `exp2` (`7..16`) | Cert HV | 132.31 $\to$ **129.14** | 120.92 | 93.01 | 93.49 | 113.26 | 120 / 143 |
| `cos` (`7..16`) | Cert HV | 118.45 $\to$ **111.79** | 115.14 | 102.98 | 99.88 | **114.67** | 130 / 150 |
| `erf` (`5..16`) | Cert HV | 77.75 $\to$ **77.75** | 77.83 | 59.68 | 56.02 | 75.95 | 159 / 159 |
| `tanh` (`7..16`) | Cert HV | 129.15 $\to$ **129.15** | 129.37 | 109.15 | 68.41 | 126.47 | 134 / 134 |
| `cos_wide` (`7..16`) | Cert HV | 92.91 $\to$ **92.31** | 92.21 | 80.38 | 65.48 | 88.66 | 140 / 144 |
| `log1p` (`7..16`) | Cert HV | 74.25 $\to$ **74.25** | **83.04** | 82.91 | 63.03 | **90.92** | 141 / 141 |
| `bessel` (`6..16`) | Raw (`sqrt`) | **100.56** | 73.94 | **115.43** | 72.53 | **125.60** | N/A (`sqrt`) |
| `airy` (`10..20`) | Raw (`sqrt`) | **26.40** | 26.86 | **27.58** | 16.11 | 19.81 | N/A (`sqrt`) |

*(Note: On `exp2_wide`, `flat_post_ray_cf` achieved `58.78` Raw / `58.63` Cert HV, trailing `pulse_ray_cf` by `31.90` Cert HV, `10/10` separation.)*

## 2. Exact Nonparametric Tests (`pulse_ray_cf` vs Controls, `Holm m = 9`)

| Target | Metric | vs `noscreen_cf` (`p_exact`, `p_Holm`, $\delta$) | vs `flat_clean` (`p_exact`, `p_Holm`, $\delta$) | vs `Best Classical` (`wins`, `p_sign`, `p_Holm`) |
|---|---|---|---|---|
| `exp2_wide` | Cert HV | `1.08e-05`, **`9.74e-05`**, `+1.000` | `1.08e-05`, **`9.74e-05`**, `+1.000` | **10/10**, `0.0020`, **`0.0176`** |
| `exp2` | Cert HV | `2.32e-02`, `1.63e-01`, `+0.600` | `1.30e-04`, **`5.20e-04`**, `+0.920` | 8/10, `0.1094`, `0.2188` |
| `cos` | Cert HV | `2.18e-01`, `6.62e-01`, `-0.340` | `1.08e-05`, **`9.74e-05`**, `+1.000` | 2/10, `0.1094`, `0.2188` |
| `erf` | Cert HV | `5.24e-02`, `3.15e-01`, `-0.520` | `1.08e-05`, **`9.74e-05`**, `+1.000` | **10/10**, `0.0020`, **`0.0176`** |
| `tanh` | Cert HV | `6.30e-02`, `3.15e-01`, `-0.500` | `1.08e-05`, **`9.74e-05`**, `+1.000` | **10/10**, `0.0020`, **`0.0176`** |
| `cos_wide` | Cert HV | `1.00e+00`, `1.00e+00`, `+0.000` | `1.08e-05`, **`9.74e-05`**, `+1.000` | **10/10**, `0.0020`, **`0.0176`** |
| `log1p` | Cert HV | `3.89e-03`, **`3.11e-02`**, `-0.740` *(loss)* | `1.85e-02`, `5.56e-02`, `-0.620` | **0/10**, `0.0020`, **`0.0176`** *(loss)* |
| `bessel` | Raw (`sqrt`) | `1.65e-01`, `6.62e-01`, `+0.380` | `8.92e-02`, `1.05e-01`, `-0.460` | **0/10**, `0.0020`, **`0.0176`** *(loss)* |
| `airy` | Raw (`sqrt`) | `6.31e-01`, `1.00e+00`, `-0.140` | `5.24e-02`, `1.05e-01`, `-0.520` | **10/10**, `0.0020`, **`0.0176`** |

## 3. Honest Summary of Findings (Knowledge-Ladder Narrative)
- **Broadest contributor is CF seeding + GP (`noscreen_cf`), NOT screening/ray:** `pulse_ray_cf` beats `Best Classical` significantly on `5/9` targets (`exp2_wide`, `erf`, `tanh`, `cos_wide`, `airy`, `10/10`, `p_Holm = 0.0176`), but **`4` of those `5` wins (`erf`, `tanh`, `cos_wide`, `airy`) are equally achieved by `pulse_noscreen_cf`** (and `airy` is matched by `flat_clean = 27.58`).
- **Pull-back screening and ray-aware evolution act as a domain/precision specialist:** Statistically significant lift over `noscreen_cf` under `Cert HV` (`Holm m = 9`) is proven **only on `exp2_wide`** (`+30.79` Cert HV, `p_Holm = 9.74e-5`, $\delta = +1.000$) and in extended-precision **`exp2 dd`** (`+16.01` Cert HV, Table 4). On narrow `exp2 f64`, `+8.22` Cert HV (`p_raw = 0.0232`, $\delta = +0.600$) is **not** significant after Holm (`p_Holm = 0.163`).
- **Clear negative results (no "low-regret" or "zero-regret" claim):**
  - `log1p`: `pulse_ray_cf` (`74.25`) loses significantly to both `Best Classical` (`90.92`, `0/10`) and `pulse_noscreen_cf` (`83.04`, `p_Holm = 0.0311`, $\delta = -0.740$) because screening admits a false-positive weak `k = 1` ladder.
  - `bessel`: bimodal distribution (`65.22–123.28`, med `100.56`), trailing both `Best Classical` (`125.60`, `0/10`) and `flat_clean` (`115.43`).
  - `cos`: raw grid HV (`118.45`) exceeds `Best Classical` (`114.67`), but under `TaylorModel` Certified HV drops to `111.79` (`2/10` vs `114.67`, and `-3.35` vs `noscreen_cf 115.14`).

Reproduce from saved JSONs: `python experiments/compute_certified_hv.py --workers 8`
