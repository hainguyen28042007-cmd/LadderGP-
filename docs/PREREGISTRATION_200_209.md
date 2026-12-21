# Pre-Registration & Algorithm Freeze Record (`seeds 200..209`, GECCO 2027)

- **Date frozen:** 2026-12-21
- **Git branch:** `exp/pulse-ray-dev`
- **Frozen algorithm commit:** `7422ec0` (`WIP: Add PULSE-Ray, Euclidean CF seeds, 106-bit dd Stage-2 screening, and controls`)
- **Rule:** Because Batch 1 (`exp2_wide` `f64` and `exp2` `106-bit dd` on `seeds 200..209`) has been observed, **no changes to the PULSE-Ray search algorithm, screening, portfolio selection, or seed generation** are permitted for the remaining `200..209` runs (Batch 2 & Batch 3). Any future algorithmic change must be evaluated on a brand-new seed set (`300..309`).

## 1. Frozen Method Under Evaluation
- **Method:** `pulse_ray_cf` (`--mode pulse --K 6 --ray --seed-style cf`, with `--precision f64` as the primary benchmark regime and `--precision dd` as a separate extended-precision regime).
- **Budget:** `300s × 8 workers` (`--jobs 1`), BLAS threads pinned to `1`, Windows sleep disabled, `--plot-seeds` + `--resume` enforced.
- **Unseen test evaluation:** `100,001`-point unseen test grid (`f64` primary; `106-bit dd` with `mpmath dps=60` reference for `dd`), window `7..16` (and `10..20` for `airy`), uniform `TaylorModel` (`DEG=10, dps=60`) pole check on the 7 non-`sqrt` targets (`bessel`/`airy` reported honestly as not covered by `TaylorModel`).

## 2. Pre-Registered Statistical Families (Holm–Bonferroni Step-Down)
All Holm corrections enforce step-down monotonicity (`p_Holm[i] = max(p_Holm[i-1], min(1, p_raw[i] * (m - i)))`):

1. **Primary Static Gate (`m = 2`, already evaluated on Batch 1 `200..209`):**
   - `pulse_ray_cf` (`N=10`) vs deterministic `screen_only_ray_cf` on `exp2_wide` (`f64`) and `exp2` (`dd`).
   - Test: exact two-sided one-sample Wilcoxon signed-rank (and exact sign test).
   - Observed result: `10/10` wins on both (`p_raw = 2/1024 = 0.00195`), **`p_Holm(m=2) = 0.0039` on BOTH -> PASS**.
2. **Internal Ablation Families on 9 `f64` targets (`m = 9` per control):**
   - `pulse_ray_cf` (`N=10`) vs `pulse_noscreen_cf` (`N=10`), vs `flat_clean` (`N=10`), vs `legacy` (`N=10`).
   - Test: exact two-sided Mann–Whitney U + Cliff's $\delta$ + Holm (`m = 9` per family).
3. **External SOTA SR Families (`5 targets × 5 seeds` vs `10 seeds`):**
   - Competitors: `AutoNumerics-Zero` (ICML 2026), `Operon` (`pyoperon`, GECCO 2020 Companion), `iMCTS-SR` (`MCTS-4-SR`, NeurIPS 2025; fallback `GP-GOMEA`/`PySR`).
   - Targets: `exp2`, `cos`, `erf`, `exp2_wide`, `tanh`.
   - Dual $L_\infty$ rescoring: (a) raw front on unseen $L_\infty$, (b) $L_\infty$ minimax polish on fixed AST structure.
   - Test: two-sided Mann–Whitney U + Cliff's $\delta$, Holm **`m = 15`** (primary joint family) and **`m = 5`** (per-competitor secondary family).
4. **Deterministic Classical Envelope Family (`m = 9`):**
   - `pulse_ray_cf` (`N=10`) vs best pole-free classical envelope `Best Classical (Valid)` (`C1–C4`) on 9 `f64` targets.
   - Test: exact two-sided sign test + Holm (`m = 9`), plus win-rate reporting. Note: on `exp2_wide` and `exp2 dd`, `screen_only_ray_cf` (`87.22` / `139.59`) is treated as the strongest minimax+CF+S&S classical instantiation, whereas standalone `C4_dd` (`103.88`) is explicitly labeled Padé-at-0 without minimax.

## 3. Pre-Registered Hypotheses vs Post-Hoc Analyses

### Pre-registered (for Batch 2/3 & External SOTA)
- **H1:** `pulse_ray_cf` achieves higher median HV than `Operon` and `iMCTS-SR` on a majority of the 5 SOTA targets (falsified if `Operon` ties/wins on flat-optimal targets `cos`, `erf`, `tanh`).
- **H2:** On `cos`, `erf`, `tanh`, `pulse_ray_cf` and `Operon` are close (falsified by large significant gaps in either direction).
- **H3:** On `exp2` and `exp2_wide`, `pulse_ray_cf` clearly outperforms data-driven SR baselines (falsified if `C4` or equal-budget `AN0` dominates).
- **H5:** Independent classical `C2` (minimax) and `C4` (S&S) are the hardest baselines on multiple targets (already partially confirmed on `cos`/`bessel`, while `pulse_ray_cf` beats them on `exp2_wide` and `exp2 dd`).
- **H7:** Amplification provides an independent HV gain over flat search with identical CF seeds (`pulse_noscreen_cf`): confirmed cleanly in `f64` on `exp2_wide` (`+31.80`, `10/10`, $\delta=+1.000$) and in the `dd` regime on `exp2 dd` (`+12.45` in `dd`; `+1.94` when projected to `f64`).

### Post-hoc Analyses (explicitly labeled as post-hoc, NOT pre-registered)
- **H4 (Post-hoc — Ray Slope Law):** $s_{\text{ray}}(q, \beta, |A|, \alpha_{\text{amp}}) = (q - \alpha_{\text{amp}})\log_{10}(\beta)/|A|$, where $q = n + m + 1$ for rational core $(n, m)$ and $\alpha_{\text{amp}}$ is the analytic derivative amplification exponent (`1` for $y^2/y^4$, `2` for $2y^2-1$ near $y=1$). Matches empirical `200..209` slopes to within `0.1%` for 5-op cores (`1.204` vs `1.2041`) and within `1–3%` for 7-op cores (`1.749`/`1.782` vs `1.8062`).
- **Freeze decision (formerly H6):** No further algorithmic components (e.g., `extreme-bandit`) will be added after commit `7422ec0`.

## 4. Reporting Discipline Rules
1. **Separate `f64` and `dd` tables:** Never place `HV_dd` alongside `AN0`'s `f64` HV (`132.67`); report `dd` as a separate extended-precision study with measured `ns/eval` cost per op and `legacy dd (no-lawson)` explicitly labeled.
2. **Honest `c <= 10` comparison vs AN0:** Explicitly state in the executive summary that for `c = 7..10` on `exp2`, AN0's 7-op shared-DAG core (`u = x + c3/x`) remains `1.5–2.4` digits ahead (`14.29` vs `11.83`).
3. **AN0 `cos` domain reporting:** Report both closed `[0, pi/2]` (`110.63`) and open `(0, pi/2]` (`113.33`, matching the AN0 paper), noting that `cos` 15/17 ops divide by `0.5*x^2` at `x=0` and `cos` 9 ops has an interior removable zero `x^2 - 1.1099` (`TaylorModel` cannot certify, rather than claiming a true non-removable pole).
