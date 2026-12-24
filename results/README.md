# Saved Experiment Results (`GECCO 2027` — `PULSE-Ray` & Historical `PULSE`)

All results are organized into separate, dedicated categories so each claim can be audited independently. Raw per-seed JSON archives (`figs/confirm_200_209/`, `results/st_*`) are ignored by `.gitignore`; all summary tables below are generated directly from verified runs.

## 1. Untouched Confirmation Study (`PULSE-Ray` Frozen at `7422ec0`, Tag `freeze-200-209`, `seeds 200..209`)
- **[`TABLE_1_MAIN_9TARGETS_F64_200_209.md`](TABLE_1_MAIN_9TARGETS_F64_200_209.md):** Complete **9/9 `float64` targets** (`N=10`, `300s × 8` CPU), comparing `pulse_ray_cf`, `pulse_noscreen_cf`, `flat_clean`, `legacy`, and `Best Classical` using both **Raw HV** and **Full-Front `TaylorModel` Certified HV** (`410` certified fronts), with `mannwhitneyu(method="exact")` and step-down Holm (`m=9`). Includes honest negative results on `log1p`, `bessel`, and `cos` certification.
- **[`TABLE_2_EXTERNAL_SOTA_AND_FAIR_STATIC.md`](TABLE_2_EXTERNAL_SOTA_AND_FAIR_STATIC.md):** Certified-only op-by-op `exp2` comparison against certified published `AN0`; **fair static controls** (`screen_only`, `full_nm`, `polish_300s`, and pole-filtered **`polish_300s_pf`** across all 8 certifiable regimes, Holm `m=8`, plus `log1p` `x·R(x)` root-cause analysis); and external SR context (small-budget official `AN0 8acf6c8`, **`Operon 0.6.1`** `f32` vs native `f64`, plus exploratory `Operon 10^8`, `PySR Float64`, and `eggp` probes).
- **[`TABLE_3_CLASSICAL_INDEPENDENT_F64.md`](TABLE_3_CLASSICAL_INDEPENDENT_F64.md):** Standalone independent classical approximation suite (`C1` Taylor, `C2` Minimax CF, `C3` Chebyshev/AAA, `C4` S&S) sharing zero code with `pulse.py`/`screen.py`, pole-filtered via `TaylorModel` across all 9 `f64` targets + `exp2 dd`.
- **[`TABLE_4_EXTENDED_DD_AND_AUDIT.md`](TABLE_4_EXTENDED_DD_AND_AUDIT.md):** Separated **106-bit `dd` extended-precision** study on `exp2`, vectorized `ns/eval` execution overhead (`11.9×–44.0×`), direct `mpmath (dps=60)` & dense `f64` verification of removable CF singularities, and **Ray Slope Law (H4)** + domain × precision crossover map.
- **[`ANALYSIS_H4_APRIORI_AND_AN0_DAG.md`](ANALYSIS_H4_APRIORI_AND_AN0_DAG.md):** Pre-registered *a priori* H4 verification (`edd0851`) on `cos` ($|A|=3, \alpha_{\text{amp}}=2$) and `tanh` ($|A|=4, \alpha_{\text{amp}}=1$) (`12/12 PASS` within `0.01–1.37%`) plus algebraic & representational analysis of AN0's 7-op shared-DAG core (`u = x + c3/x`: palindromic `(4,4)` rational in 7 DAG ops, `9.20×` smaller $|x^7|$ error than `[3/3]` Padé, `79`-op tree blowup at `c=10`).

## 2. Initial / Historical Algorithm Results (`PULSE` Horner, `Legacy`, `FlatGP`, `AOS` on `seeds 100..109`)
- **[`TABLE_0_INITIAL_PULSE_100_109.md`](TABLE_0_INITIAL_PULSE_100_109.md):** Concise overview of the initial `PULSE` (Horner) 9-target results on `seeds 100..109` and the diagnostic progression to `PULSE-Ray` (`200..209`).
- **[`SUMMARY_SEARCH_TECHNIQUES_300s.md`](SUMMARY_SEARCH_TECHNIQUES_300s.md):** Full original statistical report for `seeds 100..109` (`pulse`, `flat`, `legacy`, `full` AOS, `screen_only`, and initial ablations).
- **[`AUDIT_POLES_PULSE.md`](AUDIT_POLES_PULSE.md):** Original `TaylorModel` pole audit across `197` initial `PULSE` ASTs (`195/197 = 99.0%` pole-free).

## 3. Legacy Baselines Archive
- **[`baselines/`](baselines/):** Earlier human-crafted baselines ([`HUMAN_BASELINES_SUMMARY.md`](baselines/HUMAN_BASELINES_SUMMARY.md)) and earlier external baseline summaries ([`EXTERNAL_BASELINES_SUMMARY.md`](baselines/EXTERNAL_BASELINES_SUMMARY.md)).
