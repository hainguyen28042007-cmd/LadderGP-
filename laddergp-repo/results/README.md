# Saved Experiment Results

All experimental results across the repository are consolidated into a single authoritative master report and clean artifact layout:

## Master Report (Single Source of Truth)
- [`MASTER_SUMMARY.md`](MASTER_SUMMARY.md): Consolidated Markdown report covering all project sections — 7/7 standard targets (`10 seeds × 300s`), `600s` budget scaling (`exp2` `N=5`, `cos` `N=3`), Wide-Domain Stress Test (`exp2_wide`, `cos_wide`), matched `N=5` `LadderGP-seeded` ablation, 19-run `N=10` Component Ablations (`--no-lm`, `--no-lawson`, `--no-race`, `--no-fp`, `--no-pullback`), Priority 1 `106-bit double-double` `exp2` >10 ops (`mpmath 60-dig`-verified), 5-family Human-Crafted Baselines across 9 targets + full taxonomy, `AutoNumerics-Zero` 23 Appendix D programs + `Table 2`, `k>0` diagnostics, and degree-10 Taylor Model interval proofs + `float64` ULP verification.
- [`LadderGP_Master_Summary_GECCO2027.pdf`](LadderGP_Master_Summary_GECCO2027.pdf): Publication-ready PDF edition of the consolidated Master Report with embedded comparative and Pareto figures.
- [`exp2_dd_comparison.png`](exp2_dd_comparison.png): Extended-precision `106-bit double-double` Pareto front plot (`exp2` `1..16 ops`, testing H3 > 10 ops).

*(Individual batch summary tables generated during intermediate runs can always be regenerated on demand via `scripts/analyze_10seeds.py`, `scripts/run_component_ablation.py`, and `scripts/run_exp2_dd.py`.)*

## Multi-Seed Raw Artifacts (`seed_fronts/` & `combined/`, ignored by Git)
- **7/7 Standard Targets (`10 seeds × 300s`):** `exp2_{zk,noamp}_300s_10s`, `cos_{zk,noamp}_300s_10s`, `erf_{zk,noamp}_300s_10s`, `tanh_{zk,noamp}_300s_10s`, `log1p_{zk,noamp}_300s_10s`, `bessel_{zk,noamp}_300s_10s`, `airy_{zk,noamp}_300s_10s` (`cmax=20` for `airy`)
- **Wide-Domain Stress Test (`10 seeds × 300s`):** `exp2_wide_{zk,noamp}_300s_10s`, `cos_wide_{zk,noamp}_300s_10s`
- **Theory-Guided Ablation (`5 seeds × 300s`):** `exp2_tg_300s_5s`, `cos_tg_300s_5s`, `tanh_tg_300s_5s` (`LA=4`), `log1p_tg_300s_5s`, `exp2_wide_tg_300s_5s`
- **Component Ablations (`19 runs × 5 seeds × 300s`):** `{exp2,cos,erf,exp2_wide}_abl_{nolm,nolawson,norace,nofp}_300s_5s`, `{exp2,cos,exp2_wide}_abl_nopullback_300s_5s`
- **Extended Precision `dd` (`5 seeds × 300s`):** `exp2_{zk,noamp}_dd_300s_5s`
- **Matched `600s` Runs:** `exp2_{zk,noamp}_600s_5s` (5 seeds), `cos_{zk,noamp}_600s_3s` (3 seeds)
