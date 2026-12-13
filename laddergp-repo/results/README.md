# Saved Experiment Results

All experimental results across the repository are consolidated into a single authoritative master report and clean artifact layout:

## Master Report (Single Source of Truth)
- [`MASTER_SUMMARY.md`](MASTER_SUMMARY.md): Consolidated Markdown report covering every GECCO 2027 experiment — `7/7` standard targets (`10 seeds × 300s`), `600s` scaling, Wide-Domain Stress Test (`exp2_wide`, `cos_wide`), `LadderGP-seeded` ablation (`N=5`), 19-run `N=10` Component Ablations, `106-bit double-double` `exp2` (`300s K=6` `17.39` dig & `60s–1200s K=7` curve `18.55` dig), `cos` `106-bit dd` (`300s K=6`), `5` Human-Crafted Baseline families (`9/9` targets), Equal-Budget External Baselines (`AN0-CMAES`, `PyOperon raw/+f64`), `N=10` `k>0` diagnostics, and `DEG=10` Taylor Model (`mpmath.iv`, `dps=60`) proofs.
- [`LadderGP_Master_Summary_GECCO2027.pdf`](LadderGP_Master_Summary_GECCO2027.pdf): 4-page publication-ready PDF edition of the Master Report with embedded figures.

## Detailed Sub-Reports & Figures
- [`SUMMARY_EXP2_DD_CURVE.md`](SUMMARY_EXP2_DD_CURVE.md) & [`exp2_dd_time_curve.png`](exp2_dd_time_curve.png): `exp2` `106-bit dd` wall-clock HV trajectory (`60s, 150s, 300s, 600s, 900s, 1200s`; `K=7, 5 seeds`) and `16-op` `y^2048` combined front.
- [`SUMMARY_COS_DD.md`](SUMMARY_COS_DD.md) & [`cos_dd_comparison.png`](cos_dd_comparison.png): Optional second `106-bit dd` target `cos` (`300s, K=6, 5 seeds`) Pareto front comparison.
- [`exp2_dd_comparison.png`](exp2_dd_comparison.png): `exp2` `106-bit dd` `300s (K=6)` Pareto front plot vs `exp2_refit (mp60)` and Paper `≤10 ops`.
- [`DIAGNOSTICS_KPOS_CERTIFY.md`](DIAGNOSTICS_KPOS_CERTIFY.md): Exact `k > 0` usage ratio across `N=10` JSONs with `front_structures` + Taylor Model interval certification of main-run peaks.
- [`AUDIT_POLES_AND_DD.md`](AUDIT_POLES_AND_DD.md): Complete `POLE/FAIL` rate audit (`215/220 = 97.7%` pole-free, `5/220 = 2.3%` `POLE/FAIL`) across all saved `best_program` ASTs + full 5-seed `exp2 dd` (`300s` & `1200s`) AST table with paired `dd` vs `float64` ULP metrics and tightened `DEG=10` interval bounds.

## Multi-Seed Raw Artifacts (`seed_fronts/` & `combined/`, ignored by Git)
- **7/7 Standard Targets (`10 seeds × 300s`):** `{exp2,cos,erf,tanh,log1p,bessel,airy}_{zk,noamp}_300s_10s` (`cmax=20` for `airy`)
- **Wide-Domain Stress Test (`10 seeds × 300s`):** `{exp2_wide,cos_wide}_{zk,noamp}_300s_10s`
- **Matched `600s` Runs:** `exp2_{zk,noamp}_600s_5s` (5 seeds), `cos_{zk,noamp}_600s_3s` (3 seeds)
- **Theory-Guided Ablation (`5 seeds × 300s`):** `{exp2,cos,tanh,log1p,exp2_wide}_tg_300s_5s` (`LA=4` for `tanh`)
- **Component Ablations (`19 runs × 10 seeds × 300s` + earlier `5s` archives referenced by `certify_programs.py`):** `{exp2,cos,erf,exp2_wide}_abl_{nolm,nolawson,norace,nofp}_300s_{10s,5s}`, `{exp2,cos,exp2_wide}_abl_nopullback_300s_{10s,5s}`
- **Extended Precision `106-bit dd` (`5–10 seeds`):** `exp2_{zk,noamp}_dd_300s_5s` (`K=6`), `exp2_{zk,noamp}_dd_300s_h10s` (held-out `100..109`), `exp2_{zk,noamp}_dd_1200s_{5s,10s}` (`K=7`), `cos_{zk,noamp}_dd_300s_5s` (`K=6`)
- **Held-out Wide-Domain (`10 seeds` `100..109`):** `exp2_wide_{zk,noamp}_300s_h10s`
- **Equal-Budget External Baselines (`5 seeds × 300s`):** `{exp2,cos,erf,exp2_wide}_{an0_cmaes,pyoperon,pyoperon_polish}_300s_5s` (summaries in [`../baseline/results/EXTERNAL_BASELINES_SUMMARY.md`](../baseline/results/EXTERNAL_BASELINES_SUMMARY.md))
