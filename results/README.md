# Saved Experiment Results

All experimental results across the repository are consolidated into a single authoritative master report and clean artifact layout:

- `baselines/`: classical baseline reports, external baseline reports, summary
  JSON, and comparison plots, moved from the former `baseline/results/` folder.
- Per-run directories: generated seed fronts, combined fronts, and checkpoints.
  These raw run directories remain ignored by Git; the reports below and
  `baselines/` are retained.

## Master Report (Single Source of Truth)
- [`MASTER_SUMMARY.md`](MASTER_SUMMARY.md): Consolidated formal LaTeX-structured Markdown report covering every GECCO 2027 experiment — `7/7` standard targets (`10 seeds × 300s`), `600s` scaling, Wide-Domain Stress Test (`exp2_wide`, `cos_wide`), `exp2` domain-width sweep `(0, 1] -> (0, 16]`, `LadderGP-seeded` ablation (`N=5`), 19-run `N=10` Component Ablations, `106-bit double-double` `exp2` (`300s K=6` & `60s–1200s K=7` curve), `cos` `106-bit dd` (`300s K=6`), `5` Human-Crafted Baseline families (`9/9` targets), Equal-Budget External Baselines (`AN0-CMAES`, `PyOperon raw/+f64`), `k>0` diagnostics (`tanh`/`log1p`), and `DEG=10` Taylor Model (`mpmath.iv`, `dps=60`) proofs (`304/310` ASTs pole-free).
- [`LadderGP_Master_Summary_GECCO2027.pdf`](LadderGP_Master_Summary_GECCO2027.pdf): 8-page formal LaTeX-styled PDF edition of the Master Report with upfront concept/table definitions and embedded figures.

## Detailed Sub-Reports & Figures
- [`SUMMARY_EXP2_DD_CURVE.md`](SUMMARY_EXP2_DD_CURVE.md) & [`exp2_dd_time_curve.png`](exp2_dd_time_curve.png): `exp2` `106-bit dd` wall-clock HV trajectory (`60s, 150s, 300s, 600s, 900s, 1200s`; `K=7, 10 seeds`) and `16-op` `y^2048` combined front.
- [`SUMMARY_COS_DD.md`](SUMMARY_COS_DD.md) & [`cos_dd_comparison.png`](cos_dd_comparison.png): Optional second `106-bit dd` target `cos` (`300s, K=6, 5 seeds`) Pareto front comparison.
- [`exp2_dd_comparison.png`](exp2_dd_comparison.png): `exp2` `106-bit dd` `300s (K=6)` Pareto front plot vs `exp2_refit (mp60)` and Paper `≤10 ops`.
- [`DIAGNOSTICS_KPOS_CERTIFY.md`](DIAGNOSTICS_KPOS_CERTIFY.md): Exact `k > 0` usage ratio across `N=10` JSONs with `front_structures` + Taylor Model interval certification of main-run champions.
- [`SUMMARY_EXP2_WIDTH_SWEEP.md`](SUMMARY_EXP2_WIDTH_SWEEP.md) & [`SUMMARY_KPOS_DIAGNOSTICS.md`](SUMMARY_KPOS_DIAGNOSTICS.md): `exp2` domain-width sweep `(0, 1] -> (0, 16]` (`5 seeds × 300s` for `w2/w4/w16`, paired with `N=10` `(0,1]` and `(0,8]`) and `tanh`/`log1p` `k>0` + Taylor-Model pole diagnostics (`300s × 5 seeds`).
- [`AUDIT_POLES_AND_DD.md`](AUDIT_POLES_AND_DD.md): Complete `POLE/FAIL` rate audit (`304/310 = 98.1%` pole-free, `6/310 = 1.9%` `POLE/FAIL`) across all saved `best_program` ASTs + full `exp2 dd` (`300s` & `1200s`) AST table with paired `dd` vs `float64` ULP metrics and tightened `DEG=10` interval bounds.

## Multi-Seed Raw Artifacts (`seed_fronts/` & `combined/`, ignored by Git)
- **7/7 Standard Targets (`10 seeds × 300s`):** `{exp2,cos,erf,tanh,log1p,bessel,airy}_{zk,noamp}_300s_10s` (`cmax=20` for `airy`)
- **Wide-Domain Stress Test (`10 seeds × 300s`):** `{exp2_wide,cos_wide}_{zk,noamp}_300s_10s`
- **Width Sweep & `k>0` Diagnostics (`5 seeds × 300s`):** `exp2_w{2,4,16}_{zk,noamp}_300s_5s`, `{tanh,log1p}_zk_diag_300s_5s`
- **Matched `600s` Runs:** `exp2_{zk,noamp}_600s_5s` (5 seeds), `cos_{zk,noamp}_600s_3s` (3 seeds)
- **Theory-Guided Ablation (`5 seeds × 300s`):** `{exp2,cos,tanh,log1p,exp2_wide}_tg_300s_5s` (`LA=4` for `tanh`)
- **Component Ablations (`19 runs × 10 seeds × 300s` + earlier `5s` archives referenced by `certify_programs.py`):** `{exp2,cos,erf,exp2_wide}_abl_{nolm,nolawson,norace,nofp}_300s_{10s,5s}`, `{exp2,cos,exp2_wide}_abl_nopullback_300s_{10s,5s}`
- **Extended Precision `106-bit dd` (`5–10 seeds`):** `exp2_{zk,noamp}_dd_300s_5s` (`K=6`), `exp2_{zk,noamp}_dd_300s_h10s` (held-out `100..109`), `exp2_{zk,noamp}_dd_1200s_{5s,10s}` (`K=7`), `cos_{zk,noamp}_dd_300s_5s` (`K=6`)
- **Held-out Wide-Domain (`10 seeds` `100..109`):** `exp2_wide_{zk,noamp}_300s_h10s`
- **Equal-Budget External Baselines (`5 seeds × 300s`):** `{exp2,cos,erf,exp2_wide}_{an0_cmaes,pyoperon,pyoperon_polish}_300s_5s` (summaries in [`../results/baselines/EXTERNAL_BASELINES_SUMMARY.md`](baselines/EXTERNAL_BASELINES_SUMMARY.md))
