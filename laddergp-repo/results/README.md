# Saved Experiment Results

Only clean, reproducible multi-seed runs (including component ablations and extended-precision `double-double` runs, raw folders ignored by Git) and final calibrated statistical summaries (tracked in Git) are retained in this folder:

## Summary Reports
- [`LadderGP_Master_Summary_GECCO2027.pdf`](LadderGP_Master_Summary_GECCO2027.pdf): Complete calibrated PDF Master Summary covering all 7 experiment groups (7/7 standard targets, Wide-Domain, matched `N=5` `LadderGP-seeded`, `k>0` diagnostics + Taylor Model interval proofs, 5-family Human Baselines, 19-run Component Ablations, and Priority 1 `106-bit double-double` `exp2` >10 ops).
- [`MASTER_SUMMARY.md`](MASTER_SUMMARY.md): Consolidated Markdown summary across all completed experiment groups and interval certification.
- [`SUMMARY_ALL7_300S.md`](SUMMARY_ALL7_300S.md): Full 10-seed (`0..9`, `300s`) statistical breakdown (`p_raw`, `p_Holm`, Cliff's $\delta$ [95% CI]) for all 7/7 standard targets (`exp2`, `cos`, `erf`, `tanh`, `log1p`, `bessel`, `airy`).
- [`SUMMARY_WIDE_300S.md`](SUMMARY_WIDE_300S.md): 10-seed (`0..9`, `300s`) *Wide-Domain Stress Test* (`exp2_wide` on `(0, 8]`, `cos_wide` on `[-pi, pi]`).
- [`SUMMARY_TG_ABLATION.md`](SUMMARY_TG_ABLATION.md): 5-seed (`0..4`, `300s`) matched `N=5 vs N=5` Ablation `LadderGP-seeded` (`--mode theory-guided`) on `exp2`, `cos`, `tanh`, `log1p`, `exp2_wide`.
- [`SUMMARY_ABLATION_300S.md`](SUMMARY_ABLATION_300S.md): 19-run matched `N=5 vs N=5` (`seeds 0..4`, `300s`) Component Ablation (`--no-lm`, `--no-lawson`, `--no-race`, `--no-fp`, `--no-pullback`) across `exp2`, `cos`, `erf`, `exp2_wide`.
- [`SUMMARY_EXP2_DD.md`](SUMMARY_EXP2_DD.md) & [`exp2_dd_comparison.png`](exp2_dd_comparison.png): Priority 1 extended-precision (`106-bit double-double`, `5 seeds × 300s`, `K=6, cmax=16`) `exp2` > 10 ops evaluation (`LadderGP-evolved` vs `FlatGP`).
- [`SUMMARY_EXP2_600S_5S.md`](SUMMARY_EXP2_600S_5S.md): 5-seed (`0..4`) matched-budget `600s` comparison on `exp2`.

## Multi-Seed Raw Artifacts (`seed_fronts/` & `combined/`)
- **7/7 Standard Targets (`10 seeds × 300s`):** `exp2_{zk,noamp}_300s_10s`, `cos_{zk,noamp}_300s_10s`, `erf_{zk,noamp}_300s_10s`, `tanh_{zk,noamp}_300s_10s`, `log1p_{zk,noamp}_300s_10s`, `bessel_{zk,noamp}_300s_10s`, `airy_{zk,noamp}_300s_10s` (`cmax=20` for `airy`)
- **Wide-Domain Stress Test (`10 seeds × 300s`):** `exp2_wide_{zk,noamp}_300s_10s`, `cos_wide_{zk,noamp}_300s_10s`
- **Theory-Guided Ablation (`5 seeds × 300s`):** `exp2_tg_300s_5s`, `cos_tg_300s_5s`, `tanh_tg_300s_5s` (`LA=4`), `log1p_tg_300s_5s`, `exp2_wide_tg_300s_5s`
- **Component Ablations (`19 runs × 5 seeds × 300s`):** `{exp2,cos,erf,exp2_wide}_abl_{nolm,nolawson,norace,nofp}_300s_5s`, `{exp2,cos,exp2_wide}_abl_nopullback_300s_5s`
- **Extended Precision `dd` (`5 seeds × 300s`):** `exp2_{zk,noamp}_dd_300s_5s`
- **Matched `600s` Runs:** `exp2_{zk,noamp}_600s_5s` (5 seeds), `cos_{zk,noamp}_600s_3s` (3 seeds)
