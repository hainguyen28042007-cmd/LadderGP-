# Saved Experiment Results

Only clean, reproducible multi-seed runs (27 folders) and final statistical summaries are retained in this folder:

## Summary Reports
- [`LadderGP_Master_Summary_GECCO2027.pdf`](LadderGP_Master_Summary_GECCO2027.pdf): Complete 4-page PDF Master Summary (7/7 standard targets, Wide-Domain, `theory-guided` Ablation, `600s` runs, all 9 Pareto plots & GECCO 2027 roadmap).
- [`MASTER_SUMMARY.md`](MASTER_SUMMARY.md): Consolidated Markdown summary across all completed experiment groups.
- [`SUMMARY_ALL7_300S.md`](SUMMARY_ALL7_300S.md): Full 10-seed (`0..9`, `300s`) statistical breakdown for all 7/7 standard targets (`exp2`, `cos`, `erf`, `tanh`, `log1p`, `bessel`, `airy`).
- [`SUMMARY_WIDE_300S.md`](SUMMARY_WIDE_300S.md): 10-seed (`0..9`, `300s`) *Wide-Domain Stress Test* (`exp2_wide`, `cos_wide`).
- [`SUMMARY_TG_ABLATION.md`](SUMMARY_TG_ABLATION.md): 5-seed (`0..4`, `300s`) Ablation `--mode theory-guided` (`exp2`, `cos`, `tanh`, `log1p`, `exp2_wide`).
- [`SUMMARY_EXP2_600S_5S.md`](SUMMARY_EXP2_600S_5S.md): 5-seed (`0..4`) matched-budget `600s` comparison on `exp2`.

## Multi-Seed Raw Artifacts (`seed_fronts/` & `combined/`)
- **7/7 Standard Targets (`10 seeds × 300s`):** `exp2_{zk,noamp}_300s_10s`, `cos_{zk,noamp}_300s_10s`, `erf_{zk,noamp}_300s_10s`, `tanh_{zk,noamp}_300s_10s`, `log1p_{zk,noamp}_300s_10s`, `bessel_{zk,noamp}_300s_10s`, `airy_{zk,noamp}_300s_10s` (`cmax=20` for `airy`)
- **Wide-Domain Stress Test (`10 seeds × 300s`):** `exp2_wide_{zk,noamp}_300s_10s`, `cos_wide_{zk,noamp}_300s_10s`
- **Theory-Guided Ablation (`5 seeds × 300s`):** `exp2_tg_300s_5s`, `cos_tg_300s_5s`, `tanh_tg_300s_5s` (`LA=4`), `log1p_tg_300s_5s`, `exp2_wide_tg_300s_5s`
- **Matched `600s` Runs:** `exp2_{zk,noamp}_600s_5s` (5 seeds), `cos_{zk,noamp}_600s_3s` (3 seeds)
