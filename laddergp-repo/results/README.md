# Saved Experiment Results

Only clean, reproducible multi-seed runs and statistical summaries are retained in this folder:

## Summary Reports
- [`SUMMARY_10SEEDS_300S.md`](SUMMARY_10SEEDS_300S.md): 10-seed (`0..9`) comparison (`zero-knowledge` vs `--no-amp`, `budget=300s`, `workers=8`, `K=4`, `LA=3`, `cmax=16`) across `exp2`, `cos`, `erf`, and `tanh` with Median, IQR, Mann-Whitney U (`p`-value), Cliff's $\delta$, and combined unseen-100k Pareto fronts.
- [`SUMMARY_EXP2_600S_5S.md`](SUMMARY_EXP2_600S_5S.md): 5-seed (`0..4`) matched-budget `600s` comparison on `exp2`.

## Multi-Seed Raw Artifacts (`seed_fronts/` & `combined/`)
- `exp2_zk_300s_10s`, `exp2_noamp_300s_10s` (`exp2`, 10 seeds × 300s)
- `cos_zk_300s_10s`, `cos_noamp_300s_10s` (`cos`, 10 seeds × 300s)
- `erf_zk_300s_10s`, `erf_noamp_300s_10s` (`erf`, 10 seeds × 300s)
- `tanh_zk_300s_10s`, `tanh_noamp_300s_10s` (`tanh`, 10 seeds × 300s)
- `exp2_zk_600s_5s`, `exp2_noamp_600s_5s` (`exp2`, 5 seeds × 600s)
- `cos_zk_600s_3s`, `cos_noamp_600s_3s` (`cos`, 3 seeds × 600s)
