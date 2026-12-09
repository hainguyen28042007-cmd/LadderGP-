# Changelog

## 0.2.0

- Support all 7 AutoNumerics-Zero targets (`exp2`, `cos`, `erf`, `airy`, `bessel`, `tanh`, `log1p`), `sqrt` DAG/fingerprint nodes, and all 23 published Appendix D reference programs.
- Implement three-tier evaluation ($\mathcal{T} \subset \mathcal{V} \subset \mathcal{U}$ with 100,001-point unseen test set) and windowed `HV(cmin..cmax)` aligned with Paper operation ranges.
- Add forward-mode analytical tangent Jacobian, Moré `x_scale="jac"` LM scaling, vectorized `pullback`, Auto-Ray Promotion, dual-niche Archive, and multi-worker `ProcessPoolExecutor` search.
- Add `--LA`, `--cmin`, `--cmax`, `--resume` CLI flags and `scripts/analyze_10seeds.py` (Median, IQR, Mann-Whitney U, Cliff's delta) + resumable batch runners.
- Add wide-domain stress targets (`exp2_wide` on `(0, 8]`, `cos_wide` on `[-pi, pi]`), calibrated summaries (`Holm-Bonferroni`, Bootstrap 95% CIs, matched-N `LadderGP-seeded`), `front_structures` / `best_program` / `milestone_seconds` provenance in seed JSONs, and post-hoc degree-6 Taylor Model (`mpmath.iv`) + `float64` ULP certification (`scripts/certify_programs.py`) in `results/MASTER_SUMMARY.md` and `results/LadderGP_Master_Summary_GECCO2027.pdf`.

## 0.1.0

- Package the merged LadderGP research script with install metadata and CLI.
- Document sampled error, float32 ULP, hypervolume, and data provenance limits.
- Separate fingerprint-invalid structures from racing rejections in search stats.
- Align the plotting hypervolume helper with the archive's zero-quality reference.
- Preserve built-in table reproduction, search, plotting, and smoke-check commands.
