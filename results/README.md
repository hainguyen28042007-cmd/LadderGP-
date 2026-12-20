# Saved Experiment Results

Summary reports for the **PULSE** GECCO 2027 evaluation (held-out seeds `100..109`, `300s × 8` workers; legacy `v0.3.5` reports remain preserved in Git tag `v0.3.5`):

## PULSE & Search-Technique Study
- [`SUMMARY_SEARCH_TECHNIQUES_300s.md`](SUMMARY_SEARCH_TECHNIQUES_300s.md): Full statistical tables (`Median (IQR)`, two-sided Mann–Whitney U, Holm–Bonferroni, Cliff's $\delta$ with 95% bootstrap CI) comparing `pulse`, `flat`, `legacy`, `full` (`LadderGP-AOS`), `screen_only`, and `pulse_ablation` (`noscreen`, `nohalving`, `noseeds`), plus PULSE screening and AOS diagnostics.
- [`AUDIT_POLES_PULSE.md`](AUDIT_POLES_PULSE.md): Continuous degree-10 Taylor Model (`mpmath.iv`, `dps=60`) pole-free & interval error audit across `197` PULSE, ablation, and `screen_only` ASTs (`195/197 = 99.0%` pole-free; `70/70 = 100%` on main PULSE).

## Baselines
- [`baselines/`](baselines/): Classical human-crafted baselines ([`HUMAN_BASELINES_SUMMARY.md`](baselines/HUMAN_BASELINES_SUMMARY.md), `human_baselines.json`, `plots/`) and equal-budget external baselines ([`EXTERNAL_BASELINES_SUMMARY.md`](baselines/EXTERNAL_BASELINES_SUMMARY.md)).

> Per-run `results/st_*` outputs generated when reproducing experiments are ignored by `.gitignore`.
