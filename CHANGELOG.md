# Changelog

## GECCO 2027: PULSE-Ray Confirmation Study (frozen `7422ec0`, tag `freeze-200-209`, `seeds 200..209`)

- Freeze `proposed/laddergp/` at `7422ec0` and tag `freeze-200-209` (`f7a7eb2`) for pre-registered confirmation on untouched `seeds 200..209` (`N=10`, `300s × 8` CPU, 410 certified fronts across 9 `f64` targets + `exp2 106-bit dd`).
- Enforce **Full-Front `TaylorModel` Certified HV (`DEG=10, dps=60`)** across all methods including certified published `AN0` (`9/9` `exp2` pass; `cos` fails symmetrically at `c=9,15,17`), independent classical baselines (`C1–C4`), fair static controls (`full_nm`, `polish_300s`, and pole-filtered `polish_300s_pf` across all 8 certifiable regimes, Holm `m=8`), and external SR context (`AN0 8acf6c8`, `Operon 0.6.1` `f32` vs native `f64`, plus exploratory `Operon 10^8`, `PySR Float64`, and `eggp` probes).
- Pre-register (`edd0851`) and verify *a priori* H4 slope predictions on `cos` and `tanh` (`12/12 PASS`), decompose AN0's 7-op shared-DAG core (`u = x + c3/x`, `9.20×` smaller error than `[3/3]` Padé, `79`-op tree blowup at `c=10`), and generate 4 publication-grade ACM vector PDF figures (`experiments/make_paper_figures.py`).

## Unreleased: PULSE (validated N=10 held-out 100..109)

- Add PULSE (`--mode pulse`; `proposed/laddergp/screen.py`, `proposed/laddergp/pulse.py`):
  target-agnostic amplifier library (531 programs, <= 3 ops, cached), pull-back screening of every
  ladder `(A, beta, k)` with a weighted rational-minimax surrogate over core families
  `R(x)`, `R(x^2)`, `x R(x^2)`, greedy submodular portfolio with marginal-gain threshold,
  Horner-seeded flat core GP per ladder, and successive halving across ladders.
- Ablation flags `--no-screen`, `--no-halving`, `--no-seeds`, `--portfolio N`; study phases
  `pulse_main`, `pulse_ablation`, `screen_only`, and `main` (`LadderGP-AOS`) in `experiments/run_search_techniques.py`
  (`airy` aligned to `cmax=20`, Windows BLAS thread pinning, clean `Ctrl+C` handling, and atomic JSON saves).
- Complete full held-out `N=10` (`100..109`, `300s × 8`) validation (`results/SUMMARY_SEARCH_TECHNIQUES_300s.md`,
  `results/AUDIT_POLES_PULSE.md`): PULSE achieves higher median than `FlatGP`, `Legacy`, `screen_only`
  (`90/90` runs), and all 5 human-crafted baseline families across `9/9` targets, and higher median than
  every equal-budget baseline on `8/9` targets (statistical tie with `LadderGP-AOS (full)` on `exp2_wide`,
  `p_Holm=0.4727`, bimodal IQR `58.29–84.62`); statistically significant wins (`p_Holm <= 0.0108`) on `7/9`
  vs `FlatGP`, `8/9` vs `Legacy`, and `7/9` vs `LadderGP-AOS`; proves independent amplifier gain on `exp2_wide`
  (`+14.63`, `p_Holm=0.0040`), and certifies `195/197` (`99.0%`) ASTs pole-free (`70/70 = 100%` on main PULSE;
  7 elementary targets excluding `bessel`/`airy`).
- Remove legacy `v0.3.5` reports, batch runners, and local backup utilities to keep the repository clean for
  artifact evaluation (legacy `v0.3.5` artifacts remain preserved in Git tag `v0.3.5`).

## Unreleased: search techniques

- Add three opt-in search techniques to `proposed/laddergp/search.py` (defaults unchanged, published runs reproduce):
  `--aos` adaptive operator selection (Adaptive Pursuit over five variation streams, credited by archive-HV gain per evaluation-second),
  `--lazy-lawson` (plain LM in search, Lawson minimax polish only for archive candidates), and
  `--stagnation SEC` (random immigrants from the empty program plus AOS reset after `SEC` s without HV gain).
- Add self-tests for the new techniques, the resumable study runner `experiments/run_search_techniques.py`
  (held-out seeds `100..109`, Holm-corrected Mann–Whitney + Cliff's δ report), and `docs/SEARCH_TECHNIQUES.md`.

## Workspace organization

- Remove the `laddergp-repo/` wrapper and expose the project at the workspace root.
- Place algorithm sources in `proposed/laddergp/`, comparisons in `baseline/`,
  runners in `experiments/`, reference documentation in `docs/`, and baseline
  outputs in `results/baselines/`.
- Preserve the `laddergp` import and CLI; install `baseline` and `experiments`
  alongside it. Update imports, document links, and runner paths.
- Replace machine-specific Python/workspace paths with the active interpreter
  and resolved workspace root; keep runner recovery copies in `backups/`.

## 0.3.5

- Add `exp2` domain-width sweep targets (`exp2_w2`, `exp2_w4`, `exp2_w16` in `proposed/laddergp/targets.py`), resumable runner `experiments/run_optional_batch.py`, and `SUMMARY_EXP2_WIDTH_SWEEP.md`: confirms clear sign-flip from `(0, 1]` tie (`ΔHV = -0.48`, `δ = +0.040`) to positive amplifier advantage across all wider domains `(0, 2]` (`+13.13`, `δ = +0.840`, `91.4% k>0`), `(0, 4]` (`+11.96`, `δ = +0.840`, `97.3% k>0`), `(0, 8]` (`+3.49`, `p_Holm=0.0181`, `δ = +0.780`), and `(0, 16]` (`+9.97`, `p_Holm=0.0317`, `δ = +1.000`, `100.0% k>0`).
- Complete `k > 0` & pole diagnostics (`5 seeds × 300s`) for `tanh` (`30.8% k>0`, `5/5` pole-free `IV 7.38–12.57`) and `log1p` (`40.5% k>0`, `5/5` pole-free `IV 6.83–8.52`) in `SUMMARY_KPOS_DIAGNOSTICS.md`.
- Fix `mpf * mpi` type mismatch in `_tm_log1p` (`experiments/certify_programs.py`) that previously caused false `ValueError` rejections on `log1p` ASTs, and expand `AUDIT_POLES_AND_DD.md` to `310` distinct ASTs (`304/310 = 98.1%` pole-free, including `30/30` clean across `exp2_w2/w4/w16`).

## 0.3.4

- Validate both central positive claims on independent `N=10` held-out seeds (`100..109`): `exp2 dd 300s` (`HV(7..16)` `123.79` vs `102.97`, `p_raw=0.0140`, `p_Holm(m=3)=0.0421`, `delta=+0.660 [+0.20, +1.00]`; `HV(11..16)` `88.08` vs `68.89`, `p=0.0010`) and `exp2_wide 300s` (`62.53` vs `53.75`, `p_raw=0.0211`, `p_Holm(m=3)=0.0423`, `delta=+0.620 [+0.12, +1.00]`).
- Extend `exp2 dd 1200s (K=7)` to `N=10` (`seeds 0..9`): `HV(7..16)` narrows (`131.02` vs `125.93`, `p=0.1859`, `delta=+0.360`) as `FlatGP` saturates `<=14 ops`, while peak accuracy remains separated (`17.97` vs `15.76` digits, `p=0.0257`, `5/10` hitting `18.55` vs `FlatGP <= 16.08`).
- Expand pole/interval audit to 270 distinct ASTs (`results/AUDIT_POLES_AND_DD.md`): `264/270` (`97.8%`) pole-free (`exp2` `0/100`), `6/270` (`2.2%`) `POLE/FAIL` (catching a hidden pole in held-out `exp2_wide s104` `12.29` dig while `s105` `11.67` dig certifies clean), syncing `results/MASTER_SUMMARY.md` and PDF.

## 0.3.3

- Add parallel `TaylorModel(DEG=10, dps=60)` pole-free & interval audit across all 220 saved `best_program` ASTs (`experiments/audit_poles_and_dd.py`, `results/AUDIT_POLES_AND_DD.md`): `215/220` (`97.7%`) certified pole-free (`exp2` `0/70`, `exp2_wide` `1/50`, `erf` `1/40`, `cos` `3/60`).
- Document all 5 independent `exp2 dd` ASTs (`300s K=6` & `1200s K=7`) with paired `dd` vs `float64` ULP metrics and tightened `17.39`/`18.55`-digit interval bounds.
- Recalibrate `results/MASTER_SUMMARY.md`, `baseline/`, and `results/LadderGP_Master_Summary_GECCO2027.pdf` to paper claims `(C1)–(C4)`: apply `m=3` Holm correction to `dd` runs (`0.0238` / `0.0634 ns` / `0.8413`), clarify analytical LM as foundation (dropping non-significant ablation components as performance claims), label `AN0-style reimplementation (CMA-ES, k=0)`, make `--use-lawson` vs `--no-lawson` explicit per table, and frame `dd` specifically for extended-precision libraries.

## 0.3.2

- Add `--snapshots` checkpointing to `laddergp search` (`Archive.clone_best()` + post-search 100k unseen evaluation) and sequential overnight runner `experiments/run_cluster_b_overnight.py`.
- Complete `exp2` `106-bit dd` time-scaling curve (`60s–1200s`, `K=7`, `5 seeds`, `results/SUMMARY_EXP2_DD_CURVE.md`): `LadderGP-evolved` outperforms `FlatGP` at `1200s` (`131.60` vs `127.73`, `p=0.0317`, `delta=+0.840`), with `3/5` seeds independently discovering `y^2048` (`18.55` digits / `2.80e-19` at `16 ops`, Taylor-Model certified `IV <= 2.816e-19..2.850e-19`) while `FlatGP` caps at `15.33–16.08` digits.
- Complete optional `cos` `106-bit dd` (`300s`, `K=6`, `5 seeds`, `results/SUMMARY_COS_DD.md`): tie (`103.73` vs `103.47`, `p=0.8413`, `FlatGP` reaches `15.98` digits at `16 ops`), confirming amplifier dominance requires breaking beyond the ~16-digit floor.
- Aggregate `N=10` `k > 0` usage and Taylor-Model interval proofs for main-run champions (`results/DIAGNOSTICS_KPOS_CERTIFY.md`), syncing `results/MASTER_SUMMARY.md` and `results/LadderGP_Master_Summary_GECCO2027.pdf`.

## 0.3.1

- Add equal-budget (`300s × 8`, `5 seeds`, `cmax=16`) external & classical-search baseline suite (`baseline/run_external.py`): `AN0-CMAES (k=0)` via `--opt {lm,powell,cmaes}` and `PyOperon` (`raw` & `+f64 LM/Lawson polish` via CSE AST converter) across `exp2`, `cos`, `erf`, and `exp2_wide` (`results/baselines/EXTERNAL_BASELINES_SUMMARY.md`).
- Confirm `LadderGP-evolved` and `FlatGP (no-amp)` outperform both `AN0-CMAES` (`10.27–29.25`) and `PyOperon` (`9.85–65.10`) across all 4 targets (`Cliff's delta = +1.000`, `p_raw = 0.0079`, `p_Holm = 0.0317` per 4-target suite / `0.0952` global `m=12`), completing `12/12` baseline groups in `baseline/taxonomy.py`.
- Sync final external baseline tables and `106-bit dd` convergence / Holm-corrected ablation notes into `results/MASTER_SUMMARY.md` and `results/LadderGP_Master_Summary_GECCO2027.pdf`.

## 0.3.0

- Add `baseline/` package categorizing all internal/literature baselines and implementing 5 classical human-crafted numerical families (`poly_minimax`, `pade`, `rational_minimax`, `continued_fraction`, `scaling_squaring`) across all 9 targets (`results/baselines/HUMAN_BASELINES_SUMMARY.md`).
- Add `--no-lm`, `--no-lawson`, `--no-pullback` ablation flags and complete 19-run matched `N=5` component ablation suite, confirming analytical-Jacobian LM is essential (`-1.000` Cliff's delta when replaced by Powell).
- Add vectorized 106-bit `double-double` arithmetic (`proposed/laddergp/dd.py`, `--precision dd`) and complete Priority 1 (`exp2` >10 ops, `5 seeds × 300s`): `LadderGP-evolved` crosses the `float64` floor (`17.39` digits at `15 ops`, `mpmath`-verified `4.05e-18`), beating `FlatGP` across all 5 seeds (`HV(7..16)` `128.03` vs `91.48`, `p = 0.0079`, `delta = +1.000`).
- Consolidate all fragmented `SUMMARY_*.md` reports, `600s` budget scaling, `paper`/`table2` benchmarks, and updated architecture/metric docs into a single unified `results/MASTER_SUMMARY.md` and `results/LadderGP_Master_Summary_GECCO2027.pdf` (archived in tag `v0.3.5`).

## 0.2.0

- Support all 7 AutoNumerics-Zero targets (`exp2`, `cos`, `erf`, `airy`, `bessel`, `tanh`, `log1p`), `sqrt` DAG/fingerprint nodes, and all 23 published Appendix D reference programs.
- Implement three-tier evaluation ($\mathcal{T} \subset \mathcal{V} \subset \mathcal{U}$ with 100,001-point unseen test set) and windowed `HV(cmin..cmax)` aligned with Paper operation ranges.
- Add forward-mode analytical tangent Jacobian, Moré `x_scale="jac"` LM scaling, vectorized `pullback`, Auto-Ray Promotion, dual-niche Archive, and multi-worker `ProcessPoolExecutor` search.
- Add `--LA`, `--cmin`, `--cmax`, `--resume` CLI flags and `experiments/analyze_10seeds.py` (Median, IQR, Mann-Whitney U, Cliff's delta) + resumable batch runners.
- Add wide-domain stress targets (`exp2_wide` on `(0, 8]`, `cos_wide` on `[-pi, pi]`), calibrated summaries (`Holm-Bonferroni`, Bootstrap 95% CIs, matched-N `LadderGP-seeded`), `front_structures` / `best_program` / `milestone_seconds` provenance in seed JSONs, and post-hoc degree-6 Taylor Model (`mpmath.iv`) + `float64` ULP certification (`experiments/certify_programs.py`) in `results/MASTER_SUMMARY.md` and `results/LadderGP_Master_Summary_GECCO2027.pdf`.

## 0.1.0

- Package the merged LadderGP research script with install metadata and CLI.
- Document sampled error, float32 ULP, hypervolume, and data provenance limits.
- Separate fingerprint-invalid structures from racing rejections in search stats.
- Align the plotting hypervolume helper with the archive's zero-quality reference.
- Preserve built-in table reproduction, search, plotting, and smoke-check commands.
