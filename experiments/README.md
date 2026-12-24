# Experiments

Run commands from the workspace root after installing the project.
Use `python -m experiments.<module>`; direct file commands also work with the
project installed. Runners use the active Python interpreter and derive the
workspace path from their own location.

| Purpose | Modules |
|---|---|
| GECCO 2027 `seeds 200..209` confirmation runner (410 runs) | `run_confirm_200_209` |
| Full-front `TaylorModel` Cert HV, peak audit, `ns/eval`, AN0 certification | `compute_certified_hv`, `audit_confirm_200_209`, `certify_an0_published`, `certify_programs` |
| Unified evaluation harness & exact AN0 reproduction | `eval_harness` |
| *A priori* H4 verification (`cos`/`tanh`), H4 crossover, AN0 7-op DAG analysis | `verify_h4_apriori_cos_tanh`, `verify_slope_law_h4`, `analyze_an0_shared_dag` |
| Publication vector PDF figures (ACM 2-column) | `make_paper_figures` |
| Historical `seeds 100..109` study, stats, and initial pole audit | `run_search_techniques`, `analyze_10seeds`, `audit_poles_and_dd` |

```powershell
# GECCO 2027 confirmation (seeds 200..209, 410 fronts) & Full-Front TaylorModel certification
python -m experiments.run_confirm_200_209 --batch all --workers 8
python -m experiments.compute_certified_hv --workers 8
python -m experiments.audit_confirm_200_209
python -m experiments.certify_an0_published

# A priori H4 verification (cos/tanh), H4 crossover, AN0 7-op DAG analysis, & 4 ACM PDF figures
python -m experiments.verify_h4_apriori_cos_tanh
python -m experiments.verify_slope_law_h4
python -m experiments.analyze_an0_shared_dag
python -m experiments.make_paper_figures

# Historical seeds 100..109 study & pole audit
python -m experiments.run_search_techniques --phase pulse_main --jobs 1 --workers 8
python -m experiments.audit_poles_and_dd --pulse --workers 8
```

Confirmation raw JSONs and vector figures go to `figs/confirm_200_209/` and `figs/paper_figures/` (gitignored); verified summary tables live in [`results/`](../results/README.md).
