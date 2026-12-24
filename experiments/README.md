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
python -m experiments.run_search_techniques --phase pulse_main --jobs 1 --workers 8
python -m experiments.run_search_techniques --phase pulse_ablation --jobs 1 --workers 8
python -m experiments.run_search_techniques --phase screen_only --workers 8
python -m experiments.run_search_techniques --phase main --jobs 1 --workers 8
python -m experiments.run_search_techniques --report-only
python -m experiments.audit_poles_and_dd --pulse --workers 8
python -m experiments.analyze_10seeds --help
python -m baseline.run_baselines --help
python -m baseline.run_external --help
```

Search artifacts and reports go to `results/`; classical baseline reports go to
`results/baselines/`. Batch commands launch substantial experiments; `--help`
only prints options where supported.
