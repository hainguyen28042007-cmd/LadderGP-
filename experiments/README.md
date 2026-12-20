# Experiments

Run commands from the workspace root after installing the project.
Use `python -m experiments.<module>`; direct file commands also work with the
project installed. Runners use the active Python interpreter and derive the
workspace path from their own location.

| Purpose | Modules |
|---|---|
| PULSE, ablations, `screen_only`, `LadderGP-AOS (full)`, `legacy`, `flat` | `run_search_techniques` |
| Statistical analysis (Holm-Bonferroni, Cliff's delta) | `analyze_10seeds` |
| Continuous pole-free Taylor Model audit & certification | `audit_poles_and_dd`, `certify_programs` |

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
