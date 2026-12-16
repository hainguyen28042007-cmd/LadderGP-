# Experiments

Run commands from the workspace root after installing the project.
Use `python -m experiments.<module>`; direct file commands also work with the
project installed. Runners use the active Python interpreter and derive the
workspace path from their own location.

| Purpose | Modules |
|---|---|
| Standard targets | `run_batch_10seeds_300s`, `run_batch_10seeds_600s`, `run_remaining_and_tg` |
| Wide domains | `run_wide_stress_test`, `run_optional_batch` |
| Component ablations | `run_component_ablation` |
| Search techniques (AOS, lazy Lawson, immigrants) | `run_search_techniques` |
| Extended precision | `run_exp2_dd`, `run_cluster_b_overnight` |
| Statistical analysis | `analyze_10seeds` |
| Certification and audit | `certify_programs`, `audit_poles_and_dd` |

```powershell
python -m experiments.run_component_ablation --help
python -m experiments.analyze_10seeds --help
python -m baseline.run_baselines --help
python -m baseline.run_external --help
```

Search artifacts and reports go to `results/`; classical baseline reports go to
`results/baselines/`. Runners that maintain recovery copies use `backups/` inside
the workspace. Batch commands launch substantial experiments; `--help` only
prints options where supported.
