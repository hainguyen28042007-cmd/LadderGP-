# Architecture

The package follows the experiment pipeline. Modules import lower-level
components; the CLI is the only orchestration entry point.

```mermaid
flowchart TD
    CLI[cli.py] --> Search[search.py]
    CLI --> Bench[benchmarks.py]
    CLI --> Plots[plots.py]
    CLI --> SelfTest[selftest.py]
    Search --> DAG[dag.py]
    Search --> Fingerprints[fingerprints.py]
    Search --> Fitting[fitting.py]
    Search --> DD[dd.py]
    Search --> Targets[targets.py]
    Fitting --> DAG
    DD --> DAG
    DD --> Targets
    Bench --> DAG
    Bench --> Fitting
    Bench --> Targets
    Plots --> Search
    Plots --> Bench
```

| Module / Package | Responsibility |
|---|---|
| `proposed/laddergp/dag.py` | Program DAG, operation counts, parsing/printing, mutation, fold/unfold |
| `proposed/laddergp/targets.py` | 7 standard + 2 wide-domain target definitions and fitting/evaluation grids |
| `proposed/laddergp/fitting.py` | Forward-mode tangent Jacobian, pull-back inverse, LM/Lawson, Powell & CMA-ES (`--opt`) fit, error metrics |
| `proposed/laddergp/dd.py` | Vectorized 106-bit `double-double` arithmetic (`--precision dd`) and QR/SVD LM polish |
| `proposed/laddergp/fingerprints.py` | Probabilistic parameter-rank and prime-field family fingerprints |
| `proposed/laddergp/search.py` | Ray fitting, dual-niche archive, `--snapshots` checkpointing, discrete hypervolume, multi-worker loop |
| `proposed/laddergp/benchmarks.py` | Appendix D 23-program verification, Table 1 (`mp60` exp2 refit), and Table 2 cosine ladder |
| `proposed/laddergp/plots.py` | Table and combined Pareto plots + JSON structure/milestone/snapshot provenance |
| `proposed/laddergp/selftest.py` | Built-in integration smoke checks (`python -m laddergp tests`) |
| `proposed/laddergp/cli.py`, `__main__.py` | Console and `python -m laddergp` entry points |
| `baseline/` | Complete 12-group taxonomy (`taxonomy.py`), 5 classical human-crafted families (`human_crafted.py`, `run_baselines.py`), and equal-budget `AN0-CMAES` / `PyOperon` suite (`run_external.py`) |
| `experiments/` | Batch runners (`run_batch_*`, `run_wide_stress_test.py`, `run_component_ablation.py`, `run_exp2_dd.py`, `run_cluster_b_overnight.py`), analyzer (`analyze_10seeds.py`), and `mpmath.iv` certifier (`certify_programs.py`) |
