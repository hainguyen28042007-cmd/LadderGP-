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
    Search --> Targets[targets.py]
    Fitting --> DAG
    Bench --> DAG
    Bench --> Fitting
    Bench --> Targets
    Plots --> Search
    Plots --> Bench
```

| Module | Responsibility |
|---|---|
| `dag.py` | Program DAG, operation counts, parsing/printing, mutation, fold/unfold |
| `targets.py` | Target definitions and fitting/evaluation grids |
| `fitting.py` | Forward evaluation, pull-back inverse, LM/Lawson fit, error metrics |
| `fingerprints.py` | Probabilistic parameter-rank and family fingerprints |
| `search.py` | Ray fitting, archive, discrete hypervolume, evolutionary loop |
| `benchmarks.py` | Exponential refits and cosine ladder comparisons |
| `plots.py` | Table and Pareto plots |
| `selftest.py` | Existing built-in integration smoke checks |
| `cli.py`, `__main__.py` | Console and `python -m laddergp` entry points |
