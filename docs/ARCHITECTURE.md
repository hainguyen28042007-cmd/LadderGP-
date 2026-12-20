# Architecture

The package follows the experiment pipeline. Modules import lower-level
components; the CLI is the only orchestration entry point.

```mermaid
flowchart TD
    CLI[cli.py] --> Pulse[pulse.py]
    CLI --> Search[search.py]
    CLI --> Bench[benchmarks.py]
    CLI --> Plots[plots.py]
    CLI --> SelfTest[selftest.py]
    Pulse --> Screen[screen.py]
    Pulse --> Search
    Pulse --> Fitting[fitting.py]
    Pulse --> DAG[dag.py]
    Pulse --> Targets[targets.py]
    Screen --> DAG
    Screen --> Fitting
    Screen --> Targets
    Search --> DAG
    Search --> Fingerprints[fingerprints.py]
    Search --> Fitting
    Search --> DD[dd.py]
    Search --> Targets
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
| `proposed/laddergp/screen.py` | Target-agnostic amplifier enumeration (531 programs, `<=3` ops), weighted pull-back rational surrogate (`R(x)`, `R(x^2)`, `x*R(x^2)`), Horner seeding, submodular portfolio selection |
| `proposed/laddergp/pulse.py` | PULSE search engine: flat core-GP per ladder, analytical LM + Lazy Lawson inner loop, successive halving budget allocation |
| `proposed/laddergp/dag.py` | Program DAG, operation counts, parsing/printing, mutation, fold/unfold |
| `proposed/laddergp/targets.py` | 7 standard + 5 wide/sweep target definitions and 3-tier fitting/evaluation grids |
| `proposed/laddergp/fitting.py` | Forward-mode tangent Jacobian, pull-back inverse, LM/Lawson, Powell & CMA-ES (`--opt`) fit, error metrics |
| `proposed/laddergp/dd.py` | Vectorized 106-bit `double-double` arithmetic (`--precision dd`) and QR/SVD LM polish |
| `proposed/laddergp/fingerprints.py` | Probabilistic parameter-rank and prime-field family fingerprints (legacy search) |
| `proposed/laddergp/search.py` | Legacy ray fitting, dual-niche archive, `LadderGP-AOS` (`--aos`, `--lazy-lawson`, `--stagnation`), `--snapshots`, multi-worker loop |
| `proposed/laddergp/benchmarks.py` | Appendix D 23-program verification, Table 1 (`mp60` exp2 refit), and Table 2 cosine ladder |
| `proposed/laddergp/plots.py` | Table and combined Pareto plots + atomic JSON provenance |
| `proposed/laddergp/selftest.py` | Built-in integration smoke checks (`python -m laddergp tests`) |
| `proposed/laddergp/cli.py`, `__main__.py` | Console and `python -m laddergp` entry points |
| `baseline/` | Complete 12-group taxonomy (`taxonomy.py`), 5 classical human-crafted families (`human_crafted.py`, `run_baselines.py`), and equal-budget `AN0-CMAES` / `PyOperon` suite (`run_external.py`) |
| `experiments/` | Crash-safe PULSE & search-technique runner (`run_search_techniques.py`), statistical utilities (`analyze_10seeds.py`), and `mpmath.iv` Taylor Model certifier & pole audit (`certify_programs.py`, `audit_poles_and_dd.py --pulse`) |
