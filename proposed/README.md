# Proposed Algorithm (`laddergp` — Frozen at Commit `7422ec0`)

`laddergp/` contains the Python implementation of **PULSE-Ray** (`screen.py`, `pulse.py`) and **LadderGP** (`search.py`, `dag.py`, `fitting.py`, `dd.py`, `targets.py`, `benchmarks.py`, `cli.py`, `selftest.py`).

> **Freeze Integrity:** `proposed/laddergp/` has remained **byte-for-byte unchanged since commit `7422ec0`** (pre-registration freeze tag `freeze-200-209` at `f7a7eb2`) across the entire GECCO 2027 confirmation study (`seeds 200..209`).

Install from the [workspace root](../README.md), then run:

```powershell
# Verify installation (14/14 built-in unit & determinism tests)
python -m laddergp tests

# Run frozen PULSE-Ray (f64)
python -m laddergp search --target exp2_wide --mode pulse --K 6 --ray --seed-style cf --cmax 16 --workers 8 --budget 300 --seed 200

# Run PULSE-Ray in vectorized 106-bit double-double (dd)
python -m laddergp search --target exp2 --mode pulse --K 6 --ray --seed-style cf --precision dd --cmax 16 --workers 8 --budget 300 --seed 200

# Knowledge-ladder ablations (noscreen_cf, flat_clean, legacy)
python -m laddergp search --target exp2 --mode pulse --no-screen --seed-style cf --cmax 16 --workers 8 --budget 300 --seed 200
python -m laddergp search --target exp2 --mode pulse --no-screen --no-seeds --cmax 16 --workers 8 --budget 300 --seed 200
python -m laddergp search --target exp2 --mode zero-knowledge --workers 8 --budget 300 --seed 200
```

See [docs/PULSE.md](../docs/PULSE.md) for the method, [docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md) for module flow, [experiments/](../experiments/README.md) for confirmation runners & certification, [baseline/](../baseline/README.md) for static/classical/external baselines, and [docs/DATA_AND_METRICS.md](../docs/DATA_AND_METRICS.md) for evaluation conventions.
