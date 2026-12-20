# Proposed Algorithm (`laddergp`)

`laddergp/` contains the Python implementation of **PULSE** (`screen.py`, `pulse.py`) and **LadderGP** (`search.py`, `dag.py`, `fitting.py`, `dd.py`, `targets.py`, `cli.py`).

Install from the [workspace root](../README.md), then run:

```powershell
# Run built-in smoke tests
python -m laddergp tests

# Run PULSE (proposed algorithm)
python -m laddergp search --target exp2_wide --mode pulse --K 6 --LA 3 --cmax 16 --workers 8 --budget 300 --seed 100 --outdir results/exp2_wide_pulse_300s

# Run baseline modes (Legacy LadderGP or FlatGP)
python -m laddergp search --target exp2 --mode zero-knowledge --workers 8 --budget 300 --outdir results/exp2_legacy_300s
python -m laddergp search --target exp2 --no-amp --workers 8 --budget 300 --outdir results/exp2_flat_300s
```

See [docs/PULSE.md](../docs/PULSE.md) for the PULSE method, [docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md) for module flow, [experiments/](../experiments/README.md) for multi-seed study runners, [baseline/](../baseline/README.md) for comparison methods, and [docs/DATA_AND_METRICS.md](../docs/DATA_AND_METRICS.md) for evaluation conventions.
