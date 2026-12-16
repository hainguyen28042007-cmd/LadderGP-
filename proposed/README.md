# Proposed algorithm

`laddergp/` contains the LadderGP implementation: program representation,
structural search, constant fitting, precision support, metrics, and CLI.
The Python import name remains `laddergp`.

Install from the [workspace root](../README.md), then run:

```powershell
python -m laddergp tests
python -m laddergp search --target exp2 --mode zero-knowledge --budget 300 --outdir results/exp2_zk_300s
```

Comparison methods live in [baseline/](../baseline/README.md), experiment
orchestration in [experiments/](../experiments/README.md), and shared evaluation
conventions in [docs/DATA_AND_METRICS.md](../docs/DATA_AND_METRICS.md).
