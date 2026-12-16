# Data, metrics, and reproducibility

## Error measurements

For `exp2`, the script uses relative error
`abs(f(x) - 2**x) / abs(2**x)`. For `cos`, it uses absolute error. It reports
the maximum over the evaluation points, not a supremum over all real inputs.
The `exp2` test grid combines uniform points from `1/4000` to 1 and logarithmic
stress points from `1e-12` to `1/4000`. Its fitting nodes similarly add
logarithmic points toward zero. This improves numerical coverage but does not
prove behavior between points or below `1e-12`.

The fixed-structure `table1` routine evaluates errors in mpmath precision, but
its final sequential linear-programming polish uses SciPy/HiGHS in float64.
Therefore, the output precision is not an all-multiprecision optimization
guarantee. The table labels the refit values as sampled estimates and the
published values as proof bounds. Do not infer that a sampled estimate below a
published bound is a stronger result.

`table2` compares a hand-constructed cosine ladder with a polynomial-only
baseline at a matched operation budget and computes sampled float64 maximum
absolute error on 4,001 uniform points. It does not certify either result.

## Three-tier evaluation protocol (aligned with AutoNumerics-Zero Appendix A)

Search and final reporting follow a three-tier sampling hierarchy matching the
original paper's $\mathcal{T} \subset \mathcal{V} \subset \mathcal{U}$ design:

1. **Optimization grid $\mathcal{T}$ (`nodes`)**: Chebyshev roots (plus
   logarithmic near-zero points on open-left `(0, hi]` domains) used by the
   inner LM/Lawson fitter (`48` nodes in cheap screening, `300` in full fit).
2. **Validation grid $\mathcal{V}$ (`test(4001)`)**: ~`4e3` deterministic points
   unseen during `lm_fit`, used for pure two-objective `(operations, error)`
   Archive admission during search.
3. **Final unseen test set $\mathcal{U}$ (`unseen_test(100_001)`)**: ~`1e5`
   dense uniform points plus `2,001` logarithmic near-zero stress points,
   strictly unseen during both fitting and Archive selection. All reported CLI
   accuracies `a = -log10(E_U)` (in digits), JSON fronts, and plots are
   evaluated on $\mathcal{U}$ alongside the published AutoNumerics-Zero
   programs evaluated on the identical $\mathcal{U}$ grid.

## Pointwise accuracy and windowed hypervolume

AutoNumerics-Zero reports pointwise accuracy `a(n) = -log10(E)` (number of
correct digits) at each operation count `n`, and only prints programs starting
at `n >= 7` for `cos` (`n >= 6` for `bessel`, `n = 5` for `erf`). Summing a
discrete hypervolume from `c = 1` therefore awards `1..6` op points to a search
run while assigning `0` to the paper on `c = 1..6`. To avoid this distortion,
the CLI reports **both**:

- **Pointwise accuracy (`digits = -log10 E_U`)** with direct `delta` against
  published programs at matching operation counts;
- **High-accuracy window `HV(cmin..cmax)`** (default `cmin = 7` for `exp2`,
  `cos`, `tanh`, `log1p`, `5` for `erf`, `6` for `bessel`, `10` for `airy`,
  `cmax = 16`), which compares search and published programs strictly on the
  practical high-precision window; and
- **Full-range `HV(1..cmax)`** for whole-front multi-seed summaries.

## Precision modes (`--precision f64 | dd`)

Search fitting and candidate selection default to `float64` real-arithmetic error (`--precision f64`). When `--precision dd` is enabled, any candidate reaching `< 1e-10` undergoes `dd_polish` in vectorized **106-bit `double-double` (`hi + lo`, ~31.9 decimal digits)** using residual-scaled QR/SVD Levenberg-Marquardt (`proposed/laddergp/dd.py`), and final unseen scores on $\mathcal{U}$ are computed in `double-double`, lifting the `float64` ULP cancellation barrier (~13.5–16 digits) for amplified ladders `g(x)^(2^k)` at `11+` operations. Default `--cmax 16` (`20` for `airy`). Keep `--cmin`, `--cmax`, `--K`, `--LA`, `--budget`, `--precision`, and `--workers` fixed across comparisons.

## Recorded values

`T1_RECORDED`, `COS_PAPER`, and `PROVEN` are constants embedded in the script.
They do not currently carry machine-readable per-run metadata such as exact
software versions, seed, or a checksum of the source program. Treat them as
reference annotations, not as independently regenerated benchmark artifacts.
Use `table1` / `table2` to regenerate the local sampled results. The paper's
proof bounds remain attributed to the original publication and are not
reproduced by this repository.

## Certification status

Search fitting (`nodes`), validation (`test`), and unseen scoring (`unseen_test`)
rely on finite sampled grids; sampled search errors alone should not be called
rigorous bounds. For post-hoc verification of exported programs on elementary
targets without `sqrt` (`exp2`, `exp2_wide`, `cos`, `cos_wide`, `erf`, `tanh`,
`log1p`), `experiments/certify_programs.py` implements adaptive degree-10 interval
Taylor Models in 60-digit `mpmath.iv` arithmetic (`DEG = 10`, `dps = 60`)
to prove pole-freeness and enclose the real-arithmetic supremum error,
alongside dense `float64` ULP measurements.
Targets containing `sqrt` (`bessel`) or special Airy evaluations (`airy`) remain
sampled until `sqrt`/Airy Taylor Models are added. Float32 or hardware-aware
claims require a separate explicit protocol outside the current float64 search.
