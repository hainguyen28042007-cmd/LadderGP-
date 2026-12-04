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

## Float64 search metric

Search candidates are fitted, validated and ranked using float64 sampled
real-arithmetic error. The search does not cast inputs or coefficients to
float32 and does not optimize a hardware-aware ULP objective. This keeps the
search metric aligned with the real-valued approximation experiments; it is
still a sampled estimate and not an interval-certified bound.

## Search cost and hypervolume

Search uses mutation, racing, fingerprints, and ray fitting under a wall-clock
budget. The script reports seed, wall time, rung-fit counts, and fit time. For
research comparisons, record the machine, Python/NumPy/SciPy versions, command,
seed, and full JSON or console output alongside the result.

The archive's reported discrete hypervolume sums the accuracy envelope at
integer operation costs 1 through 12, using accuracy reference zero. It is a
custom discrete summary, not a continuous-area hypervolume. Compare it only
with the same cost range and reference convention.

## Recorded values

`T1_RECORDED`, `COS_PAPER`, and `PROVEN` are constants embedded in the script.
They do not currently carry machine-readable per-run metadata such as exact
software versions, seed, or a checksum of the source program. Treat them as
reference annotations, not as independently regenerated benchmark artifacts.
Use `table1` / `table2` to regenerate the local sampled results. The paper's
proof bounds remain attributed to the original publication and are not
reproduced by this repository.

## Certification status

No interval arithmetic is implemented. No result from the sample grids should
be called a rigorous bound. A publication-quality result needs interval
verification for headline programs, multiple independent search seeds and a
matched compute budget. Float32 or hardware-aware claims require a separate
explicit protocol, which is outside the current float64 search.
