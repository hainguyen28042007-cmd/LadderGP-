# Contributing

Keep changes reproducible and preserve the distinction between sampled
estimates and certified bounds.

When changing an evaluator or metric:

1. State the target function, domain, error definition, precision, and sample
   grid next to the output.
2. Keep real-arithmetic error, float32 ULP error, and hardware throughput as
   separate measurements.
3. Record seeds, wall-clock budget, operation-count convention, and dependency
   versions for reported search results.
4. Do not change the hypervolume reference or cost window without updating the
   documentation and comparison protocol.
5. Add interval certification before describing a sampled error as a bound.

Please include the exact command and environment for any regenerated table or
figure. The repository currently has no selected open-source license; resolve
that before accepting redistributed contributions.
