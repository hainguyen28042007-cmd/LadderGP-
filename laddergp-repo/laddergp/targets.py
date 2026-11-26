"""Target functions, domains, and deterministic fitting/evaluation grids."""
import math
from dataclasses import dataclass
import numpy as np


@dataclass
class Target:
    name: str
    g: object
    lo: float
    hi: float
    kind: str  # 'rel' or 'abs'

    def nodes(self, n):  # ascending Chebyshev roots: interior, dense near endpoints
        j = np.arange(1, n + 1)
        x = self.lo + (self.hi - self.lo) * (1 + np.cos((2 * j - 1) * np.pi / (2 * n))) / 2
        if self.name == "exp2":  # also constrain the removable singularity at x -> 0 (matches the test grid)
            x = np.concatenate([np.geomspace(1e-12, self.lo, 40), x])
        return np.sort(x)

    def test(self, n=4001):
        # Shared uniform grid plus logarithmic stress points near zero for exp2.
        # This is still a sampled estimate, never a bound over the continuum.
        uniform = np.linspace(self.lo, self.hi, n)
        if self.name == "exp2":
            near_zero = np.geomspace(1e-12, self.lo, max(201, n // 8))
            return np.unique(np.concatenate([near_zero, uniform]))
        return uniform

TARGETS = {
    "exp2": Target("exp2", lambda x: 2.0 ** x, 1 / 4000, 1.0, "rel"),
    "cos": Target("cos", np.cos, 0.0, math.pi / 2, "abs"),
    "tanh": Target("tanh", np.tanh, 1e-3, 1.0, "rel"),
    "log1p": Target("log1p", np.log1p, 1e-3, 1.0, "rel"),
}
