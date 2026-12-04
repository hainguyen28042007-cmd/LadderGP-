"""Target functions, domains, and deterministic fitting/evaluation grids."""
import math
from dataclasses import dataclass
import numpy as np
from scipy import special


@dataclass
class Target:
    name: str
    g: object
    lo: float
    hi: float
    kind: str  # 'rel' or 'abs'
    open_left: bool = False
    allow_sqrt: bool = False

    def nodes(self, n):  # ascending Chebyshev roots: interior, dense near endpoints
        j = np.arange(1, n + 1)
        x = self.lo + (self.hi - self.lo) * (1 + np.cos((2 * j - 1) * np.pi / (2 * n))) / 2
        if self.open_left:  # constrain removable singularities as x -> 0+ (matches test grid)
            x = np.concatenate([np.geomspace(1e-12, self.lo, 40), x])
        return np.sort(x)

    def test(self, n=4001):
        # Shared uniform grid plus logarithmic stress points near zero on (0, hi] domains.
        # This is still a sampled estimate, never a bound over the continuum.
        uniform = np.linspace(self.lo, self.hi, n)
        if self.open_left:
            near_zero = np.geomspace(1e-12, self.lo, max(201, n // 8))
            return np.unique(np.concatenate([near_zero, uniform]))
        return uniform


TARGETS = {
    "exp2": Target("exp2", lambda x: 2.0 ** np.asarray(x, dtype=float), 1 / 4000, 1.0, "rel", open_left=True),
    "cos": Target("cos", np.cos, 0.0, math.pi / 2, "abs"),
    "erf": Target("erf", special.erf, 2 / 4000, 2.0, "abs", open_left=True),
    "airy": Target("airy", lambda x: special.airy(-7.0 * np.asarray(x, dtype=float))[0], 1 / 4000, 1.0, "abs", open_left=True),
    "bessel": Target("bessel", lambda x: special.iv(0.5, np.asarray(x, dtype=float)), 1 / 4000, 1.0, "abs", open_left=True, allow_sqrt=True),
    "tanh": Target("tanh", np.tanh, 1e-3, 1.0, "rel"),
    "log1p": Target("log1p", np.log1p, 1e-3, 1.0, "rel"),
}
