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
        """Validation set V (~4e3 points) used for candidate scoring during search."""
        uniform = np.linspace(self.lo, self.hi, n)
        if self.open_left:
            near_zero = np.geomspace(1e-12, self.lo, max(201, n // 8))
            return np.unique(np.concatenate([near_zero, uniform]))
        return uniform

    def unseen_test(self, n=100_001):
        """Dense unseen test set U (~1e5 points, Paper Appendix A.10) for final front reporting."""
        # Offset interior grid slightly from `test(4001)` and add dense near-zero points.
        lo_eff = self.lo * 0.5 if self.open_left else self.lo
        uniform = np.linspace(lo_eff, self.hi, n)
        if self.open_left:
            near_zero = np.geomspace(1e-12, lo_eff, 2001)
            return np.unique(np.concatenate([near_zero, uniform]))
        return uniform


TARGETS = {
    "exp2": Target("exp2", lambda x: 2.0 ** np.asarray(x, dtype=float), 1 / 4000, 1.0, "rel", open_left=True),
    "cos": Target("cos", np.cos, 0.0, math.pi / 2, "abs"),
    "erf": Target("erf", special.erf, 2 / 4000, 2.0, "abs", open_left=True),
    "airy": Target("airy", lambda x: special.airy(-7.0 * np.asarray(x, dtype=float))[0], 1 / 4000, 1.0, "abs", open_left=True),
    "bessel": Target("bessel", lambda x: special.iv(0.5, np.asarray(x, dtype=float)), 1 / 4000, 1.0, "abs", open_left=True, allow_sqrt=True),
    "tanh": Target("tanh", np.tanh, 1 / 4000, 1.0, "rel", open_left=True),
    "log1p": Target("log1p", np.log1p, 1 / 4000, 1.0, "rel", open_left=True),
    "exp2_w2": Target("exp2_w2", lambda x: 2.0 ** np.asarray(x, dtype=float), 1 / 4000, 2.0, "rel", open_left=True),
    "exp2_w4": Target("exp2_w4", lambda x: 2.0 ** np.asarray(x, dtype=float), 1 / 4000, 4.0, "rel", open_left=True),
    "exp2_wide": Target("exp2_wide", lambda x: 2.0 ** np.asarray(x, dtype=float), 1 / 4000, 8.0, "rel", open_left=True),
    "exp2_w16": Target("exp2_w16", lambda x: 2.0 ** np.asarray(x, dtype=float), 1 / 4000, 16.0, "rel", open_left=True),
    "cos_wide": Target("cos_wide", np.cos, -math.pi, math.pi, "abs"),
}

# Practical high-accuracy operation windows matching Paper Figures 4 & 6 / Proposal Tables 1 & 2.
HIGH_ACC_CMIN = {
    "exp2": 7,
    "cos": 7,
    "erf": 5,
    "airy": 10,
    "bessel": 6,
    "tanh": 7,
    "log1p": 7,
    "exp2_w2": 7,
    "exp2_w4": 7,
    "exp2_wide": 7,
    "exp2_w16": 7,
    "cos_wide": 7,
}
