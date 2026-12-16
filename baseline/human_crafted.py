"""Classical human-crafted numerical approximation baselines built as exact LadderGP Prog DAGs.

Implements five textbook families across targets:
  1. poly_minimax        -- Remez/LP L_inf polynomial minimax (incl. x^2 and sqrt symmetries)
  2. pade                -- 80-digit mpmath Taylor-series Pade [L/M] approximants
  3. rational_minimax    -- Differential-Correction LP + LM/Lawson minimax rational P(z)/Q(z)
  4. continued_fraction  -- Analytic C-fractions (tanh, log1p, exp2) + Thiele Chebyshev CFs
  5. scaling_squaring    -- Algebraic range reduction (ss_pade & ss_minimax) for exp2, cos, tanh, log1p
"""
import math
import numpy as np
import mpmath as mp
from scipy.optimize import linprog

from laddergp.dag import Prog
from laddergp.benchmarks import eval_prog_sampled
from laddergp.targets import TARGETS


class DagBuilder:
    """Helper to construct verified straight-line Prog DAGs cleanly."""

    def __init__(self):
        self.nodes = []
        self._nxt = 1

    def c(self, val: float) -> int:
        uid = self._nxt
        self._nxt += 1
        self.nodes.append([uid, "c", float(val), None])
        return uid

    def op(self, sym: str, a: int, b: int) -> int:
        uid = self._nxt
        self._nxt += 1
        self.nodes.append([uid, sym, int(a), int(b)])
        return uid

    def sqrt(self, a: int) -> int:
        uid = self._nxt
        self._nxt += 1
        self.nodes.append([uid, "sqrt", int(a), None])
        return uid

    def horner(self, var_uid: int, coefs) -> int:
        """Evaluate sum_{j=0}^d coefs[j] * var^j using minimal Horner ops."""
        cs = [float(v) for v in coefs]
        if len(cs) == 1:
            return self.c(cs[0])
        acc = self.c(cs[-1])
        for coeff in reversed(cs[:-1]):
            prod = self.op("*", acc, var_uid)
            acc = self.op("+", prod, self.c(coeff))
        return acc

    def build(self, out_uid: int) -> Prog:
        return Prog(self.nodes, int(out_uid))


def _target_mp(name: str, z):
    if name in ("exp2", "exp2_wide"):
        return mp.exp(z * mp.log(2))
    if name in ("cos", "cos_wide"):
        return mp.cos(z)
    if name == "erf":
        return mp.erf(z)
    if name == "airy":
        return mp.airyai(-7 * z)
    if name == "bessel":
        return mp.besseli(mp.mpf("0.5"), z)
    if name == "tanh":
        return mp.tanh(z)
    if name == "log1p":
        return mp.log1p(z)
    raise ValueError(f"Unknown target {name!r}")


def _cheb_nodes(lo: float, hi: float, n: int, open_left: bool = False) -> np.ndarray:
    j = np.arange(1, n + 1)
    x = lo + (hi - lo) * (1.0 + np.cos((2 * j - 1) * np.pi / (2 * n))) / 2.0
    if open_left:
        near0 = np.geomspace(1e-12, lo, 32)
        x = np.unique(np.concatenate([near0, x]))
    return np.sort(x)


def _eval_weighted_target(tg, x: np.ndarray, fn_override=None):
    y = tg.g(x) if fn_override is None else fn_override(x)
    w = np.maximum(np.abs(y), np.finfo(float).tiny) if tg.kind == "rel" else np.ones_like(y)
    return y, w


def _cheb_poly_to_monomial(cheb_c, lo: float, hi: float):
    """Convert sum_{k=0}^d cheb_c[k] * T_k((2x - (lo+hi))/(hi-lo)) to exact monomial coeffs in x using mpmath."""
    mp.mp.dps = 80
    d = len(cheb_c) - 1
    alpha = mp.mpf(2) / (mp.mpf(repr(float(hi))) - mp.mpf(repr(float(lo))))
    beta = -(mp.mpf(repr(float(hi))) + mp.mpf(repr(float(lo)))) / (mp.mpf(repr(float(hi))) - mp.mpf(repr(float(lo))))

    def poly_add(a, b):
        n = max(len(a), len(b))
        out = [mp.mpf(0)] * n
        for i, v in enumerate(a):
            out[i] += v
        for i, v in enumerate(b):
            out[i] += v
        return out

    def poly_mul(a, b):
        out = [mp.mpf(0)] * (len(a) + len(b) - 1)
        for i, va in enumerate(a):
            for j, vb in enumerate(b):
                out[i + j] += va * vb
        return out

    u_poly = [beta, alpha]  # beta + alpha * x
    two_u = [2 * beta, 2 * alpha]
    T_prev = [mp.mpf(1)]
    T_curr = u_poly
    acc = [mp.mpf(repr(float(cheb_c[0])))]
    if d >= 1:
        acc = poly_add(acc, [mp.mpf(repr(float(cheb_c[1]))) * c for c in T_curr])
    for k in range(2, d + 1):
        T_next = poly_add(poly_mul(two_u, T_curr), [-v for v in T_prev])
        acc = poly_add(acc, [mp.mpf(repr(float(cheb_c[k]))) * c for c in T_next])
        T_prev, T_curr = T_curr, T_next
    return [float(c) for c in acc]


def _fit_cheb_minimax_lp(z_grid: np.ndarray, y_target: np.ndarray, weights: np.ndarray,
                         deg: int, z_lo: float, z_hi: float, pre_mul: np.ndarray = None,
                         n_remez: int = 2) -> tuple:
    """Solve L_inf LP in Chebyshev T_k basis on [z_lo, z_hi] for pre_mul(z) * P(z) ~ y_target."""
    if pre_mul is None:
        pre_mul = np.ones_like(z_grid)
    span = float(z_hi - z_lo)
    mid = 0.5 * float(z_hi + z_lo)

    def design(zg, pm):
        u = (2.0 * zg - 2.0 * mid) / span
        V = np.polynomial.chebyshev.chebvander(u, deg)
        return V * pm[:, None]

    # Iterative Remez-style active-grid refinement over a dense validation grid
    idx = np.linspace(0, len(z_grid) - 1, min(len(z_grid), max(80, 12 * (deg + 1))), dtype=int)
    active = np.unique(np.concatenate([[0, len(z_grid) - 1], idx]))
    best_cheb = None
    best_err = float("inf")

    for _ in range(n_remez + 1):
        V_act = design(z_grid[active], pre_mul[active])
        y_act = y_target[active]
        w_act = weights[active]
        # Variables: [c_0..c_deg, E]
        A_ub = np.vstack([
            np.hstack([V_act, -w_act[:, None]]),
            np.hstack([-V_act, -w_act[:, None]]),
        ])
        b_ub = np.concatenate([y_act, -y_act])
        obj = np.zeros(deg + 2)
        obj[-1] = 1.0
        bounds = [(None, None)] * (deg + 1) + [(0.0, None)]
        res = linprog(obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            break
        cheb_c = res.x[:deg + 1]
        V_all = design(z_grid, pre_mul)
        errs = np.abs(V_all @ cheb_c - y_target) / weights
        cur_max = float(np.max(errs))
        if cur_max < best_err:
            best_err = cur_max
            best_cheb = cheb_c
        # Add top-k residual peaks to active set
        top_idx = np.argsort(errs)[-max(8, deg + 2):]
        active = np.unique(np.concatenate([active, top_idx]))

    if best_cheb is None:
        return None
    u_scale = 2.0 / span
    u_shift = -2.0 * mid / span
    # Return Chebyshev coeffs, Chebyshev-to-power in u ([-1, 1]), and x-monomial coeffs
    mono_x = _cheb_poly_to_monomial(best_cheb, z_lo, z_hi)
    mono_u = _cheb_poly_to_monomial(best_cheb, -1.0, 1.0)
    return mono_x, mono_u, (u_scale, u_shift)


def _eval_and_keep(candidates: dict, family: str, prog: Prog, tg, *, uses_sqrt: bool = False, note: str = ""):
    err = eval_prog_sampled(prog, tg, n_test=100_001, unseen=True)
    if not np.isfinite(err) or err > 1e6:
        return
    cost = prog.cost()
    prev = candidates.get((family, cost))
    if prev is None or err < prev["error"]:
        candidates[(family, cost)] = {
            "family": family,
            "cost": int(cost),
            "error": float(err),
            "digits": float(-math.log10(err)) if err > 0 else 16.0,
            "uses_sqrt": bool(uses_sqrt),
            "note": note,
            "prog": prog,
        }


# ---------------------------------------------------------------------------
# 1. Polynomial Minimax (standard + x^2/sqrt symmetries)
# ---------------------------------------------------------------------------
def build_poly_minimax(tgt_name: str, cmax: int = 16) -> list:
    tg = TARGETS[tgt_name]
    x_grid = _cheb_nodes(tg.lo, tg.hi, 600, open_left=tg.open_left)
    y_grid, w_grid = _eval_weighted_target(tg, x_grid)
    cands = {}

    # Degree 0 constant minimax
    out0 = _fit_cheb_minimax_lp(x_grid, y_grid, w_grid, 0, tg.lo, tg.hi)
    if out0 is not None:
        mono_x, _, _ = out0
        b = DagBuilder()
        _eval_and_keep(cands, "poly_minimax", b.build(b.horner(0, mono_x)), tg, note="deg=0")

    # General Horner in x (and scaled u = a*x + b when deg >= 4 for numerical stability on wide domains)
    max_deg = max(1, cmax // 2)
    for deg in range(1, max_deg + 1):
        out = _fit_cheb_minimax_lp(x_grid, y_grid, w_grid, deg, tg.lo, tg.hi)
        if out is None:
            continue
        mono_x, mono_u, (usc, ush) = out
        # Direct x-monomial Horner: cost = 2*deg
        b1 = DagBuilder()
        _eval_and_keep(cands, "poly_minimax", b1.build(b1.horner(0, mono_x)), tg, note=f"horner_x deg={deg}")
        # Affine-rescaled u = usc*x + ush Horner (eliminates wide-domain cancellation; +2 ops)
        if 2 * deg + 2 <= cmax and (tg.hi > 2.0 or deg >= 5):
            b2 = DagBuilder()
            u_id = b2.op("+", b2.op("*", b2.c(usc), 0), b2.c(ush))
            _eval_and_keep(cands, "poly_minimax", b2.build(b2.horner(u_id, mono_u)), tg,
                           note=f"horner_cheb_u deg={deg}")

    # Factor out x when f(0)=0 under relative error (log1p): exact 0 at 0+, prevents rel blow-up near 1e-12
    if tgt_name == "log1p":
        for m in range(0, (cmax - 1) // 2 + 1):
            out_x = _fit_cheb_minimax_lp(x_grid, y_grid, w_grid, m, tg.lo, tg.hi, pre_mul=x_grid)
            if out_x is None:
                continue
            mx, mu, (usc, ush) = out_x
            b = DagBuilder()
            out_id = b.op("*", 0, b.horner(0, mx))
            prog = b.build(out_id)
            if prog.cost() <= cmax:
                _eval_and_keep(cands, "poly_minimax", prog, tg, note=f"x*P(x) deg={m}")
            if prog.cost() + 2 <= cmax and m >= 4:
                bu = DagBuilder()
                u_id = bu.op("+", bu.op("*", bu.c(usc), 0), bu.c(ush))
                progu = bu.build(bu.op("*", 0, bu.horner(u_id, mu)))
                if progu.cost() <= cmax:
                    _eval_and_keep(cands, "poly_minimax", progu, tg, note=f"x*P(u) deg={m}")

    # Exploited symmetries: even (cos, cos_wide), odd (erf, tanh), sqrt*even (bessel)
    if tgt_name in ("cos", "cos_wide", "erf", "tanh", "bessel"):
        z_grid = x_grid * x_grid
        z_lo, z_hi = float(np.min(z_grid)), float(np.max(z_grid))
        if tgt_name in ("cos", "cos_wide"):
            pre = np.ones_like(x_grid)
            sym_tag, uses_sq = "even_x2", False
        elif tgt_name in ("erf", "tanh"):
            pre = x_grid
            sym_tag, uses_sq = "odd_x*P(x^2)", False
        else:  # bessel
            pre = np.sqrt(x_grid)
            sym_tag, uses_sq = "sqrt(x)*P(x^2)", True

        for m in range(0, (cmax // 2) + 1):
            out_s = _fit_cheb_minimax_lp(z_grid, y_grid, w_grid, m, z_lo, z_hi, pre_mul=pre)
            if out_s is None:
                continue
            mono_z, mono_uz, (zsc, zsh) = out_s
            # Form 1: z = x*x (+1), horner(z, deg=m) (+2m), optional *x (+1) or *sqrt(x) (+2)
            for use_u in (False, True) if m >= 4 and tg.hi > 2.0 else (False,):
                b = DagBuilder()
                z_id = b.op("*", 0, 0)
                if use_u:
                    z_id = b.op("+", b.op("*", b.c(zsc), z_id), b.c(zsh))
                    p_id = b.horner(z_id, mono_uz)
                else:
                    p_id = b.horner(z_id, mono_z)
                if tgt_name in ("erf", "tanh"):
                    out_id = b.op("*", 0, p_id)
                elif tgt_name == "bessel":
                    out_id = b.op("*", b.sqrt(0), p_id)
                else:
                    out_id = p_id
                prog = b.build(out_id)
                if prog.cost() <= cmax:
                    _eval_and_keep(cands, "poly_minimax", prog, tg, uses_sqrt=uses_sq,
                                   note=f"{sym_tag} m={m}" + ("_u" if use_u else ""))

    return sorted(cands.values(), key=lambda r: r["cost"])


# ---------------------------------------------------------------------------
# 2. Pade Approximants [L/M] around origin / domain midpoint
# ---------------------------------------------------------------------------
def _taylor_expand_centered(fn, x0_mp, order: int) -> list:
    mp.mp.dps = 80
    return list(mp.taylor(lambda t: fn(x0_mp + t), mp.mpf(0), order))


def _pade_poly_shift(coeffs, x0: float):
    """Shift polynomial sum c_k (x - x0)^k into exact x-monomials at 80 digits."""
    mp.mp.dps = 80
    x0_mp = mp.mpf(repr(float(x0)))
    acc = [mp.mpf(0)] * len(coeffs)
    pow_x = [mp.mpf(1)]  # (x - x0)^k
    base = [-x0_mp, mp.mpf(1)]
    for k, ck in enumerate(coeffs):
        for i, pv in enumerate(pow_x):
            acc[i] += mp.mpf(ck) * pv
        if k + 1 < len(coeffs):
            nxt = [mp.mpf(0)] * (len(pow_x) + 1)
            for i, pv in enumerate(pow_x):
                nxt[i] += pv * base[0]
                nxt[i + 1] += pv * base[1]
            pow_x = nxt
    return [float(v) for v in acc]


def build_pade(tgt_name: str, cmax: int = 16) -> list:
    mp.mp.dps = 80
    tg = TARGETS[tgt_name]
    cands = {}

    centers = [0.0, 0.5 * (tg.lo + tg.hi)]
    if tg.open_left:
        # Bessel has sqrt(x) singularity at 0; expand around positive midpoint and z=x^2 factor
        if tgt_name == "bessel":
            centers = [0.5 * (tg.lo + tg.hi)]

    for x0 in centers:
        x0_mp = mp.mpf(repr(float(x0)))
        max_ord = max(6, cmax // 2 + 2)
        try:
            tay = _taylor_expand_centered(lambda z: _target_mp(tgt_name, z), x0_mp, max_ord)
        except Exception:
            continue
        for L in range(1, max_ord):
            for M in range(0, max_ord - L + 1):
                if L + M > max_ord or (L == 0 and M == 0):
                    continue
                try:
                    p_c, q_c = mp.pade(tay[:L + M + 1], L, M)
                except Exception:
                    continue
                # Form A: Keep shifted t = x - x0 (costs +1 sub op if x0 != 0)
                b = DagBuilder()
                t_id = 0 if x0 == 0.0 else b.op("-", 0, b.c(x0))
                p_id = b.horner(t_id, [float(v) for v in p_c])
                if M == 0:
                    out_id = p_id
                else:
                    q_id = b.horner(t_id, [float(v) for v in q_c])
                    out_id = b.op("/", p_id, q_id)
                prog = b.build(out_id)
                if prog.cost() <= cmax:
                    _eval_and_keep(cands, "pade", prog, tg, note=f"[{L}/{M}]@x0={x0:.3g}")

                # Form B: Expand P(x-x0), Q(x-x0) back to x-monomials when degree is modest
                if x0 != 0.0 and L <= 5 and M <= 5:
                    px = _pade_poly_shift(p_c, x0)
                    qx = _pade_poly_shift(q_c, x0)
                    bx = DagBuilder()
                    px_id = bx.horner(0, px)
                    outx = px_id if M == 0 else bx.op("/", px_id, bx.horner(0, qx))
                    progx = bx.build(outx)
                    if progx.cost() <= cmax:
                        _eval_and_keep(cands, "pade", progx, tg, note=f"[{L}/{M}]@x0={x0:.3g}_x")

    # Symmetry-reduced Pade in z = x^2 around origin
    if tgt_name in ("cos", "cos_wide", "erf", "tanh", "bessel"):
        if tgt_name in ("cos", "cos_wide"):
            g_z = lambda z: mp.cos(mp.sqrt(z))
            sym_tag, uses_sq = "even_x2", False
        elif tgt_name == "erf":
            g_z = lambda z: (mp.mpf(2) / mp.sqrt(mp.pi)) * sum(
                ((-1) ** n) * (z ** n) / (mp.factorial(n) * (2 * n + 1)) for n in range(25)
            )
            sym_tag, uses_sq = "odd_erf(x)/x", False
        elif tgt_name == "tanh":
            # tanh(sqrt(z))/sqrt(z) via odd Taylor coeffs
            tay_x = list(mp.taylor(mp.tanh, mp.mpf(0), 22))
            tay_z = [tay_x[2 * k + 1] for k in range(11)]
            g_z = None
            sym_tag, uses_sq = "odd_tanh(x)/x", False
        else:  # bessel I_{1/2}(x) / sqrt(x) = sqrt(2/pi) * sinh(x)/x
            c0 = mp.sqrt(2 / mp.pi)
            tay_z = [c0 / mp.factorial(2 * n + 1) for n in range(12)]
            g_z = None
            sym_tag, uses_sq = "sqrt(x)*R(x^2)", True

        if g_z is not None:
            tay_z = list(mp.taylor(lambda z: g_z(z), mp.mpf(0), 10))
        max_zm = min(8, len(tay_z) - 1)
        for L in range(0, max_zm + 1):
            for M in range(0, max_zm - L + 1):
                if L == 0 and M == 0:
                    continue
                try:
                    p_c, q_c = mp.pade(tay_z[:L + M + 1], L, M)
                except Exception:
                    continue
                b = DagBuilder()
                z_id = b.op("*", 0, 0)
                p_id = b.horner(z_id, [float(v) for v in p_c])
                r_id = p_id if M == 0 else b.op("/", p_id, b.horner(z_id, [float(v) for v in q_c]))
                if tgt_name in ("erf", "tanh"):
                    out_id = b.op("*", 0, r_id)
                elif tgt_name == "bessel":
                    out_id = b.op("*", b.sqrt(0), r_id)
                else:
                    out_id = r_id
                prog = b.build(out_id)
                if prog.cost() <= cmax:
                    _eval_and_keep(cands, "pade", prog, tg, uses_sqrt=uses_sq, note=f"{sym_tag} [{L}/{M}]")

    return sorted(cands.values(), key=lambda r: r["cost"])


# ---------------------------------------------------------------------------
# 3. Rational Minimax (Differential Correction LP bisection + LM polish)
# ---------------------------------------------------------------------------
def _fit_rational_diff_corr(z_grid: np.ndarray, y_target: np.ndarray, weights: np.ndarray,
                            deg_p: int, deg_q: int, z_lo: float, z_hi: float,
                            pre_mul: np.ndarray = None, n_bisect: int = 16):
    """Minimax rational P(z)/Q(z) via feasibility bisection in shifted Chebyshev basis."""
    if pre_mul is None:
        pre_mul = np.ones_like(z_grid)
    span = float(z_hi - z_lo)
    mid = 0.5 * float(z_hi + z_lo)
    u = (2.0 * z_grid - 2.0 * mid) / span
    Vp_all = np.polynomial.chebyshev.chebvander(u, deg_p) * pre_mul[:, None]
    Vq_all = np.polynomial.chebyshev.chebvander(u, deg_q)

    # Subsample grid for ultra-fast HiGHS LP feasibility checks, then refine on peaks
    idx = np.linspace(0, len(z_grid) - 1, min(len(z_grid), 96), dtype=int)
    active = np.unique(np.concatenate([[0, len(z_grid) - 1], idx]))

    def is_feasible(E_val: float, act_idx):
        Vp = Vp_all[act_idx]
        Vq = Vq_all[act_idx]
        ya = y_target[act_idx]
        wa = weights[act_idx]
        m = len(act_idx)
        # Variables: [p_0..p_dp, q_1..q_dq, s] with q_0 = 1.0 fixed (so Q(z) = 1 + sum_{j>=1} q_j T_j(u))
        # Constraints:
        #  Vp @ p - (ya + E*wa) * (1 + Vq_rest @ q) <= 0  -> Vp @ p - ((ya+E*wa)*Vq_rest) @ q <= (ya+E*wa)
        # -Vp @ p + (ya - E*wa) * (1 + Vq_rest @ q) <= 0  -> -Vp @ p + ((ya-E*wa)*Vq_rest) @ q <= -(ya-E*wa)
        # -Vq_rest @ q <= 1 - q_min   (guarantees Q >= q_min > 0, pole-free on grid)
        Vq0 = Vq[:, :1]  # ones
        VqR = Vq[:, 1:]
        hi_f = ya + E_val * wa
        lo_f = ya - E_val * wa
        row1_q = -(hi_f[:, None] * VqR)
        row2_q = +(lo_f[:, None] * VqR)
        row3_p = np.zeros((m, deg_p + 1))
        row3_q = -VqR
        A_ub = np.vstack([
            np.hstack([Vp, row1_q]),
            np.hstack([-Vp, row2_q]),
            np.hstack([row3_p, row3_q]),
        ])
        q_min = 0.05
        b_ub = np.concatenate([hi_f * Vq0[:, 0], -lo_f * Vq0[:, 0], np.full(m, 1.0 - q_min)])
        bounds = [(None, None)] * (deg_p + 1) + [(-5e3, 5e3)] * deg_q
        res = linprog(np.zeros(deg_p + 1 + deg_q), A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            return None
        p_c = res.x[:deg_p + 1]
        q_c = np.concatenate([[1.0], res.x[deg_p + 1:]])
        return p_c, q_c

    # Bracket log10(E) in [-16, 1]
    lo_log, hi_log = -16.0, 1.0
    best_pair = None
    for _ in range(n_bisect):
        mid_log = 0.5 * (lo_log + hi_log)
        sol = is_feasible(10.0 ** mid_log, active)
        if sol is not None:
            best_pair = sol
            hi_log = mid_log
        else:
            lo_log = mid_log

    if best_pair is None:
        return None
    # One dense-grid check & peak augmentation if spikes appear between coarse nodes
    for _ in range(2):
        p_c, q_c = best_pair
        qv_all = Vq_all @ q_c
        if np.any(qv_all <= 1e-4):
            break
        errs = np.abs((Vp_all @ p_c) / qv_all - y_target) / weights
        top = np.argsort(errs)[-12:]
        active = np.unique(np.concatenate([active, top]))
        sol = is_feasible(float(np.max(errs)) * 1.01, active)
        if sol is not None:
            # tighten one more step
            lo2, hi2 = lo_log - 1.0, math.log10(max(1e-16, float(np.max(errs)) * 1.01))
            for _ in range(6):
                m2 = 0.5 * (lo2 + hi2)
                s2 = is_feasible(10.0 ** m2, active)
                if s2 is not None:
                    best_pair = s2
                    hi2 = m2
                else:
                    lo2 = m2

    p_c, q_c = best_pair
    # LM + Lawson minimax polish in Chebyshev basis so HiGHS tolerance never caps < 1e-11
    from scipy.optimize import least_squares
    w_law = np.ones_like(y_target)
    cur_p, cur_q = p_c.copy(), q_c.copy()
    for law_step in range(4):
        def _res(params):
            pc = params[:deg_p + 1]
            qc = np.concatenate([[1.0], params[deg_p + 1:]])
            qv = Vq_all @ qc
            # Soft penalty if denominator drops near zero
            pen = np.where(qv <= 1e-3, 1e3 * (1e-3 - qv) + 1.0, 0.0)
            pred = (Vp_all @ pc) / np.where(np.abs(qv) > 1e-12, qv, 1e-12)
            return np.sqrt(w_law) * ((pred - y_target) / weights) + pen

        x0_vec = np.concatenate([cur_p, cur_q[1:]])
        ls = least_squares(_res, x0_vec, method="trf", ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=250)
        cand_p = ls.x[:deg_p + 1]
        cand_q = np.concatenate([[1.0], ls.x[deg_p + 1:]])
        qv_c = Vq_all @ cand_q
        if np.all(qv_c > 1e-3):
            abs_r_new = np.abs((Vp_all @ cand_p) / qv_c - y_target) / weights
            abs_r_old = np.abs((Vp_all @ cur_p) / (Vq_all @ cur_q) - y_target) / weights
            if np.max(abs_r_new) <= np.max(abs_r_old) * 1.001 or law_step == 0:
                cur_p, cur_q = cand_p, cand_q
            w_law = w_law * np.maximum(abs_r_new, 1e-16)
            s_w = np.sum(w_law)
            if s_w > 0 and np.isfinite(s_w):
                w_law = (w_law / s_w) * len(w_law)
    p_c, q_c = cur_p, cur_q

    mono_px = _cheb_poly_to_monomial(p_c, z_lo, z_hi)
    mono_qx = _cheb_poly_to_monomial(q_c, z_lo, z_hi)
    mono_pu = _cheb_poly_to_monomial(p_c, -1.0, 1.0)
    mono_qu = _cheb_poly_to_monomial(q_c, -1.0, 1.0)
    return (mono_px, mono_qx), (mono_pu, mono_qu), (2.0 / span, -2.0 * mid / span)


def build_rational_minimax(tgt_name: str, cmax: int = 16) -> list:
    tg = TARGETS[tgt_name]
    x_grid = _cheb_nodes(tg.lo, tg.hi, 480, open_left=tg.open_left)
    y_grid, w_grid = _eval_weighted_target(tg, x_grid)
    cands = {}

    # General P(x) / Q(x): cost = 2*dp + 2*dq + 1
    max_sum = (cmax - 1) // 2
    for dp in range(0, max_sum + 1):
        for dq in range(1, max_sum - dp + 1):
            out = _fit_rational_diff_corr(x_grid, y_grid, w_grid, dp, dq, tg.lo, tg.hi)
            if out is None:
                continue
            (px, qx), (pu, qu), (usc, ush) = out
            b1 = DagBuilder()
            p1 = b1.horner(0, px)
            q1 = b1.horner(0, qx)
            _eval_and_keep(cands, "rational_minimax", b1.build(b1.op("/", p1, q1)), tg,
                           note=f"[{dp}/{dq}]_x")
            if 2 * dp + 2 * dq + 3 <= cmax and (tg.hi > 2.0 or dp + dq >= 5):
                b2 = DagBuilder()
                u_id = b2.op("+", b2.op("*", b2.c(usc), 0), b2.c(ush))
                p2 = b2.horner(u_id, pu)
                q2 = b2.horner(u_id, qu)
                _eval_and_keep(cands, "rational_minimax", b2.build(b2.op("/", p2, q2)), tg,
                               note=f"[{dp}/{dq}]_u")

    # x * R(x) for log1p so f(0)=0 is exact under relative error
    if tgt_name == "log1p":
        max_s = (cmax - 2) // 2
        for dp in range(0, max_s + 1):
            for dq in range(1, max_s - dp + 1):
                out_l = _fit_rational_diff_corr(x_grid, y_grid, w_grid, dp, dq, tg.lo, tg.hi, pre_mul=x_grid)
                if out_l is None:
                    continue
                (px, qx), (pu, qu), (usc, ush) = out_l
                b1 = DagBuilder()
                r1 = b1.op("/", b1.horner(0, px), b1.horner(0, qx))
                prog1 = b1.build(b1.op("*", 0, r1))
                if prog1.cost() <= cmax:
                    _eval_and_keep(cands, "rational_minimax", prog1, tg, note=f"x*R(x) [{dp}/{dq}]")

    # Symmetry-reduced P(x^2) / Q(x^2)
    if tgt_name in ("cos", "cos_wide", "erf", "tanh", "bessel"):
        z_grid = x_grid * x_grid
        z_lo, z_hi = float(np.min(z_grid)), float(np.max(z_grid))
        if tgt_name in ("cos", "cos_wide"):
            pre, sym_tag, uses_sq = np.ones_like(x_grid), "even_x2", False
        elif tgt_name in ("erf", "tanh"):
            pre, sym_tag, uses_sq = x_grid, "odd_x*R(x^2)", False
        else:
            pre, sym_tag, uses_sq = np.sqrt(x_grid), "sqrt(x)*R(x^2)", True

        max_sym = (cmax - 2) // 2
        for dp in range(0, max_sym + 1):
            for dq in range(1, max_sym - dp + 1):
                out_s = _fit_rational_diff_corr(z_grid, y_grid, w_grid, dp, dq, z_lo, z_hi, pre_mul=pre)
                if out_s is None:
                    continue
                (pz, qz), (pu, qu), (zsc, zsh) = out_s
                for use_u in (False, True) if dp + dq >= 4 and tg.hi > 2.0 else (False,):
                    b = DagBuilder()
                    z_id = b.op("*", 0, 0)
                    if use_u:
                        z_id = b.op("+", b.op("*", b.c(zsc), z_id), b.c(zsh))
                        pid, qid = b.horner(z_id, pu), b.horner(z_id, qu)
                    else:
                        pid, qid = b.horner(z_id, pz), b.horner(z_id, qz)
                    rid = b.op("/", pid, qid)
                    if tgt_name in ("erf", "tanh"):
                        out_id = b.op("*", 0, rid)
                    elif tgt_name == "bessel":
                        out_id = b.op("*", b.sqrt(0), rid)
                    else:
                        out_id = rid
                    prog = b.build(out_id)
                    if prog.cost() <= cmax:
                        _eval_and_keep(cands, "rational_minimax", prog, tg, uses_sqrt=uses_sq,
                                       note=f"{sym_tag} [{dp}/{dq}]" + ("_u" if use_u else ""))

    return sorted(cands.values(), key=lambda r: r["cost"])


# ---------------------------------------------------------------------------
# 4. Continued Fractions (Analytic C-Fractions + Thiele Chebyshev CFs)
# ---------------------------------------------------------------------------
def _thiele_coeffs(zs_mp, fs_mp):
    """Compute reciprocal difference diagonal coefficients b_0..b_N at 60-digit mpmath."""
    n = len(zs_mp)
    rho = [[mp.mpf(0)] * n for _ in range(n)]
    for i in range(n):
        rho[0][i] = fs_mp[i]
    for k in range(1, n):
        for i in range(n - k):
            diff = rho[k - 1][i + 1] - rho[k - 1][i]
            if diff == 0:
                return None
            prev = rho[k - 2][i + 1] if k >= 2 else mp.mpf(0)
            rho[k][i] = (zs_mp[i + k] - zs_mp[i]) / diff + prev
    # Continued-fraction form: a_0 + (z - z_0)/(a_1 + (z - z_1)/(a_2 + ...))
    bs = [rho[0][0]]
    for k in range(1, n):
        prev_b = rho[k - 2][0] if k >= 2 else mp.mpf(0)
        bs.append(rho[k][0] - prev_b)
    return bs


def _build_thiele_prog(zs, bs, var_fn=None, post_mul=None):
    """Build bottom-up Prog for b_0 + (z - z_0)/(b_1 + (z - z_1)/...)."""
    b = DagBuilder()
    z_id = 0 if var_fn is None else var_fn(b)
    acc = b.c(float(bs[-1]))
    for j in range(len(bs) - 2, -1, -1):
        zj = float(zs[j])
        num = z_id if zj == 0.0 else b.op("-", z_id, b.c(zj))
        acc = b.op("+", b.c(float(bs[j])), b.op("/", num, acc))
    if post_mul == "x":
        acc = b.op("*", 0, acc)
    elif post_mul == "sqrt":
        acc = b.op("*", b.sqrt(0), acc)
    return b.build(acc)


def build_continued_fraction(tgt_name: str, cmax: int = 16) -> list:
    mp.mp.dps = 60
    tg = TARGETS[tgt_name]
    cands = {}

    # 4A. Classical analytic C-fractions
    if tgt_name == "tanh":
        # Lambert CF: x / (1 + x^2 / (3 + x^2 / (5 + ... + x^2 / (2N+1))))
        for N in range(1, (cmax // 2) + 1):
            b = DagBuilder()
            y_id = b.op("*", 0, 0)
            acc = b.c(float(2 * N + 1))
            for m in range(N - 1, 0, -1):
                acc = b.op("+", b.c(float(2 * m + 1)), b.op("/", y_id, acc))
            denom = b.op("+", b.c(1.0), b.op("/", y_id, acc)) if N >= 1 else b.c(1.0)
            prog = b.build(b.op("/", 0, denom))
            if prog.cost() <= cmax:
                _eval_and_keep(cands, "continued_fraction", prog, tg, note=f"Lambert depth={N}")

    elif tgt_name == "log1p":
        # Gauss CF for log(1+x): x / (1 + a1*x / (1 + a2*x / ...))
        # a_{2k-1} = k^2 / ((2k-1)*(2k)), a_{2k} = k^2 / ((2k)*(2k+1))
        for depth in range(1, cmax):
            a_vals = []
            for m in range(1, depth + 1):
                if m % 2 == 1:
                    k = (m + 1) // 2
                    a_vals.append(float((k * k) / ((2 * k - 1) * (2 * k))))
                else:
                    k = m // 2
                    a_vals.append(float((k * k) / ((2 * k) * (2 * k + 1))))
            b = DagBuilder()
            acc = b.c(1.0)
            for av in reversed(a_vals):
                acc = b.op("+", b.c(1.0), b.op("/", b.op("*", b.c(av), 0), acc))
            prog = b.build(b.op("/", 0, acc))
            if prog.cost() <= cmax:
                _eval_and_keep(cands, "continued_fraction", prog, tg, note=f"Gauss log1p depth={depth}")

    elif tgt_name in ("exp2", "exp2_wide"):
        # Khovanskii / Euler CF for e^z = 1 + 2z / (2 - z + z^2/6 / (1 + z^2/(2*(2*3))? -> classic e^z C-frac:
        # e^z = 1 + 2z / (2 - z + z^2 / (6 + z^2 / (10 + z^2 / (14 + ...))))
        ln2 = float(mp.log(2))
        for N in range(0, 7):
            b = DagBuilder()
            z_id = b.op("*", b.c(ln2), 0)
            if N == 0:
                denom = b.op("-", b.c(2.0), z_id)
            else:
                z2_id = b.op("*", z_id, z_id)
                acc = b.c(float(2 * (2 * N + 1)))  # 6, 10, 14, ...
                for m in range(N - 1, 0, -1):
                    acc = b.op("+", b.c(float(2 * (2 * m + 1))), b.op("/", z2_id, acc))
                denom = b.op("+", b.op("-", b.c(2.0), z_id), b.op("/", z2_id, acc))
            num = b.op("+", z_id, z_id)
            prog = b.build(b.op("+", b.c(1.0), b.op("/", num, denom)))
            if prog.cost() <= cmax:
                _eval_and_keep(cands, "continued_fraction", prog, tg, note=f"Euler exp2 CF N={N}")

    # 4B. Thiele Chebyshev Rational Interpolation CF (generic on all 9 targets)
    for n_pts in range(2, min(10, (cmax // 3) + 2)):
        j = np.arange(1, n_pts + 1)
        xs = tg.lo + (tg.hi - tg.lo) * (1.0 + np.cos((2 * j - 1) * np.pi / (2 * n_pts))) / 2.0
        # Leja-reorder for better conditioning
        xs_mp = [mp.mpf(repr(float(v))) for v in xs]
        fs_mp = [_target_mp(tgt_name, v) for v in xs_mp]
        bs = _thiele_coeffs(xs_mp, fs_mp)
        if bs is not None:
            prog = _build_thiele_prog(xs_mp, bs)
            if prog.cost() <= cmax:
                _eval_and_keep(cands, "continued_fraction", prog, tg, note=f"Thiele_x N={n_pts}")

    # 4C. Symmetric Thiele CF in z = x^2 where exact
    if tgt_name in ("cos", "cos_wide", "erf", "tanh", "bessel"):
        for n_pts in range(2, 8):
            j = np.arange(1, n_pts + 1)
            xs = tg.lo + (tg.hi - tg.lo) * (1.0 + np.cos((2 * j - 1) * np.pi / (2 * n_pts))) / 2.0
            zs_mp = [mp.mpf(repr(float(v))) ** 2 for v in xs]
            xs_mp = [mp.mpf(repr(float(v))) for v in xs]
            if tgt_name in ("cos", "cos_wide"):
                fs_mp = [mp.cos(xv) for xv in xs_mp]
                pm, sq = None, False
            elif tgt_name == "erf":
                fs_mp = [mp.erf(xv) / xv for xv in xs_mp]
                pm, sq = "x", False
            elif tgt_name == "tanh":
                fs_mp = [mp.tanh(xv) / xv for xv in xs_mp]
                pm, sq = "x", False
            else:
                fs_mp = [mp.besseli(mp.mpf("0.5"), xv) / mp.sqrt(xv) for xv in xs_mp]
                pm, sq = "sqrt", True
            bs = _thiele_coeffs(zs_mp, fs_mp)
            if bs is not None:
                prog = _build_thiele_prog(zs_mp, bs, var_fn=lambda db: db.op("*", 0, 0), post_mul=pm)
                if prog.cost() <= cmax:
                    _eval_and_keep(cands, "continued_fraction", prog, tg, uses_sqrt=sq,
                                   note=f"Thiele_x2 N={n_pts}")

    return sorted(cands.values(), key=lambda r: r["cost"])


# ---------------------------------------------------------------------------
# 5. Scaling-and-Squaring (Padé-core & Minimax-core)
# ---------------------------------------------------------------------------
def build_scaling_squaring(tgt_name: str, cmax: int = 16) -> list:
    mp.mp.dps = 80
    tg = TARGETS[tgt_name]
    cands = {}

    if tgt_name in ("exp2", "exp2_wide"):
        # 2^x = (2^(x/2^k))^(2^k)  with 2^-k absorbed into core coefficients (0 extra scaling ops)
        x_full = _cheb_nodes(tg.lo, tg.hi, 480, open_left=tg.open_left)
        for k in range(1, 6):
            scale = 2.0 ** (-k)
            # 5A. ss_pade: Pade [L/M] of exp((ln2 / 2^k) * x) around x=0
            kap = mp.log(2) / (2 ** k)
            tay = [kap ** n / mp.factorial(n) for n in range(12)]
            for L in range(1, 6):
                for M in range(0, 6 - L + 1):
                    if L + M > 8:
                        continue
                    try:
                        p_c, q_c = mp.pade(tay[:L + M + 1], L, M)
                    except Exception:
                        continue
                    b = DagBuilder()
                    pid = b.horner(0, [float(v) for v in p_c])
                    y_id = pid if M == 0 else b.op("/", pid, b.horner(0, [float(v) for v in q_c]))
                    for _ in range(k):
                        y_id = b.op("*", y_id, y_id)
                    prog = b.build(y_id)
                    if prog.cost() <= cmax:
                        _eval_and_keep(cands, "ss_pade", prog, tg, note=f"k={k} Pade[{L}/{M}]")

            # 5B. ss_minimax: Minimax poly/rational core for 2^(x/2^k) on reduced domain [lo, hi]/2^k
            # Weighted by end-to-end sensitivity (rel error on f^(2^k) ~ 2^k * rel error on f)
            y_sub = 2.0 ** (scale * x_full)
            w_sub = y_sub / float(2 ** k)
            # Polynomial minimax core + k squarings
            for dp in range(1, max(2, (cmax - k) // 2 + 1)):
                out = _fit_cheb_minimax_lp(x_full, y_sub, w_sub, dp, tg.lo, tg.hi)
                if out is None:
                    continue
                mono_x, _, _ = out
                b = DagBuilder()
                y_id = b.horner(0, mono_x)
                for _ in range(k):
                    y_id = b.op("*", y_id, y_id)
                prog = b.build(y_id)
                if prog.cost() <= cmax:
                    _eval_and_keep(cands, "ss_minimax", prog, tg, note=f"k={k} poly({dp})")
            # Rational minimax core + k squarings
            rem_ops = (cmax - k - 1) // 2
            for dp in range(1, max(2, rem_ops + 1)):
                for dq in range(1, max(2, rem_ops - dp + 1)):
                    out_r = _fit_rational_diff_corr(x_full, y_sub, w_sub, dp, dq, tg.lo, tg.hi)
                    if out_r is None:
                        continue
                    (px, qx), _, _ = out_r
                    b = DagBuilder()
                    y_id = b.op("/", b.horner(0, px), b.horner(0, qx))
                    for _ in range(k):
                        y_id = b.op("*", y_id, y_id)
                    prog = b.build(y_id)
                    if prog.cost() <= cmax:
                        _eval_and_keep(cands, "ss_minimax", prog, tg, note=f"k={k} rat[{dp}/{dq}]")

    elif tgt_name in ("cos", "cos_wide"):
        # Double-angle ladder using v = 2*cos(x/2^k): v <- v*v - 2 (2 ops/rung!), final 0.5*v (+1 op)
        # Plus exact k=1 2*y*y - 1 variant (3 ops)
        x_full = _cheb_nodes(tg.lo, tg.hi, 480)
        z_grid = x_full * x_full
        z_lo, z_hi = float(np.min(z_grid)), float(np.max(z_grid))
        for k in range(1, 5):
            # ss_pade: Pade in z = x^2 for 2*cos(x/2^k) = 2 * sum (-1)^n (x/2^k)^(2n)/(2n)!
            tay_z = [mp.mpf(2) * ((-1) ** n) * ((mp.mpf(2) ** (-k)) ** (2 * n)) / mp.factorial(2 * n)
                     for n in range(10)]
            for L in range(0, 6):
                for M in range(0, 6 - L + 1):
                    if L == 0 and M == 0:
                        continue
                    try:
                        p_c, q_c = mp.pade(tay_z[:L + M + 1], L, M)
                    except Exception:
                        continue
                    b = DagBuilder()
                    z_id = b.op("*", 0, 0)
                    v_id = b.horner(z_id, [float(v) for v in p_c])
                    if M > 0:
                        v_id = b.op("/", v_id, b.horner(z_id, [float(v) for v in q_c]))
                    for _ in range(k):
                        v_id = b.op("-", b.op("*", v_id, v_id), b.c(2.0))
                    out_id = b.op("*", b.c(0.5), v_id)
                    prog = b.build(out_id)
                    if prog.cost() <= cmax:
                        _eval_and_keep(cands, "ss_pade", prog, tg, note=f"k={k} evenPade[{L}/{M}]")

            # ss_minimax: fit even poly/rat to 2*cos(x/2^k) with sensitivity weight ~ 1/4^k? Use exact d/dv cos_k ~ 2^k bounds conservatively -> uniform abs error scaled
            v_sub = 2.0 * np.cos(x_full * (2.0 ** (-k)))
            w_sub = np.ones_like(v_sub)
            for m in range(1, 6):
                out_p = _fit_cheb_minimax_lp(z_grid, v_sub, w_sub, m, z_lo, z_hi)
                if out_p is not None:
                    mz, _, _ = out_p
                    b = DagBuilder()
                    z_id = b.op("*", 0, 0)
                    v_id = b.horner(z_id, mz)
                    for _ in range(k):
                        v_id = b.op("-", b.op("*", v_id, v_id), b.c(2.0))
                    prog = b.build(b.op("*", b.c(0.5), v_id))
                    if prog.cost() <= cmax:
                        _eval_and_keep(cands, "ss_minimax", prog, tg, note=f"k={k} evenPoly({m})")
            for dp in range(1, 5):
                for dq in range(1, 5 - dp + 1):
                    out_r = _fit_rational_diff_corr(z_grid, v_sub, w_sub, dp, dq, z_lo, z_hi)
                    if out_r is None:
                        continue
                    (pz, qz), _, _ = out_r
                    b = DagBuilder()
                    z_id = b.op("*", 0, 0)
                    v_id = b.op("/", b.horner(z_id, pz), b.horner(z_id, qz))
                    for _ in range(k):
                        v_id = b.op("-", b.op("*", v_id, v_id), b.c(2.0))
                    prog = b.build(b.op("*", b.c(0.5), v_id))
                    if prog.cost() <= cmax:
                        _eval_and_keep(cands, "ss_minimax", prog, tg, note=f"k={k} evenRat[{dp}/{dq}]")

    elif tgt_name == "tanh":
        # Double-angle tanh(2u) = 2*y / (1 + y^2) (4 ops per rung!)
        x_full = _cheb_nodes(tg.lo, tg.hi, 480, open_left=tg.open_left)
        z_grid = x_full * x_full
        z_lo, z_hi = float(np.min(z_grid)), float(np.max(z_grid))
        tay_tanh_x = list(mp.taylor(mp.tanh, mp.mpf(0), 20))
        for k in range(1, 4):
            sc = mp.mpf(2) ** (-k)
            # tanh(sc * x) = x * sum_{n=0} tay_tanh_x[2n+1] * sc^(2n+1) * (x^2)^n
            tay_z = [tay_tanh_x[2 * n + 1] * (sc ** (2 * n + 1)) for n in range(9)]
            for L in range(0, 5):
                for M in range(0, 5 - L + 1):
                    if L == 0 and M == 0:
                        continue
                    try:
                        p_c, q_c = mp.pade(tay_z[:L + M + 1], L, M)
                    except Exception:
                        continue
                    b = DagBuilder()
                    z_id = b.op("*", 0, 0)
                    r_id = b.horner(z_id, [float(v) for v in p_c])
                    if M > 0:
                        r_id = b.op("/", r_id, b.horner(z_id, [float(v) for v in q_c]))
                    y_id = b.op("*", 0, r_id)
                    for _ in range(k):
                        y2 = b.op("*", y_id, y_id)
                        den = b.op("+", b.c(1.0), y2)
                        num = b.op("+", y_id, y_id)
                        y_id = b.op("/", num, den)
                    prog = b.build(y_id)
                    if prog.cost() <= cmax:
                        _eval_and_keep(cands, "ss_pade", prog, tg, note=f"k={k} oddPade[{L}/{M}]")

            # ss_minimax
            y_sub = np.tanh(float(sc) * x_full)
            w_sub = np.maximum(np.abs(y_sub), np.finfo(float).tiny)
            for m in range(0, 5):
                out_p = _fit_cheb_minimax_lp(z_grid, y_sub, w_sub, m, z_lo, z_hi, pre_mul=x_full)
                if out_p is not None:
                    mz, _, _ = out_p
                    b = DagBuilder()
                    z_id = b.op("*", 0, 0)
                    y_id = b.op("*", 0, b.horner(z_id, mz))
                    for _ in range(k):
                        y2 = b.op("*", y_id, y_id)
                        y_id = b.op("/", b.op("+", y_id, y_id), b.op("+", b.c(1.0), y2))
                    prog = b.build(y_id)
                    if prog.cost() <= cmax:
                        _eval_and_keep(cands, "ss_minimax", prog, tg, note=f"k={k} oddPoly({m})")
            for dp in range(0, 4):
                for dq in range(1, 4 - dp + 1):
                    out_r = _fit_rational_diff_corr(z_grid, y_sub, w_sub, dp, dq, z_lo, z_hi, pre_mul=x_full)
                    if out_r is None:
                        continue
                    (pz, qz), _, _ = out_r
                    b = DagBuilder()
                    z_id = b.op("*", 0, 0)
                    y_id = b.op("*", 0, b.op("/", b.horner(z_id, pz), b.horner(z_id, qz)))
                    for _ in range(k):
                        y2 = b.op("*", y_id, y_id)
                        y_id = b.op("/", b.op("+", y_id, y_id), b.op("+", b.c(1.0), y2))
                    prog = b.build(y_id)
                    if prog.cost() <= cmax:
                        _eval_and_keep(cands, "ss_minimax", prog, tg, note=f"k={k} oddRat[{dp}/{dq}]")

    elif tgt_name == "log1p":
        # Note: algebraic halving u <- sqrt(1+u) - 1 uses sqrt (allow_sqrt=False in standard LadderGP log1p)
        x_full = _cheb_nodes(tg.lo, tg.hi, 480, open_left=tg.open_left)
        tay_log = [mp.mpf(0)] + [((-1) ** (n - 1)) / mp.mpf(n) for n in range(1, 12)]
        for k in range(1, 4):
            u_vals = x_full.copy()
            for _ in range(k):
                u_vals = np.sqrt(1.0 + u_vals) - 1.0
            u_lo, u_hi = float(np.min(u_vals)), float(np.max(u_vals))
            sc2 = float(2 ** k)
            # ss_pade: 2^k * Pade[L/M](u_k) with 2^k absorbed into P
            for L in range(1, 5):
                for M in range(0, 5 - L + 1):
                    try:
                        p_c, q_c = mp.pade(tay_log[:L + M + 1], L, M)
                    except Exception:
                        continue
                    b = DagBuilder()
                    u_id = 0
                    for _ in range(k):
                        u_id = b.op("-", b.sqrt(b.op("+", b.c(1.0), u_id)), b.c(1.0))
                    p_scaled = [float((2 ** k) * v) for v in p_c]
                    r_id = b.horner(u_id, p_scaled)
                    if M > 0:
                        r_id = b.op("/", r_id, b.horner(u_id, [float(v) for v in q_c]))
                    prog = b.build(r_id)
                    if prog.cost() <= cmax:
                        _eval_and_keep(cands, "ss_pade", prog, tg, uses_sqrt=True,
                                       note=f"k={k} sqrt-halve Pade[{L}/{M}]")

            # ss_minimax: fit u * P(u) and u * R(u) so exact 0 at u=0 under relative error
            y_sub = np.log1p(x_full)
            w_sub = np.maximum(np.abs(y_sub), np.finfo(float).tiny)
            for dp in range(0, 5):
                out_p = _fit_cheb_minimax_lp(u_vals, y_sub, w_sub, dp, u_lo, u_hi, pre_mul=u_vals)
                if out_p is not None:
                    mp_u, _, _ = out_p
                    b = DagBuilder()
                    u_id = 0
                    for _ in range(k):
                        u_id = b.op("-", b.sqrt(b.op("+", b.c(1.0), u_id)), b.c(1.0))
                    prog = b.build(b.op("*", u_id, b.horner(u_id, mp_u)))
                    if prog.cost() <= cmax:
                        _eval_and_keep(cands, "ss_minimax", prog, tg, uses_sqrt=True,
                                       note=f"k={k} sqrt-halve u*poly({dp})")
            for dp in range(0, 4):
                for dq in range(1, 4 - dp + 1):
                    out_r = _fit_rational_diff_corr(u_vals, y_sub, w_sub, dp, dq, u_lo, u_hi, pre_mul=u_vals)
                    if out_r is None:
                        continue
                    (pu, qu), _, _ = out_r
                    b = DagBuilder()
                    u_id = 0
                    for _ in range(k):
                        u_id = b.op("-", b.sqrt(b.op("+", b.c(1.0), u_id)), b.c(1.0))
                    prog = b.build(b.op("*", u_id, b.op("/", b.horner(u_id, pu), b.horner(u_id, qu))))
                    if prog.cost() <= cmax:
                        _eval_and_keep(cands, "ss_minimax", prog, tg, uses_sqrt=True,
                                       note=f"k={k} sqrt-halve u*rat[{dp}/{dq}]")

    return sorted(cands.values(), key=lambda r: r["cost"])


ALL_BUILDERS = {
    "poly_minimax": build_poly_minimax,
    "pade": build_pade,
    "rational_minimax": build_rational_minimax,
    "continued_fraction": build_continued_fraction,
    "scaling_squaring": build_scaling_squaring,
}


def build_all_human_baselines(tgt_name: str, cmax: int = 16, methods=None) -> list:
    methods = list(ALL_BUILDERS) if methods is None else methods
    all_rows = []
    for m in methods:
        all_rows.extend(ALL_BUILDERS[m](tgt_name, cmax=cmax))
    return all_rows
