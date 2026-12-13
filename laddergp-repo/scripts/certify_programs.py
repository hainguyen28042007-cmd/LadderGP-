"""Rigorous adaptive degree-10 Taylor Model interval-arithmetic (mpmath.iv, dps=60) certification and float64 ULP analysis."""
import ast
import heapq
import json
import math
from pathlib import Path
import numpy as np
import mpmath as mp

from laddergp.benchmarks import PAPER_PROGRAMS
from laddergp.targets import TARGETS


DEG = 10  # Taylor Model polynomial degree (remainder ~ O(h^11))


def _power_iv(t_iv, k: int):
    """Exact interval enclosure of t^k for symmetric interval t_iv = [-h, h]."""
    if k == 0:
        return mp.iv.mpf(1)
    h = t_iv.b
    hk = h ** k
    if k % 2 == 0:
        return mp.iv.mpf([mp.mpf(0), hk])
    return mp.iv.mpf([-hk, hk])


class TaylorModel:
    """Rigorous interval Taylor Model P(t) + rem on t in [-h, h] over mpmath.iv."""

    def __init__(self, coeffs, rem, h):
        self.c = list(coeffs)  # length DEG + 1 of mp.iv.mpf
        self.r = mp.iv.mpf(rem)
        self.h = mp.mpf(h)
        self.t_iv = mp.iv.mpf([-self.h, self.h])

    @classmethod
    def const(cls, val, h):
        c = [mp.iv.mpf(val)] + [mp.iv.mpf(0)] * DEG
        return cls(c, mp.iv.mpf(0), h)

    @classmethod
    def var_x(cls, m, h):
        c = [mp.iv.mpf(m), mp.iv.mpf(1)] + [mp.iv.mpf(0)] * (DEG - 1)
        return cls(c, mp.iv.mpf(0), h)

    def poly_range(self):
        s = self.c[0]
        for k in range(1, DEG + 1):
            if self.c[k] != 0:
                s = s + self.c[k] * _power_iv(self.t_iv, k)
        return s

    def total_range(self):
        return self.poly_range() + self.r

    def __add__(self, other):
        if not isinstance(other, TaylorModel):
            other = TaylorModel.const(other, self.h)
        return TaylorModel([a + b for a, b in zip(self.c, other.c)], self.r + other.r, self.h)

    def __radd__(self, other):
        return self.__add__(other)

    def __neg__(self):
        return TaylorModel([-a for a in self.c], -self.r, self.h)

    def __sub__(self, other):
        if not isinstance(other, TaylorModel):
            other = TaylorModel.const(other, self.h)
        return TaylorModel([a - b for a, b in zip(self.c, other.c)], self.r - other.r, self.h)

    def __rsub__(self, other):
        return (-self).__add__(other)

    def __mul__(self, other):
        if not isinstance(other, TaylorModel):
            other = TaylorModel.const(other, self.h)
        out_c = [mp.iv.mpf(0)] * (DEG + 1)
        high_rem = mp.iv.mpf(0)
        for i in range(DEG + 1):
            ai = self.c[i]
            if ai == 0:
                continue
            for j in range(DEG + 1):
                bj = other.c[j]
                if bj == 0:
                    continue
                k = i + j
                prod = ai * bj
                if k <= DEG:
                    out_c[k] = out_c[k] + prod
                else:
                    high_rem = high_rem + prod * _power_iv(self.t_iv, k)
        pa = self.poly_range()
        pb = other.poly_range()
        rem = high_rem + pa * other.r + pb * self.r + self.r * other.r
        return TaylorModel(out_c, rem, self.h)

    def __rmul__(self, other):
        return self.__mul__(other)

    def inv(self):
        """Rigorous multiplicative inverse 1 / self using series reversion + residual proof."""
        b_tot = self.total_range()
        if mp.mpf(0) in b_tot:
            raise ZeroDivisionError("Interval denominator straddles zero")
        b0 = mp.mpf(self.c[0].mid)
        if b0 == 0:
            raise ZeroDivisionError("Zero constant coefficient in denominator")
        s = [mp.iv.mpf(0)] * (DEG + 1)
        s[0] = mp.iv.mpf(1) / self.c[0]
        for k in range(1, DEG + 1):
            acc = mp.iv.mpf(0)
            for j in range(1, k + 1):
                acc = acc + self.c[j] * s[k - j]
            s[k] = -acc / self.c[0]
        s_tm = TaylorModel(s, mp.iv.mpf(0), self.h)
        prod_err = (s_tm * self) - TaylorModel.const(1, self.h)
        rem_inv = -prod_err.total_range() / b_tot
        return TaylorModel(s, rem_inv, self.h)

    def __truediv__(self, other):
        if not isinstance(other, TaylorModel):
            other = TaylorModel.const(other, self.h)
        return self * other.inv()


def _tm_exp_linear(scale, m, h):
    """Taylor Model of exp(scale * (m + t)) on t in [-h, h]."""
    sc = mp.iv.mpf(scale)
    x_iv = mp.iv.mpf([m - h, m + h])
    e0 = mp.iv.exp(sc * mp.iv.mpf(m))
    c = [mp.iv.mpf(0)] * (DEG + 1)
    fact = mp.mpf(1)
    sc_pow = mp.iv.mpf(1)
    c[0] = e0
    for k in range(1, DEG + 1):
        fact *= k
        sc_pow *= sc
        c[k] = e0 * (sc_pow / fact)
    fact_next = fact * (DEG + 1)
    sc_next = abs(sc_pow * sc)
    rem = (sc_next / fact_next) * mp.iv.exp(sc * x_iv) * _power_iv(mp.iv.mpf([-h, h]), DEG + 1)
    return TaylorModel(c, rem, h)


def _tm_exp_of(u_tm: TaylorModel):
    """Compose exp(u_tm) = exp(u0) * exp(u_tm - u0) via truncated Taylor expansion + Lagrange remainder."""
    u0 = mp.mpf(u_tm.c[0].mid)
    e0 = mp.iv.exp(mp.iv.mpf(u0))
    du = u_tm - u0
    du_tot = du.total_range()
    acc = TaylorModel.const(1, u_tm.h)
    term = TaylorModel.const(1, u_tm.h)
    fact = mp.mpf(1)
    for k in range(1, DEG + 1):
        fact *= k
        term = term * du
        acc = acc + (term * (mp.iv.mpf(1) / fact))
    fact_next = fact * (DEG + 1)
    rem_lagrange = mp.iv.exp(du_tot) * (du_tot ** (DEG + 1)) / fact_next
    return (acc + TaylorModel([mp.iv.mpf(0)] * (DEG + 1), rem_lagrange, u_tm.h)) * e0


def _tm_cos(m, h):
    """Taylor Model of cos(m + t) on t in [-h, h]."""
    m_iv = mp.iv.mpf(m)
    cm, sm = mp.iv.cos(m_iv), mp.iv.sin(m_iv)
    derivs = [cm, -sm, -cm, sm]
    c = [mp.iv.mpf(0)] * (DEG + 1)
    fact = mp.mpf(1)
    c[0] = derivs[0]
    for k in range(1, DEG + 1):
        fact *= k
        c[k] = derivs[k % 4] / fact
    fact_next = fact * (DEG + 1)
    rem = (mp.iv.mpf([-1, 1]) / fact_next) * _power_iv(mp.iv.mpf([-h, h]), DEG + 1)
    return TaylorModel(c, rem, h)


def _tm_log1p(m, h):
    """Taylor Model of log(1 + m + t) on t in [-h, h] with 1 + m - h > 0."""
    x_iv = mp.iv.mpf([m - h, m + h])
    one_p_m = mp.iv.mpf(1) + mp.iv.mpf(m)
    one_p_x = mp.iv.mpf(1) + x_iv
    if float(one_p_x.a) <= 0:
        raise ValueError("log1p domain <= 0")
    c = [mp.iv.mpf(0)] * (DEG + 1)
    c[0] = mp.iv.log(one_p_m)
    pow_inv = mp.iv.mpf(1)
    for k in range(1, DEG + 1):
        pow_inv = pow_inv / one_p_m
        c[k] = (pow_inv / k) if k % 2 == 1 else (-pow_inv / k)
    rem = (mp.iv.mpf([-1, 1]) / ((DEG + 1) * (one_p_x ** (DEG + 1)))) * _power_iv(mp.iv.mpf([-h, h]), DEG + 1)
    return TaylorModel(c, rem, h)


def _tm_erf(m, h):
    """Taylor Model of erf(m + t) via integrating (2/sqrt(pi)) * exp(-(m+t)^2)."""
    x_tm = TaylorModel.var_x(m, h)
    gauss_tm = _tm_exp_of(-(x_tm * x_tm)) * (mp.iv.mpf(2) / mp.iv.sqrt(mp.iv.pi))
    c = [mp.iv.mpf(0)] * (DEG + 1)
    c[0] = mp.iv.mpf(mp.erf(m))
    eps = mp.mpf(10) ** (-(mp.mp.dps - 5))
    c[0] = mp.iv.mpf([c[0].a - eps, c[0].b + eps])
    for k in range(1, DEG + 1):
        c[k] = gauss_tm.c[k - 1] / k
    t_iv = mp.iv.mpf([-h, h])
    trunc_term = (gauss_tm.c[DEG] / (DEG + 1)) * _power_iv(t_iv, DEG + 1)
    rem_term = gauss_tm.r * t_iv
    return TaylorModel(c, trunc_term + rem_term, h)


def _target_tm(tgt_name, m, h):
    if tgt_name in ("exp2", "exp2_w2", "exp2_w4", "exp2_wide", "exp2_w16"):
        return _tm_exp_linear(mp.log(2), m, h)
    if tgt_name in ("cos", "cos_wide"):
        return _tm_cos(m, h)
    if tgt_name == "tanh":
        e2 = _tm_exp_linear(2, m, h)
        return (e2 - 1) / (e2 + 1)
    if tgt_name == "log1p":
        return _tm_log1p(m, h)
    if tgt_name == "erf":
        return _tm_erf(m, h)
    raise ValueError(f"Taylor Model not implemented for {tgt_name}")


def _parse_ssa_func(code: str, arg_name: str):
    tree = ast.parse(code.strip())
    fdef = tree.body[0]
    consts, ops, ret_var = {}, [], None

    def _eval_num(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -_eval_num(node.operand)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
            return _eval_num(node.operand)
        raise ValueError(f"Unsupported constant expr: {ast.dump(node)}")

    for stmt in fdef.body:
        if isinstance(stmt, ast.Assign):
            target = stmt.targets[0].id
            val = stmt.value
            if isinstance(val, (ast.Constant, ast.UnaryOp)) and not (
                isinstance(val, ast.UnaryOp) and isinstance(val.operand, ast.Name)
            ):
                consts[target] = _eval_num(val)
            elif isinstance(val, ast.UnaryOp) and isinstance(val.op, ast.USub) and isinstance(val.operand, ast.Name):
                ops.append((target, "neg", val.operand.id, None))
            elif isinstance(val, ast.Call) and isinstance(val.func, ast.Name) and val.func.id == "sqrt":
                ops.append((target, "sqrt", val.args[0].id, None))
            elif isinstance(val, ast.BinOp):
                op_map = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
                op_sym = op_map[type(val.op)]
                left = val.left.id if isinstance(val.left, ast.Name) else _eval_num(val.left)
                right = val.right.id if isinstance(val.right, ast.Name) else _eval_num(val.right)
                ops.append((target, op_sym, left, right))
            else:
                raise ValueError(f"Unsupported stmt: {ast.dump(stmt)}")
        elif isinstance(stmt, ast.Return):
            ret_var = stmt.value.id
    return consts, ops, ret_var, arg_name


def _dd_consts_mp(consts, override_consts=None, lo_consts=None):
    """Exact mpmath constants combining (hi + lo) when double-double low limbs are provided."""
    keys = list(consts.keys())
    out = {}
    for idx, k in enumerate(keys):
        hi_v = override_consts[idx] if (override_consts is not None and idx < len(override_consts)) else consts[k]
        lo_v = lo_consts[idx] if (lo_consts is not None and idx < len(lo_consts)) else 0.0
        # mp.mpf(float) preserves exact IEEE-754 binary64 value (crucial for dd pairs hi + lo)
        out[k] = mp.mpf(float(hi_v)) + mp.mpf(float(lo_v))
    return out


def _eval_ssa_tm(consts, ops, ret_var, arg_name, arg_tm: TaylorModel,
                 override_consts=None, lo_consts=None):
    h = arg_tm.h
    env = {arg_name: arg_tm}
    for k, v in _dd_consts_mp(consts, override_consts, lo_consts).items():
        env[k] = TaylorModel.const(v, h)

    for out, op, a, b in ops:
        va = env[a] if isinstance(a, str) else TaylorModel.const(mp.mpf(float(a)), h)
        vb = None if b is None else (env[b] if isinstance(b, str) else TaylorModel.const(mp.mpf(float(b)), h))
        if op == "+":
            res = va + vb
        elif op == "-":
            res = va - vb
        elif op == "*":
            res = va * vb
        elif op == "/":
            res = va / vb
        elif op == "neg":
            res = -va
        elif op == "sqrt":
            raise NotImplementedError("sqrt TM not needed for current non-sqrt targets")
        else:
            raise ValueError(f"Unknown op {op}")
        env[out] = res
    return env[ret_var]


def _eval_ssa_mp(consts, ops, ret_var, arg_name, x_mp,
                 override_consts=None, lo_consts=None):
    env = {arg_name: x_mp}
    env.update(_dd_consts_mp(consts, override_consts, lo_consts))
    for out, op, a, b in ops:
        va = env[a] if isinstance(a, str) else mp.mpf(float(a))
        vb = None if b is None else (env[b] if isinstance(b, str) else mp.mpf(float(b)))
        if op == "+":
            env[out] = va + vb
        elif op == "-":
            env[out] = va - vb
        elif op == "*":
            env[out] = va * vb
        elif op == "/":
            env[out] = va / vb
        elif op == "neg":
            env[out] = -va
        elif op == "sqrt":
            env[out] = mp.sqrt(va)
    return env[ret_var]


def _eval_ssa_float64(consts, ops, ret_var, arg_name, x_arr, override_consts=None):
    env = {arg_name: np.asarray(x_arr, dtype=np.float64)}
    cdict = dict(consts)
    if override_consts is not None and cdict:
        for ck, bv in zip(list(cdict.keys()), override_consts):
            cdict[ck] = float(bv)
    for k, v in cdict.items():
        env[k] = np.float64(v)
    with np.errstate(all="ignore"):
        for out, op, a, b in ops:
            va = env[a] if isinstance(a, str) else np.float64(a)
            vb = None if b is None else (env[b] if isinstance(b, str) else np.float64(b))
            if op == "+":
                env[out] = va + vb
            elif op == "-":
                env[out] = va - vb
            elif op == "*":
                env[out] = va * vb
            elif op == "/":
                env[out] = va / vb
            elif op == "neg":
                env[out] = -va
            elif op == "sqrt":
                env[out] = np.sqrt(va)
        return np.broadcast_to(env[ret_var], env[arg_name].shape).astype(np.float64)


def _target_mp(tgt_name, x_mp):
    if tgt_name in ("exp2", "exp2_w2", "exp2_w4", "exp2_wide", "exp2_w16"):
        return mp.exp(x_mp * mp.log(2))
    if tgt_name in ("cos", "cos_wide"):
        return mp.cos(x_mp)
    if tgt_name == "tanh":
        return mp.tanh(x_mp)
    if tgt_name == "log1p":
        return mp.log1p(x_mp)
    if tgt_name == "erf":
        return mp.erf(x_mp)
    if tgt_name == "bessel":
        return mp.besseli(mp.mpf("0.5"), x_mp)
    if tgt_name == "airy":
        return mp.airyai(-7 * x_mp)
    raise ValueError(f"Unknown target {tgt_name}")


def certify_program(
    tgt_name,
    core_code,
    amp_code=None,
    betas=None,
    *,
    theta=None,
    theta_lo=None,
    betas_lo=None,
    dps=60,
    n_iv=128,
    max_boxes=450,
    n_ulp=301,
    rel_tol=0.02,
):
    """Run adaptive degree-8 Taylor Model interval certification + float64 ULP analysis."""
    mp.mp.dps = dps
    mp.iv.dps = dps
    tg = TARGETS[tgt_name]

    core_consts, core_ops, core_ret, _ = _parse_ssa_func(core_code, "x")
    amp_parsed = _parse_ssa_func(amp_code, "y") if amp_code else None
    betas = betas or []
    betas_lo = betas_lo or [None] * len(betas)

    def eval_f64(x_arr):
        y = _eval_ssa_float64(core_consts, core_ops, core_ret, "x", x_arr, override_consts=theta)
        if amp_parsed and betas:
            ac, ao, ar, _ = amp_parsed
            for rung_b in betas:
                y = _eval_ssa_float64(ac, ao, ar, "y", y, override_consts=rung_b)
        return y

    def eval_mp_pt(x_mp):
        y = _eval_ssa_mp(core_consts, core_ops, core_ret, "x", x_mp,
                         override_consts=theta, lo_consts=theta_lo)
        if amp_parsed and betas:
            ac, ao, ar, _ = amp_parsed
            for rb_hi, rb_lo in zip(betas, betas_lo):
                y = _eval_ssa_mp(ac, ao, ar, "y", y,
                                 override_consts=rb_hi, lo_consts=rb_lo)
        return y

    def eval_tm(x_tm):
        y = _eval_ssa_tm(core_consts, core_ops, core_ret, "x", x_tm,
                         override_consts=theta, lo_consts=theta_lo)
        if amp_parsed and betas:
            ac, ao, ar, _ = amp_parsed
            for rb_hi, rb_lo in zip(betas, betas_lo):
                y = _eval_ssa_tm(ac, ao, ar, "y", y,
                                 override_consts=rb_hi, lo_consts=rb_lo)
        return y

    # 1) Dense float64 unseen test + ULP metric
    u_x = tg.unseen_test(100_001)
    y_u = eval_f64(u_x)
    t_u = tg.g(u_x)
    with np.errstate(all="ignore"):
        if tg.kind == "rel":
            f64_err = float(np.max(np.abs((y_u - t_u) / t_u)))
        else:
            f64_err = float(np.max(np.abs(y_u - t_u)))
    f64_dig = -math.log10(f64_err) if f64_err > 0 and math.isfinite(f64_err) else float("nan")

    ulp_x = np.linspace(tg.lo, tg.hi, n_ulp)
    y_ulp = eval_f64(ulp_x)
    max_ulp = 0.0
    for xv, yv in zip(ulp_x, y_ulp):
        if not np.isfinite(yv):
            max_ulp = float("inf")
            break
        true_mp = float(_target_mp(tgt_name, mp.mpf(float(xv))))
        u_size = math.ulp(true_mp) if tg.kind == "rel" else math.ulp(1.0)
        ulp_dist = abs(float(yv) - true_mp) / u_size
        if ulp_dist > max_ulp:
            max_ulp = ulp_dist

    # 2) Sampled exact real/dd error at 301 points (for dd sanity cross-check)
    real_samp_max = mp.mpf(0)
    for xv in np.linspace(tg.lo, tg.hi, 301):
        xm = mp.mpf(float(xv))
        ym = eval_mp_pt(xm)
        tm = _target_mp(tgt_name, xm)
        err_m = abs((ym - tm) / tm) if tg.kind == "rel" else abs(ym - tm)
        if err_m > real_samp_max:
            real_samp_max = err_m
    real_samp_f = float(real_samp_max)
    real_samp_dig = -math.log10(real_samp_f) if real_samp_f > 0 else float("inf")

    # 3) Adaptive degree-8 Taylor Model rigorous enclosure over [tg.lo, tg.hi]
    iv_pole_free = None
    iv_max_err = None
    iv_digits = None
    boxes_used = 0
    uses_sqrt = any(op == "sqrt" for _, op, _, _ in core_ops) or (
        amp_parsed is not None and any(op == "sqrt" for _, op, _, _ in amp_parsed[1])
    )
    if (tgt_name in ("exp2", "exp2_w2", "exp2_w4", "exp2_wide", "exp2_w16", "cos", "cos_wide", "tanh", "log1p", "erf")) and not uses_sqrt:
        lo_cert = float(tg.lo)
        hi_cert = float(tg.hi)
        if tg.open_left and hi_cert > lo_cert:
            grid = np.geomspace(lo_cert, hi_cert, n_iv + 1)
            # Ensure uniform upper resolution as well
            grid = np.unique(np.concatenate([grid, np.linspace(lo_cert, hi_cert, max(65, n_iv // 2 + 1))]))
        else:
            grid = np.linspace(lo_cert, hi_cert, n_iv + 1)

        def eval_box(a_mp, b_mp):
            m_mp = (a_mp + b_mp) / 2
            h_mp = (b_mp - a_mp) / 2
            x_tm = TaylorModel.var_x(m_mp, h_mp)
            y_tm = eval_tm(x_tm)
            t_tm = _target_tm(tgt_name, m_mp, h_mp)
            diff_tm = y_tm - t_tm
            err_iv = (diff_tm / t_tm).total_range() if tg.kind == "rel" else diff_tm.total_range()
            # Absolute magnitude interval [min|err|, max|err|]
            abs_iv = abs(err_iv)
            hi_b = mp.mpf(abs_iv.b)
            lo_b = mp.mpf(abs_iv.a)
            # Also point error at midpoint m_mp for exact lower bound on global sup
            ym = eval_mp_pt(m_mp)
            tm = _target_mp(tgt_name, m_mp)
            mid_e = abs((ym - tm) / tm) if tg.kind == "rel" else abs(ym - tm)
            return hi_b, lo_b, mid_e

        pole_free = True
        max_lower = real_samp_max
        # Max-heap keyed by -hi_b (branch-and-bound on the worst box)
        heap = []
        uid = 0
        try:
            for a, b in zip(grid[:-1], grid[1:]):
                a_mp = mp.mpf(float(a))
                b_mp = mp.mpf(float(b))
                hi_b, lo_b, mid_e = eval_box(a_mp, b_mp)
                boxes_used += 1
                if not mp.isfinite(hi_b):
                    pole_free = False
                    break
                if mid_e > max_lower:
                    max_lower = mid_e
                if lo_b > max_lower:
                    max_lower = lo_b
                heapq.heappush(heap, (-float(hi_b), uid, a_mp, b_mp, hi_b, lo_b))
                uid += 1

            while pole_free and heap and boxes_used < max_boxes:
                _, _, a_mp, b_mp, hi_b, lo_b = heapq.heappop(heap)
                if hi_b <= max_lower * (1 + rel_tol):
                    # Top upper bound is already within rel_tol of proven lower bound!
                    heapq.heappush(heap, (-float(hi_b), uid, a_mp, b_mp, hi_b, lo_b))
                    break
                if (b_mp - a_mp) <= mp.mpf("1e-13"):
                    heapq.heappush(heap, (-float(hi_b), uid, a_mp, b_mp, hi_b, lo_b))
                    break
                mid_mp = (a_mp + b_mp) / 2
                for sa, sb in ((a_mp, mid_mp), (mid_mp, b_mp)):
                    s_hi, s_lo, s_mid = eval_box(sa, sb)
                    boxes_used += 1
                    if not mp.isfinite(s_hi):
                        pole_free = False
                        break
                    if s_mid > max_lower:
                        max_lower = s_mid
                    if s_lo > max_lower:
                        max_lower = s_lo
                    heapq.heappush(heap, (-float(s_hi), uid, sa, sb, s_hi, s_lo))
                    uid += 1
        except (ZeroDivisionError, ValueError):
            pole_free = False

        iv_pole_free = pole_free
        if pole_free and heap:
            max_iv = max(item[4] for item in heap)
            iv_max_err = float(max_iv)
            iv_digits = -math.log10(iv_max_err) if iv_max_err > 0 else float("inf")

    return {
        "target": tgt_name,
        "kind": tg.kind,
        "ulp_unit": "ulp(f)" if tg.kind == "rel" else "ulp(1)",
        "domain_cert": [float(tg.lo), float(tg.hi)],
        "real_sampled_err": real_samp_f,
        "real_sampled_digits": real_samp_dig,
        "f64_unseen_err": f64_err,
        "f64_digits": f64_dig,
        "f64_max_ulp": max_ulp,
        "iv_pole_free": iv_pole_free,
        "iv_bound_err": iv_max_err,
        "iv_bound_digits": iv_digits,
        "iv_boxes": boxes_used,
    }


def _certify_front_json(jf: Path, label: str):
    d = json.loads(jf.read_text(encoding="utf-8"))
    bp = d["best_program"]
    res = certify_program(
        d["target"],
        bp["core_code"],
        bp.get("amp_code"),
        bp.get("betas"),
        theta=bp.get("theta"),
        theta_lo=bp.get("theta_lo"),
        betas_lo=bp.get("betas_lo"),
    )
    res["label"] = f"{label} ({bp['ops']} ops, |C|={bp['core_ops']}, |A|={bp['amp_ops']}, k={bp['k']})"
    return res


def main():
    repo_root = Path(__file__).resolve().parents[1]
    results = []

    def _emit(r):
        iv_s = (
            f"{r['iv_bound_err']:.3e} ({r['iv_bound_digits']:.2f} dig, {r['iv_boxes']} boxes)"
            if r["iv_pole_free"]
            else ("POLE/FAIL" if r["iv_pole_free"] is False else "-")
        )
        print(
            f"{r['label']:52s} | real={r['real_sampled_err']:.3e} ({r['real_sampled_digits']:.2f}) "
            f"| f64={r['f64_unseen_err']:.2e} ({r['f64_digits']:.2f}, {r['f64_max_ulp']:.2e} {r['ulp_unit']}) "
            f"| IV={iv_s}",
            flush=True,
        )

    paper_cases = [("exp2", 10), ("cos", 11), ("cos", 13), ("erf", 5)]
    for tgt, ops in paper_cases:
        code = PAPER_PROGRAMS[tgt][ops]
        body = "\n".join("    " + ln.strip() for ln in code.strip().splitlines() if ln.strip())
        res = certify_program(tgt, f"def core(x):\n{body}\n")
        res["label"] = f"Paper {tgt} ({ops} ops)"
        _emit(res)
        results.append(res)

    # All 5 seeds of Priority 1 exp2 106-bit dd
    for s in range(5):
        jf = repo_root / "results" / "exp2_zk_dd_300s_5s" / "seed_fronts" / f"exp2_seed_{s:03d}_front.json"
        if jf.exists():
            res = _certify_front_json(jf, f"exp2 dd seed {s}")
            _emit(res)
            results.append(res)

    # Representative high-accuracy exp2_wide programs
    wide_cases = [
        ("exp2_wide_abl_nopullback_300s_5s", "exp2_wide_seed_003_front.json", "exp2_wide nopb s3"),
        ("exp2_wide_abl_nopullback_300s_5s", "exp2_wide_seed_004_front.json", "exp2_wide nopb s4"),
        ("exp2_wide_abl_nofp_300s_5s", "exp2_wide_seed_002_front.json", "exp2_wide nofp s2"),
    ]
    for folder, fname, lbl in wide_cases:
        jf = repo_root / "results" / folder / "seed_fronts" / fname
        if jf.exists():
            res = _certify_front_json(jf, lbl)
            _emit(res)
            results.append(res)


if __name__ == "__main__":
    main()
