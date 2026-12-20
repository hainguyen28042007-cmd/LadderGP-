"""Pull-back screening: predict, before any search, which amplifier ladders help.

A ladder L = (A, beta, k) represents programs f = A_beta^k o C.  Its core has to
approximate the *pulled-back target* h_L = A_beta^{-k} o g.  A cheap classical
surrogate -- weighted (n, m) rational minimax fits of h_L on Chebyshev nodes,
composed back through A^k and measured end-to-end against g -- yields a predicted
(operation count -> error) front for every ladder, and a set of seed cores.

Everything is target-agnostic: amplifiers are enumerated from the operator set
alone and no target-specific identity is supplied.
"""
import itertools
import math
import os
import pickle

import numpy as np
from numpy.polynomial import Polynomial
from numpy.polynomial import chebyshev as npcheb

from .dag import Prog, identity, is_degenerate_amp, is_square_amp
from .fitting import pullback

AMP_OPS = "+-*/"
_EPS_F64 = float(np.finfo(np.float64).eps) * 0.5   # ~1.11e-16
_EPS_DD = 2.0 ** -105                                # ~2.47e-32
_ROUND_FLOOR_CAP = {"f64": 3e-13, "dd": 1e-15}


# =========================================================================== library
def _enumerate(max_ops, max_consts, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    y_probe = rng.uniform(0.3, 1.7, 9)
    c_probe = rng.uniform(0.4, 1.6, (3, max(1, max_consts)))
    seen, out = set(), []

    def signature(prog, sign):
        sig = []
        for row in c_probe:
            with np.errstate(all="ignore"):
                v = prog.eval(y_probe, sign * row[:prog.n_consts()])
            if not np.all(np.isfinite(v)):
                return None
            sig.append(np.round(v, 9))
        return tuple(np.concatenate(sig))

    def emit(nodes, out_uid):
        prog = Prog(nodes, out_uid).prune()
        if prog.cost() == 0 or prog.n_consts() > max_consts or is_degenerate_amp(prog):
            return
        s_pos = signature(prog, 1.0)
        if s_pos is None:
            return
        s_neg = signature(prog, -1.0) if prog.n_consts() else s_pos
        # beta and -beta span the same family: one canonical representative
        key = (prog.n_consts(), min(s_pos, s_neg or s_pos))
        if key not in seen:
            seen.add(key)
            out.append(prog)

    def rec(nodes, n_const, uid):
        n_ops = sum(1 for n in nodes if n[1] != "c")
        if n_ops:
            emit(nodes, nodes[-1][0])
        if n_ops == max_ops:
            return
        operands = [0] + [n[0] for n in nodes]
        for new_const in ((False, True) if n_const < max_consts else (False,)):
            base, ops_, u = nodes, operands, uid
            if new_const:
                base = nodes + [[u, "c", 1.0, None]]
                ops_ = operands + [u]
                u += 1
            for op in AMP_OPS:
                for a, b in itertools.product(ops_, repeat=2):
                    if new_const and base[-1][0] not in (a, b):
                        continue  # a new constant is used by the node that introduces it
                    if op in "+*" and a > b:
                        continue  # commutativity
                    rec(base + [[u, op, a, b]], n_const + new_const, u + 1)

    rec([], 0, 1)
    return out


def enumerate_amplifiers(max_ops=3, max_consts=1, cache=True):
    """All semantically distinct non-affine amplifiers with <= max_ops operations.

    The library depends only on (max_ops, max_consts), never on the target, so it
    is cached on disk after the first enumeration.
    """
    path = os.path.join(os.path.expanduser("~"), ".cache", "laddergp",
                        f"amp_library_ops{max_ops}_c{max_consts}.pkl")
    if cache and os.path.exists(path):
        with open(path, "rb") as fh:
            return [Prog(n, o) for n, o in pickle.load(fh)]
    amps = _enumerate(max_ops, max_consts)
    if cache:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump([(a.nodes, a.out) for a in amps], fh)
    return amps


def amp_label(amp):
    return " ; ".join(line.strip() for line in amp.to_code().splitlines()[1:])


# =========================================================================== surrogate
def _cheb_vander(t, deg):
    V = np.empty((t.size, deg + 1))
    V[:, 0] = 1.0
    if deg >= 1:
        V[:, 1] = t
    for j in range(2, deg + 1):
        V[:, j] = 2 * t * V[:, j - 1] - V[:, j - 2]
    return V


def compose_ladder(amp, betas, y):
    out = y
    for b in betas:
        out = amp.eval(out, np.atleast_1d(b))
    return out


def _err(f, g, kind):
    with np.errstate(all="ignore"):
        e = np.abs(f - g) / (np.abs(g) if kind == "rel" else 1.0)
    return float(np.max(e)) if np.all(np.isfinite(e)) else np.inf


def _fit_rational(t, h, w, n, m, lawson, sk):
    """Weighted (n, m) Chebyshev-basis rational fit: SK linearization + Lawson."""
    Vn, Vm = _cheb_vander(t, n), _cheb_vander(t, m)
    q = np.ones_like(t)
    lw = np.ones_like(t)
    best = None
    for _ in range(lawson + 1):
        for _ in range(sk if m else 1):
            ww = w * np.sqrt(lw) / np.maximum(np.abs(q), 1e-300)
            with np.errstate(all="ignore"):
                A = np.hstack([Vn, -(h[:, None] * Vm[:, 1:])]) * ww[:, None]
                rhs = h * ww
            if not (np.all(np.isfinite(A)) and np.all(np.isfinite(rhs))):
                return None
            try:
                sol = np.linalg.lstsq(A, rhs, rcond=None)[0]
            except np.linalg.LinAlgError:
                return None  # numerically hopeless ladder: treat as invalid
            a, b = sol[:n + 1], np.concatenate([[1.0], sol[n + 1:]])
            q = Vm @ b
        if m and np.min(q) <= 0:
            return None  # denominator changes sign on the grid: pole
        with np.errstate(all="ignore"):
            res = np.abs((Vn @ a) / q - h) * w
        e = float(np.max(res))
        if not np.isfinite(e):
            return None if best is None else (best[1], best[2])
        if best is None or e < best[0]:
            best = (e, a, b)
        lw = lw * np.maximum(res / max(e, 1e-300), 1e-6)
        lw /= lw.mean()
    return best[1], best[2]


def rational_ops(n, m, seed_style="horner"):
    """Operation count of a (n, m) rational core under 'horner' or Euclidean 'cf' form."""
    if not m or seed_style != "cf":
        return 2 * n + (2 * m if m else 0)
    if n >= m:
        return 2 * n + m
    if n == m - 1:
        return 3 * m - 1
    # n < m - 1: 1 / (Q / P) where deg(Q/P) = m - n
    return 2 * (m - n) + 1 + (3 * n if n else 0)


SURROGATE_TYPES = ([(n, 0) for n in range(0, 9)] +
                   [(n, m) for n in range(1, 7) for m in range(1, 5)])
FAST_TYPES = [(2, 0), (4, 0), (6, 0), (2, 1), (3, 2)]


# Generic core families: R(x), R(x^2) and x*R(x^2).  They cost 0, 1 and 2 extra
# operations and cover even/odd structure without any target-specific knowledge.
VARIABLES = {"x": 0, "x2": 1, "x_x2": 2}


def predicted_front(tg, amp, beta, k, cmax=16, n_nodes=200, fast=False,
                    return_meta=False, seed_style="horner"):
    """Predicted {ops: (error, n, m, cheb_num, cheb_den, lo, hi, var)} of f = A_beta^k(core)."""
    x = tg.nodes(n_nodes)
    g = tg.g(x)
    betas = [np.atleast_1d(beta)] * k if (k and amp.cost()) else []
    with np.errstate(all="ignore"):
        h = pullback(amp, betas, g, x=x) if betas else g.copy()
        if h is None or not np.all(np.isfinite(h)):
            return ({}, np.inf) if return_meta else {}
        # first-order error transfer |d A^k / dh| in the target's error norm
        eps = 1e-6 * np.maximum(np.abs(h), 1e-3)
        dA = ((compose_ladder(amp, betas, h + eps) - compose_ladder(amp, betas, h - eps)) / (2 * eps)
              if betas else np.ones_like(h))
    w0 = np.abs(dA) / (np.abs(g) if tg.kind == "rel" else 1.0)
    if not np.all(np.isfinite(w0)) or np.max(w0) <= 0:
        return ({}, np.inf) if return_meta else {}
    round_floor = float(np.max(np.abs(h) * w0)) * _EPS_F64 if betas else _EPS_F64
    xt = tg.test(1201)
    gt = tg.g(xt)
    amp_cost = len(betas) * amp.cost()
    front = {}
    eff_style = "cf" if seed_style == "cf" else "horner"
    for var, extra in VARIABLES.items():
        if var == "x":
            z, zt, hz, w = x, xt, h, w0
        else:
            z, zt = x * x, xt * xt
            hz, w = (h, w0) if var == "x2" else (h / x, w0 * np.abs(x))
        if not np.all(np.isfinite(hz)) or not np.all(np.isfinite(w)) or np.max(w) <= 0:
            continue
        w = w / np.max(w)
        lo, hi = float(np.min(z)), float(np.max(z))
        if hi <= lo:
            continue
        t = 2 * (z - lo) / (hi - lo) - 1
        tt = 2 * (zt - lo) / (hi - lo) - 1
        mult = xt if var == "x_x2" else 1.0
        for n, m in (FAST_TYPES if fast else SURROGATE_TYPES):
            if n == 0 and m == 0 and var != "x":
                continue  # a constant core does not depend on the variable family
            ops = rational_ops(n, m, eff_style) + extra + amp_cost
            if ops > cmax:
                continue
            fit = _fit_rational(t, hz, w, n, m, lawson=2 if fast else 8, sk=2 if fast else 4)
            if fit is None:
                continue
            a, b = fit
            with np.errstate(all="ignore"):
                q = _cheb_vander(tt, m) @ b
                if m and np.min(q) <= 0:
                    continue
                f = compose_ladder(amp, betas, mult * (_cheb_vander(tt, n) @ a) / q)
            e = _err(f, gt, tg.kind)
            if e < front.get(ops, (np.inf,))[0]:
                front[ops] = (e, n, m, a, b, lo, hi, var)
    return (front, round_floor) if return_meta else front


# =========================================================================== 106-bit dd Stage-2 surrogate
def _dd_sum_axis(ah, al):
    """Fast 106-bit reduction along the last axis using padded power-of-2 folding (zero concatenate)."""
    from .dd import dd_add
    n = ah.shape[-1]
    p2 = 1 << (n - 1).bit_length()
    if p2 != n:
        pad_width = [(0, 0)] * (ah.ndim - 1) + [(0, p2 - n)]
        h = np.pad(ah, pad_width)
        l = np.pad(al, pad_width)
    else:
        h, l = ah, al
    while h.shape[-1] > 1:
        half = h.shape[-1] >> 1
        h, l = dd_add(h[..., :half], l[..., :half], h[..., half:], l[..., half:])
    return h[..., 0], l[..., 0]


def _dd_lstsq_mgs(Ah, Al, bh, bl):
    """Batched Modified Gram-Schmidt QR least-squares in 106-bit dd (p <= 12 cols)."""
    from .dd import dd_div, dd_mul, dd_sqrt, dd_sub
    p = Ah.shape[1]
    Qh, Ql = Ah.copy(), Al.copy()
    Rh = np.zeros((p, p), dtype=np.float64)
    Rl = np.zeros((p, p), dtype=np.float64)
    for j in range(p):
        if j > 0:
            ph, pl = dd_mul(Qh[:, :j].T, Ql[:, :j].T, Qh[:, j][None, :], Ql[:, j][None, :])
            rh, rl = _dd_sum_axis(ph, pl)
            Rh[:j, j], Rl[:j, j] = rh, rl
            # Subtract sum_{i<j} Q[:, i] * R[i, j]
            mh, ml = dd_mul(Qh[:, :j].T, Ql[:, :j].T, rh[:, None], rl[:, None])
            for i in range(j):
                Qh[:, j], Ql[:, j] = dd_sub(Qh[:, j], Ql[:, j], mh[i], ml[i])
        nh_arr, nl_arr = _dd_sum_axis(*dd_mul(Qh[:, j][None, :], Ql[:, j][None, :],
                                              Qh[:, j][None, :], Ql[:, j][None, :]))
        nh, nl = float(nh_arr[0]), float(nl_arr[0])
        if not np.isfinite(nh) or nh <= 1e-300:
            return None, None
        snh, snl = dd_sqrt(np.array([nh]), np.array([nl]))
        rh0, rl0 = float(snh[0]), float(snl[0])
        Rh[j, j], Rl[j, j] = rh0, rl0
        Qh[:, j], Ql[:, j] = dd_div(Qh[:, j], Ql[:, j], rh0, rl0)
    yh, yl = _dd_sum_axis(*dd_mul(Qh.T, Ql.T, bh[None, :], bl[None, :]))
    xh = np.zeros(p, dtype=np.float64)
    xl = np.zeros(p, dtype=np.float64)
    for i in range(p - 1, -1, -1):
        sh, sl = float(yh[i]), float(yl[i])
        for j in range(i + 1, p):
            ph, pl = dd_mul(Rh[i, j], Rl[i, j], xh[j], xl[j])
            sh, sl = dd_sub(sh, sl, ph, pl)
        xh[i], xl[i] = dd_div(sh, sl, Rh[i, i], Rl[i, i])
    if not (np.all(np.isfinite(xh)) and np.all(np.isfinite(xl))):
        return None, None
    return xh, xl


def _cheb_vander_dd(th, tl, deg):
    from .dd import dd_mul, dd_sub
    n = th.size
    Vh = np.zeros((n, deg + 1), dtype=np.float64)
    Vl = np.zeros((n, deg + 1), dtype=np.float64)
    Vh[:, 0] = 1.0
    if deg >= 1:
        Vh[:, 1], Vl[:, 1] = th, tl
    if deg >= 2:
        two_th, two_tl = dd_mul(2.0, 0.0, th, tl)
        for j in range(2, deg + 1):
            ph, pl = dd_mul(two_th, two_tl, Vh[:, j - 1], Vl[:, j - 1])
            Vh[:, j], Vl[:, j] = dd_sub(ph, pl, Vh[:, j - 2], Vl[:, j - 2])
    return Vh, Vl


def _matvec_dd(Vh, Vl, ch, cl):
    from .dd import dd_add, dd_mul
    sh = np.zeros(Vh.shape[0], dtype=np.float64)
    sl = np.zeros(Vh.shape[0], dtype=np.float64)
    for j in range(ch.size):
        ph, pl = dd_mul(Vh[:, j], Vl[:, j], ch[j], cl[j])
        sh, sl = dd_add(sh, sl, ph, pl)
    return sh, sl


def _pullback_dd(amp, betas, gh, gl, x):
    from .dd import dd_div, dd_sqrt, dd_sub, prog_eval_dd
    k = len(betas)
    if k == 0 or amp.cost() == 0:
        return gh.copy(), gl.copy()
    if is_square_amp(amp):
        yh, yl = gh.copy(), gl.copy()
        for _ in range(k):
            yh, yl = dd_sqrt(yh, yl)
            if not np.all(np.isfinite(yh)):
                return None, None
        return yh, yl
    cur_h, cur_l = gh.copy(), gl.copy()
    for b in reversed(betas):
        b_arr = np.atleast_1d(b)
        y0 = pullback(amp, [b_arr], cur_h, x=x)
        if y0 is None or not np.all(np.isfinite(y0)):
            return None, None
        yh, yl = y0.copy(), np.zeros_like(y0)
        for _ in range(10):
            fh, fl = prog_eval_dd(amp, yh, yl, b_arr)
            if fh is None:
                return None, None
            rh, rl = dd_sub(fh, fl, cur_h, cur_l)
            _, df = amp.eval_and_dx(yh, b_arr)
            if not np.all(np.isfinite(df)) or np.any(np.abs(df) < 1e-14):
                return None, None
            dh, dl = dd_div(rh, rl, df, np.zeros_like(df))
            yh, yl = dd_sub(yh, yl, dh, dl)
        fh, fl = prog_eval_dd(amp, yh, yl, b_arr)
        if fh is None:
            return None, None
        rh, rl = dd_sub(fh, fl, cur_h, cur_l)
        if np.max(np.abs(rh + rl)) > 1e-26 * max(1.0, float(np.max(np.abs(cur_h)))):
            return None, None
        cur_h, cur_l = yh, yl
    return cur_h, cur_l


def _compose_dd(amp, betas, yh, yl):
    from .dd import prog_eval_dd
    oh, ol = yh, yl
    for b in betas:
        oh, ol = prog_eval_dd(amp, oh, ol, np.atleast_1d(b))
        if oh is None:
            return None, None
    return oh, ol


def predicted_front_dd(tg, amp, beta, k, cmax=16, n_nodes=96, return_meta=False, seed_style="horner"):
    """Target-precision (106-bit dd) rational surrogate predicted front for Stage 2.

    Uses fast float64 LAPACK screening first and runs 106-bit dd QR refinement only on
    (n, m) candidates whose error reaches the amplified float64 rounding zone (or where
    float64 lstsq fails near unity), giving exact dd fronts in a few seconds.
    """
    from .dd import dd_div, dd_mul, dd_sub, get_dd_grid
    x, gh, gl = get_dd_grid(tg, n_nodes, is_nodes=True)
    betas = [np.atleast_1d(beta)] * k if (k and amp.cost()) else []
    hh, hl = _pullback_dd(amp, betas, gh, gl, x) if betas else (gh.copy(), gl.copy())
    if hh is None:
        return ({}, np.inf) if return_meta else {}
    eps = 1e-6 * np.maximum(np.abs(hh), 1e-3)
    if betas:
        ph, pl = _compose_dd(amp, betas, hh + eps, hl)
        mh, ml = _compose_dd(amp, betas, hh - eps, hl)
        if ph is None or mh is None:
            return ({}, np.inf) if return_meta else {}
        dh_, dl_ = dd_sub(ph, pl, mh, ml)
        dA = (dh_ + dl_) / (2.0 * eps)
    else:
        dA = np.ones_like(hh)
    w0 = np.abs(dA) / (np.abs(gh) if tg.kind == "rel" else 1.0)
    if not np.all(np.isfinite(w0)) or np.max(w0) <= 0:
        return ({}, np.inf) if return_meta else {}
    amp_factor = float(np.max(np.abs(hh) * w0)) if betas else 1.0
    round_floor = amp_factor * _EPS_DD
    f64_noise_zone = max(1e-11, amp_factor * _EPS_F64 * 1e4)

    xt, gth, gtl = get_dd_grid(tg, 601, is_nodes=False)
    amp_cost = len(betas) * amp.cost()
    front = {}
    eff_style = "cf" if seed_style == "cf" else "horner"
    max_n = max(n for n, _ in SURROGATE_TYPES)
    max_m = max(m for _, m in SURROGATE_TYPES)

    for var, extra in VARIABLES.items():
        if var == "x":
            zh, zl = x, np.zeros_like(x)
            zth, ztl = xt, np.zeros_like(xt)
            hzh, hzl, w = hh, hl, w0
        else:
            zh, zl = dd_mul(x, 0.0, x, 0.0)
            zth, ztl = dd_mul(xt, 0.0, xt, 0.0)
            if var == "x2":
                hzh, hzl, w = hh, hl, w0
            else:
                hzh, hzl = dd_div(hh, hl, x, 0.0)
                w = w0 * np.abs(x)
        if not np.all(np.isfinite(hzh)) or np.max(w) <= 0:
            continue
        w = w / np.max(w)
        lo, hi = float(np.min(zh)), float(np.max(zh))
        if hi <= lo:
            continue
        inv_h, inv_l = dd_div(2.0, 0.0, hi - lo, 0.0)
        sh, sl = dd_sub(zh, zl, lo, 0.0)
        th, tl = dd_sub(*dd_mul(sh, sl, inv_h, inv_l), 1.0, 0.0)
        sth, stl = dd_sub(zth, ztl, lo, 0.0)
        tth, ttl = dd_sub(*dd_mul(sth, stl, inv_h, inv_l), 1.0, 0.0)
        t_f64 = th + tl
        tt_f64 = tth + ttl
        hz_f64 = hzh + hzl

        Vnh_all, Vnl_all = _cheb_vander_dd(th, tl, max(max_n, max_m))
        Vt_all_h, Vt_all_l = _cheb_vander_dd(tth, ttl, max(max_n, max_m))
        neg_hVm_h = np.empty((x.size, max_m + 1), dtype=np.float64)
        neg_hVm_l = np.empty((x.size, max_m + 1), dtype=np.float64)
        for j in range(1, max_m + 1):
            mh_, ml_ = dd_mul(hzh, hzl, Vnh_all[:, j], Vnl_all[:, j])
            neg_hVm_h[:, j], neg_hVm_l[:, j] = -mh_, -ml_

        for n, m in SURROGATE_TYPES:
            if n == 0 and m == 0 and var != "x":
                continue
            ops = rational_ops(n, m, eff_style) + extra + amp_cost
            if ops > cmax:
                continue
            # Fast float64 probe first: only invoke 106-bit dd QR when near the f64 noise zone!
            f64_fit = _fit_rational(t_f64, hz_f64, w, n, m, lawson=4, sk=3)
            need_dd = (f64_fit is None) or (n + m >= 4 and amp_factor >= 4.0)
            e_probe = np.inf
            if f64_fit is not None:
                af, bf = f64_fit
                qth_f, qtl_f = _matvec_dd(Vt_all_h[:, :m + 1], Vt_all_l[:, :m + 1],
                                          bf, np.zeros_like(bf))
                if not (m and np.min(qth_f) <= 0):
                    pth_f, ptl_f = _matvec_dd(Vt_all_h[:, :n + 1], Vt_all_l[:, :n + 1],
                                              af, np.zeros_like(af))
                    cth_f, ctl_f = dd_div(pth_f, ptl_f, qth_f, qtl_f)
                    if var == "x_x2":
                        cth_f, ctl_f = dd_mul(cth_f, ctl_f, xt, 0.0)
                    fh_f, fl_f = _compose_dd(amp, betas, cth_f, ctl_f)
                    if fh_f is not None:
                        dh_f, dl_f = dd_sub(fh_f, fl_f, gth, gtl)
                        if tg.kind == "rel":
                            eh_f, el_f = dd_div(dh_f, dl_f, gth, gtl)
                            e_probe = float(np.max(np.abs(eh_f + el_f)))
                        else:
                            e_probe = float(np.max(np.abs(dh_f + dl_f)))
                if np.isfinite(e_probe) and e_probe <= f64_noise_zone:
                    need_dd = True
            if not need_dd:
                if np.isfinite(e_probe) and e_probe < front.get(ops, (np.inf,))[0]:
                    front[ops] = (e_probe, n, m, af, bf, lo, hi, var)
                continue

            Vnh, Vnl = Vnh_all[:, :n + 1], Vnl_all[:, :n + 1]
            Vmh, Vml = Vnh_all[:, :m + 1], Vnl_all[:, :m + 1]
            q_approx = np.ones_like(x)
            lw = np.ones_like(x)
            best = None
            valid = True
            for _ in range(3):
                for _ in range(3 if m else 1):
                    ww = w * np.sqrt(lw) / np.maximum(np.abs(q_approx), 1e-300)
                    Ah_n, Al_n = dd_mul(Vnh, Vnl, ww[:, None], 0.0)
                    if m:
                        Ah_m, Al_m = dd_mul(neg_hVm_h[:, 1:m + 1], neg_hVm_l[:, 1:m + 1], ww[:, None], 0.0)
                        Ah = np.hstack([Ah_n, Ah_m])
                        Al = np.hstack([Al_n, Al_m])
                    else:
                        Ah, Al = Ah_n, Al_n
                    bh_, bl_ = dd_mul(hzh, hzl, ww, 0.0)
                    sol_h, sol_l = _dd_lstsq_mgs(Ah, Al, bh_, bl_)
                    if sol_h is None:
                        valid = False
                        break
                    ah, al = sol_h[:n + 1], sol_l[:n + 1]
                    bh_c = np.concatenate([[1.0], sol_h[n + 1:]])
                    bl_c = np.concatenate([[0.0], sol_l[n + 1:]])
                    qh, ql = _matvec_dd(Vmh, Vml, bh_c, bl_c)
                    q_approx = qh
                if not valid or (m and np.min(q_approx) <= 0):
                    valid = False
                    break
                ph_, pl_ = _matvec_dd(Vnh, Vnl, ah, al)
                rh_, rl_ = dd_div(ph_, pl_, qh, ql)
                dh_, dl_ = dd_sub(rh_, rl_, hzh, hzl)
                res = np.abs(dh_ + dl_) * w
                e_fit = float(np.max(res))
                if not np.isfinite(e_fit):
                    break
                if best is None or e_fit < best[0]:
                    best = (e_fit, ah, al, bh_c, bl_c)
                lw = lw * np.maximum(res / max(e_fit, 1e-300), 1e-6)
                lw /= lw.mean()
            if not valid or best is None:
                if np.isfinite(e_probe) and e_probe < front.get(ops, (np.inf,))[0]:
                    front[ops] = (e_probe, n, m, af, bf, lo, hi, var)
                continue
            _, ah, al, bh_c, bl_c = best
            qth, qtl = _matvec_dd(Vt_all_h[:, :m + 1], Vt_all_l[:, :m + 1], bh_c, bl_c)
            if m and np.min(qth) <= 0:
                continue
            pth, ptl = _matvec_dd(Vt_all_h[:, :n + 1], Vt_all_l[:, :n + 1], ah, al)
            cth, ctl = dd_div(pth, ptl, qth, qtl)
            if var == "x_x2":
                cth, ctl = dd_mul(cth, ctl, xt, 0.0)
            fh, fl = _compose_dd(amp, betas, cth, ctl)
            if fh is None:
                continue
            dh_, dl_ = dd_sub(fh, fl, gth, gtl)
            if tg.kind == "rel":
                eh_, el_ = dd_div(dh_, dl_, gth, gtl)
                e = float(np.max(np.abs(eh_ + el_)))
            else:
                e = float(np.max(np.abs(dh_ + dl_)))
            if np.isfinite(e_probe) and e_probe < e:
                e, ah_out, bh_out = e_probe, af, bf
            else:
                ah_out, bh_out = ah + al, bh_c + bl_c
            if np.isfinite(e) and e < front.get(ops, (np.inf,))[0]:
                front[ops] = (e, n, m, ah_out, bh_out, lo, hi, var)
    return (front, round_floor) if return_meta else front


def hv_of(front, cmax=16, cmin=1):
    """Discrete HV of {ops: err or (err, ...)} -- same definition as Archive.hypervolume."""
    errs = {o: (v[0] if isinstance(v, tuple) else v) for o, v in front.items()}
    hv, cur = 0.0, 0.0
    for c in range(1, cmax + 1):
        e = min([v for o, v in errs.items() if o <= c], default=np.inf)
        if np.isfinite(e) and e > 0:
            cur = max(cur, -math.log10(e))
        if c >= cmin:
            hv += cur
    return hv


def horner_core(entry):
    """Seed core program for a surrogate entry: rational_ops(n, m) + VARIABLES[var] ops."""
    _, n, m, a, b, lo, hi, var = entry
    lin = Polynomial([-(hi + lo) / (hi - lo), 2.0 / (hi - lo)])  # t(x)
    p = Polynomial(npcheb.cheb2poly(a))(lin).coef
    q = Polynomial(npcheb.cheb2poly(b))(lin).coef if m else np.array([1.0])
    p = np.pad(p, (0, max(0, n + 1 - p.size)))[:n + 1]
    q = np.pad(q, (0, max(0, m + 1 - q.size)))[:m + 1]
    if m:
        p, q = p / q[m], q / q[m]
    nodes, uid = [], [1]

    def new(op, a_, b_):
        nodes.append([uid[0], op, a_, b_]); uid[0] += 1
        return uid[0] - 1

    def const(v):
        return new("c", float(v), None)

    z = 0 if var == "x" else new("*", 0, 0)  # shared x*x node for even/odd families

    if n == 0:
        num = const(p[0])
    else:
        num = new("*", const(p[n]), z)
        num = new("+", num, const(p[n - 1]))
        for j in range(n - 2, -1, -1):
            num = new("+", new("*", num, z), const(p[j]))
    out = num
    if m:
        den = new("+", z, const(q[m - 1]))
        for j in range(m - 2, -1, -1):
            den = new("+", new("*", den, z), const(q[j]))
        out = new("/", num, den)
    if var == "x_x2":
        out = new("*", out, 0)
    return Prog(nodes, out)


def cf_core(entry):
    """Continued-fraction (Euclidean J-fraction) seed core for a surrogate entry.

    Converts P(z)/Q(z) via iterative Euclidean polynomial long division so monic
    inner quotients (z + d_j) require zero multiplications (e.g. 6 ops for (2,2) vs
    8 Horner ops; 9 ops for (3,3) vs 12 Horner ops). Falls back to horner_core if
    any intermediate remainder is numerically degenerate.
    """
    _, n, m, a, b, lo, hi, var = entry[:8]
    h_prog = horner_core(entry)
    if not m:
        return h_prog
    lin = Polynomial([-(hi + lo) / (hi - lo), 2.0 / (hi - lo)])
    p = Polynomial(npcheb.cheb2poly(a))(lin).coef
    q = Polynomial(npcheb.cheb2poly(b))(lin).coef
    p = np.pad(p, (0, max(0, n + 1 - p.size)))[:n + 1]
    q = np.pad(q, (0, max(0, m + 1 - q.size)))[:m + 1]
    if abs(q[m]) < 1e-30:
        return h_prog
    p, q = p / q[m], q / q[m]

    def _strip(c_desc, tol):
        idx = 0
        while idx < len(c_desc) - 1 and abs(c_desc[idx]) <= tol:
            idx += 1
        return c_desc[idx:]

    # Decompose P(z)/Q(z) into [(quo_desc, c_num), ...] via Euclidean division
    num_d = _strip(p[::-1].astype(float), 0.0)
    den_d = _strip(q[::-1].astype(float), 0.0)
    steps = []
    for _ in range(m + 2):
        if abs(den_d[0]) < 1e-30:
            return h_prog
        num_d = num_d / den_d[0]
        den_d = den_d / den_d[0]
        if len(den_d) == 1:
            steps.append((num_d, None))
            break
        quo, rem = np.polydiv(num_d, den_d)
        scale_ref = max(float(np.max(np.abs(num_d))), float(np.max(np.abs(den_d))), 1e-30)
        rem = _strip(rem, 1e-12 * scale_ref)
        if len(rem) == 1 and abs(rem[0]) <= 1e-12 * scale_ref:
            steps.append((quo, None))
            break
        c_num = float(rem[0])
        rem_monic = rem / c_num
        steps.append((quo, c_num))
        num_d, den_d = den_d, rem_monic
    else:
        return h_prog

    nodes, uid = [], [1]

    def new(op, a_, b_):
        nodes.append([uid[0], op, a_, b_]); uid[0] += 1
        return uid[0] - 1

    def const(v):
        return new("c", float(v), None)

    z = 0 if var == "x" else new("*", 0, 0)

    def _build_poly_plus_tail(quo_desc, tail_node):
        q_asc = quo_desc[::-1]
        deg = len(q_asc) - 1
        while deg > 0 and abs(q_asc[deg]) <= 1e-15:
            deg -= 1
        q_asc = q_asc[:deg + 1]
        if deg == 0:
            if tail_node is None:
                return const(q_asc[0])
            if abs(q_asc[0]) <= 1e-15:
                return tail_node
            return new("+", tail_node, const(q_asc[0]))
        if deg == 1 and abs(q_asc[1] - 1.0) <= 1e-12:
            # Monic linear quotient (z + d): zero multiplications!
            cur = z if tail_node is None else new("+", z, tail_node)
            if abs(q_asc[0]) > 1e-15:
                cur = new("+", cur, const(q_asc[0]))
            return cur
        # General polynomial Horner + optional tail
        cur = z if abs(q_asc[deg] - 1.0) <= 1e-12 else new("*", const(q_asc[deg]), z)
        cur = cur if abs(q_asc[deg - 1]) <= 1e-15 else new("+", cur, const(q_asc[deg - 1]))
        for j in range(deg - 2, -1, -1):
            cur = new("*", cur, z)
            if abs(q_asc[j]) > 1e-15:
                cur = new("+", cur, const(q_asc[j]))
        return cur if tail_node is None else new("+", cur, tail_node)

    cur_node = None
    for quo_desc, c_num in reversed(steps):
        if c_num is None:
            cur_node = _build_poly_plus_tail(quo_desc, None)
        else:
            frac = new("/", const(c_num), cur_node)
            cur_node = _build_poly_plus_tail(quo_desc, frac)

    out = new("*", cur_node, 0) if var == "x_x2" else cur_node
    cf_prog = Prog(nodes, out)
    if cf_prog.cost() > h_prog.cost():
        return h_prog
    # Verify numerical equivalence on [lo, hi] before accepting
    z_lo, z_hi = max(lo, 1e-6) if var != "x" else lo, hi
    x_chk = np.sqrt(np.linspace(max(0.0, z_lo), max(1e-6, z_hi), 17)) if var != "x" else np.linspace(lo, hi, 17)
    with np.errstate(all="ignore"):
        v_h = h_prog.eval(x_chk)
        v_cf = cf_prog.eval(x_chk)
    if not (np.all(np.isfinite(v_cf)) and np.all(np.isfinite(v_h))):
        return h_prog
    ref_scale = max(float(np.max(np.abs(v_h))), 1.0)
    if float(np.max(np.abs(v_cf - v_h))) > 1e-7 * ref_scale:
        return h_prog
    return cf_prog


def seed_cores_for_entry(entry, seed_style="horner"):
    """Return 1 or 2 seed Prog objects for a surrogate entry under seed_style."""
    if seed_style == "cf":
        return [cf_core(entry)]
    if seed_style == "both":
        h = horner_core(entry)
        c = cf_core(entry)
        return [c, h] if c.cost() < h.cost() else [h]
    return [horner_core(entry)]


# =========================================================================== screening
def beta_grid(n=4):
    mags = np.geomspace(1e-3, 1e1, n)
    return np.concatenate([-mags[::-1], mags])


def stage1_score(tg, amp, cmax=16, betas=None):
    """Coarse score of one amplifier: best fast-surrogate HV at a shallow depth."""
    k = max(1, min(2, (cmax - 4) // max(1, amp.cost())))
    best, best_b = -np.inf, None
    for b in (beta_grid() if betas is None else betas) if amp.n_consts() else [np.zeros(0)]:
        fr = predicted_front(tg, amp, b, k, cmax, fast=True)
        if fr:
            hv = hv_of(fr, cmax, 1)
            if hv > best:
                best, best_b = hv, np.atleast_1d(b)
    return best, best_b


def stage2_ladder(tg, amp, k, beta0, cmax=16, cmin=7, precision="f64", seed_style="horner"):
    """Refine beta locally (fast surrogate), then score the ladder with the full surrogate."""
    if amp.n_consts():
        b = float(np.atleast_1d(beta0)[0])
        for step in (0.5, 0.25, 0.1, 0.04):
            cands = [b * 10 ** (s * step) for s in (-1, 0, 1)]
            scored = [(hv_of(predicted_front(tg, amp, c, k, cmax, fast=True, seed_style=seed_style), cmax, 1), c)
                      for c in cands]
            b = max(scored)[1]
        beta = np.array([b])
    else:
        beta = np.zeros(0)
    pf_fn = predicted_front_dd if precision == "dd" else predicted_front
    fr, rfloor = pf_fn(tg, amp, beta, k, cmax, return_meta=True, seed_style=seed_style)
    return {"amp": amp, "beta": beta, "k": k, "front": fr, "hv": hv_of(fr, cmax, cmin),
            "round_floor": float(rfloor)}


def screen(tg, amps=None, K=6, cmax=16, cmin=7, keep=8, mapper=map, verbose=False,
           precision="f64", ray_cap=False, seed_style="horner"):
    """Rank ladders (A, beta, k) by predicted HV(cmin..cmax)."""
    amps = enumerate_amplifiers() if amps is None else amps
    s1 = list(mapper(_stage1_task, [(tg.name, a, cmax) for a in amps]))
    ranked = sorted([(hv, b, a) for (hv, b), a in zip(s1, amps) if np.isfinite(hv)],
                    key=lambda t: -t[0])
    jobs = [(tg.name, None, 0, None, cmax, cmin, precision, seed_style)]
    for _, b, a in ranked[:keep]:
        k_lim = ((cmax - 2) // max(1, a.cost())) if ray_cap else K
        jobs += [(tg.name, a, k, b, cmax, cmin, precision, seed_style) for k in range(1, k_lim + 1)
                 if k * a.cost() <= cmax - 2]
    rows = [r for r in mapper(_stage2_task, jobs) if r["front"]]
    rows.sort(key=lambda r: -r["hv"])
    if verbose:
        print(f"[screen] {tg.name} ({precision}): library={len(amps)} pullback-valid={len(ranked)}")
        for r in rows[:8]:
            print(f"  hv={r['hv']:6.2f} k={r['k']} beta={np.round(r['beta'], 4)} A: {amp_label(r['amp'])}")
    return rows


def _stage1_task(args):
    from .targets import TARGETS
    name, amp, cmax = args
    return stage1_score(TARGETS[name], amp, cmax)


def _stage2_task(args):
    from .targets import TARGETS
    seed_style = "horner"
    if len(args) == 6:
        name, amp, k, b, cmax, cmin = args
        precision = "f64"
    elif len(args) == 7:
        name, amp, k, b, cmax, cmin, precision = args
    else:
        name, amp, k, b, cmax, cmin, precision, seed_style = args
    tg = TARGETS[name]
    if amp is None:
        pf_fn = predicted_front_dd if precision == "dd" else predicted_front
        fr, rfloor = pf_fn(tg, identity(), np.zeros(0), 0, cmax, return_meta=True, seed_style=seed_style)
        return {"amp": identity(), "beta": np.zeros(0), "k": 0, "front": fr,
                "hv": hv_of(fr, cmax, cmin), "round_floor": float(rfloor)}
    return stage2_ladder(tg, amp, k, b, cmax, cmin, precision=precision, seed_style=seed_style)


def merge_fronts(a, b):
    out = dict(a)
    for o, v in b.items():
        if o not in out or v[0] < out[o][0]:
            out[o] = v
    return out


def select_portfolio(rows, cmax=16, cmin=7, size=4, min_gain=1.0):
    """Greedy portfolio maximizing predicted union HV (facility location, submodular)."""
    flat = next(r for r in rows if r["k"] == 0)
    chosen, union = [flat], dict(flat["front"])
    pool = [r for r in rows if r is not flat]
    while pool and len(chosen) < size:
        base = hv_of(union, cmax, cmin)
        gains = [hv_of(merge_fronts(union, r["front"]), cmax, cmin) - base for r in pool]
        i = int(np.argmax(gains))
        if gains[i] < min_gain:
            break
        chosen.append(pool.pop(i))
        union = merge_fronts(union, chosen[-1]["front"])
    return chosen, hv_of(union, cmax, cmin)


def select_ray_portfolio(rows, cmax=16, cmin=7, size=4, min_gain=1.0, precision="f64"):
    """Greedy submodular portfolio over distinct Amplifier Rays (union over valid rungs k).

    Rungs whose first-order floating-point rounding floor exceeds the precision cap
    (3e-13 in f64, 1e-15 in dd) are automatically excluded so ray evaluation does
    not waste budget on rounding-dominated depths.
    """
    flat = next(r for r in rows if r["k"] == 0)
    cap = _ROUND_FLOOR_CAP.get(precision, 3e-13)
    grouped = {}
    for r in rows:
        if r["k"] == 0:
            continue
        if r.get("round_floor", 0.0) > cap:
            continue
        key = amp_label(r["amp"])
        g = grouped.get(key)
        if g is None:
            g = {
                "is_ray": True,
                "amp": r["amp"],
                "ks": [],
                "betas_by_k": {},
                "fronts_by_k": {},
                "front": {},
                "front_k_src": {},
            }
            grouped[key] = g
        k = int(r["k"])
        g["ks"].append(k)
        g["betas_by_k"][k] = np.asarray(r["beta"], float)
        g["fronts_by_k"][k] = r["front"]
        for o, v in r["front"].items():
            if o not in g["front"] or v[0] < g["front"][o][0]:
                g["front"][o] = v
                g["front_k_src"][o] = k
    ray_rows = [flat]
    for g in grouped.values():
        g["ks"].sort()
        k_best = max(g["ks"], key=lambda kk: hv_of(g["fronts_by_k"][kk], cmax, cmin))
        g["k"] = max(g["ks"])
        g["beta"] = g["betas_by_k"][k_best]
        g["hv"] = hv_of(g["front"], cmax, cmin)
        ray_rows.append(g)
    ray_rows.sort(key=lambda r: -r["hv"] if r.get("k", 0) > 0 else -1.0)
    return select_portfolio(ray_rows, cmax=cmax, cmin=cmin, size=size, min_gain=min_gain)
