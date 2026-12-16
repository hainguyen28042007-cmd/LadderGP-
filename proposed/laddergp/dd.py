"""Vectorized double-double (106-bit / ~31 decimal digits) arithmetic and polish for extended-precision LadderGP."""
import numpy as np

_SPLIT = 134217729.0  # 2**27 + 1 (Veltkamp splitter for IEEE-754 binary64)


def two_sum(a, b):
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def dd_add(ah, al, bh, bl):
    sh, sl = two_sum(ah, bh)
    th, tl = two_sum(al, bl)
    sh, e = two_sum(sh, sl + th)
    return two_sum(sh, e + tl)


def dd_sub(ah, al, bh, bl):
    return dd_add(ah, al, -bh, -bl)


def two_prod(a, b):
    p = a * b
    ca = _SPLIT * a
    ah = ca - (ca - a)
    al = a - ah
    cb = _SPLIT * b
    bh = cb - (cb - b)
    bl = b - bh
    err = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, err


def dd_mul(ah, al, bh, bl):
    ph, pl = two_prod(ah, bh)
    pl = pl + (ah * bl + al * bh)
    return two_sum(ph, pl)


def dd_div(ah, al, bh, bl):
    q1 = ah / bh
    rh, rl = dd_mul(q1, 0.0, bh, bl)
    sh, sl = dd_add(ah, al, -rh, -rl)
    q2 = sh / bh
    rh, rl = dd_mul(q2, 0.0, bh, bl)
    sh, sl = dd_add(sh, sl, -rh, -rl)
    q3 = sh / bh
    qh, ql = two_sum(q1, q2)
    return dd_add(qh, ql, q3, 0.0)


def dd_sqrt(ah, al):
    y = np.where(ah > 0.0, np.sqrt(np.maximum(ah, 0.0)), np.nan)
    yh, yl = two_prod(y, y)
    rh, rl = dd_add(ah, al, -yh, -yl)
    dy = rh / (2.0 * y)
    return two_sum(y, dy)


def prog_eval_dd(prog, x_hi, x_lo, const_hi, const_lo=None):
    """Evaluate a Prog DAG in vectorized double-double arithmetic."""
    shape = np.shape(x_hi)
    xh = np.asarray(x_hi, dtype=np.float64)
    xl = np.zeros(shape, dtype=np.float64) if x_lo is None else np.asarray(x_lo, dtype=np.float64)
    vh = {0: xh}
    vl = {0: xl}
    ci = 0
    if const_lo is None:
        const_lo = np.zeros(len(const_hi), dtype=np.float64)

    with np.errstate(all="ignore"):
        for uid, op, a, b in prog.nodes:
            if op == "c":
                if uid in prog.fixed_consts:
                    val_h = float(a)
                    val_l = 0.0
                else:
                    val_h = float(const_hi[ci])
                    val_l = float(const_lo[ci])
                vh[uid] = np.full(shape, val_h, dtype=np.float64)
                vl[uid] = np.full(shape, val_l, dtype=np.float64)
                ci += 1
            elif op == "+":
                vh[uid], vl[uid] = dd_add(vh[a], vl[a], vh[b], vl[b])
            elif op == "-":
                vh[uid], vl[uid] = dd_sub(vh[a], vl[a], vh[b], vl[b])
            elif op == "*":
                vh[uid], vl[uid] = dd_mul(vh[a], vl[a], vh[b], vl[b])
            elif op == "/":
                vh[uid], vl[uid] = dd_div(vh[a], vl[a], vh[b], vl[b])
            elif op == "sqrt":
                vh[uid], vl[uid] = dd_sqrt(vh[a], vl[a])
            else:
                raise ValueError(f"Unsupported op {op!r}")
        out_h = vh[prog.out]
        out_l = vl[prog.out]
        if not (np.all(np.isfinite(out_h)) and np.all(np.isfinite(out_l))):
            return None, None
        return out_h, out_l


def forward_dd(core, amp, th_h, th_l, bs_h, bs_l, x_hi, x_lo=None):
    """Evaluate A^{(k)}(C(x)) in vectorized double-double."""
    yh, yl = prog_eval_dd(core, x_hi, x_lo, th_h, th_l)
    if yh is None:
        return None, None
    for r_idx in range(len(bs_h)):
        yh, yl = prog_eval_dd(amp, yh, yl, bs_h[r_idx], bs_l[r_idx])
        if yh is None:
            return None, None
    return yh, yl


_DD_GRID_CACHE = {}


def get_dd_grid(tg, n_pts: int, *, is_nodes: bool = True):
    """Return cached (x_arr, g_hi, g_lo) for tg.nodes(n_pts) or tg.test(n_pts)."""
    key = (tg.name, int(n_pts), bool(is_nodes), False)
    if key not in _DD_GRID_CACHE:
        x = tg.nodes(n_pts) if is_nodes else tg.test(n_pts)
        gh, gl = dd_target_grid(tg.name, x)
        _DD_GRID_CACHE[key] = (x, gh, gl)
    return _DD_GRID_CACHE[key]


def get_dd_unseen(tg, n_test: int = 100_001):
    """Return cached (xu, g_hi, g_lo) for tg.unseen_test(n_test)."""
    key = (tg.name, int(n_test), False, True)
    if key not in _DD_GRID_CACHE:
        xu = tg.unseen_test(n_test)
        gh, gl = dd_target_grid(tg.name, xu)
        _DD_GRID_CACHE[key] = (xu, gh, gl)
    return _DD_GRID_CACHE[key]


def dd_target_grid(tgt_name: str, x_arr: np.ndarray):
    """Compute exact target values (g_hi, g_lo) in 50-digit mpmath for float64 inputs x_arr."""
    import mpmath as mp
    mp.mp.dps = 50
    gh = np.empty(len(x_arr), dtype=np.float64)
    gl = np.empty(len(x_arr), dtype=np.float64)
    ln2 = mp.log(2)
    for i, xv in enumerate(x_arr):
        xm = mp.mpf(float(xv))
        if tgt_name in ("exp2", "exp2_wide"):
            yv = mp.exp(xm * ln2)
        elif tgt_name in ("cos", "cos_wide"):
            yv = mp.cos(xm)
        elif tgt_name == "tanh":
            yv = mp.tanh(xm)
        elif tgt_name == "log1p":
            yv = mp.log1p(xm)
        elif tgt_name == "erf":
            yv = mp.erf(xm)
        elif tgt_name == "bessel":
            yv = mp.besseli(mp.mpf("0.5"), xm)
        elif tgt_name == "airy":
            yv = mp.airyai(-7 * xm)
        else:
            raise ValueError(f"Unknown target {tgt_name!r}")
        hi = float(yv)
        lo = float(yv - mp.mpf(hi))
        gh[i] = hi
        gl[i] = lo
    return gh, gl


def max_err_dd(core, amp, th_h, th_l, bs_h, bs_l, x_hi, g_hi, g_lo, kind: str) -> float:
    yh, yl = forward_dd(core, amp, th_h, th_l, bs_h, bs_l, x_hi)
    if yh is None:
        return float("inf")
    dh, dl = dd_sub(yh, yl, g_hi, g_lo)
    if kind == "rel":
        eh, el = dd_div(dh, dl, g_hi, g_lo)
        err = np.abs(eh + el)
    else:
        err = np.abs(dh + dl)
    err = np.where(np.isfinite(err), err, np.inf)
    return float(np.max(err))


def split_mpf_to_dd(val) -> tuple:
    hi = float(val)
    import mpmath as mp
    lo = float(val - mp.mpf(hi))
    return hi, lo


def dd_polish(core, amp, k, x, g_hi, g_lo, kind, th_h, th_l, bs_h, bs_l, free,
              *, steps: int = 25, lawson_steps: int = 3, fit_betas: bool = True):
    """Refine already-converged float64 constants into double-double (hi, lo) via residual-scaled LM.

    Uses exact float64 forward-mode tangents for the Jacobian J and 106-bit double-double
    arithmetic for the residual F_dd - g_dd, scaling residuals by `r_scale` so `least_squares`
    does not terminate prematurely below float64 tolerance (~1e-16).
    """
    from scipy.optimize import least_squares
    from .fitting import forward_and_jac

    fi = np.flatnonzero(free)
    n_amp_c = amp.n_consts()
    free_amp = ([i for i in range(n_amp_c) if i not in set(amp.fixed_const_indices())]
                if (k > 0 and fit_betas) else [])
    nb = k * len(free_amp)
    n_vars = len(fi) + nb
    if n_vars == 0 or n_vars > len(x):
        return th_h, th_l, bs_h, bs_l, max_err_dd(core, amp, th_h, th_l, bs_h, bs_l, x, g_hi, g_lo, kind)

    cur_th_h = np.array(th_h, dtype=np.float64, copy=True)
    cur_th_l = np.array(th_l, dtype=np.float64, copy=True)
    cur_bs_h = np.array(bs_h, dtype=np.float64, copy=True)
    cur_bs_l = np.array(bs_l, dtype=np.float64, copy=True)

    best_e = max_err_dd(core, amp, cur_th_h, cur_th_l, cur_bs_h, cur_bs_l, x, g_hi, g_lo, kind)
    best_state = (cur_th_h.copy(), cur_th_l.copy(), cur_bs_h.copy(), cur_bs_l.copy())
    if not np.isfinite(best_e):
        return cur_th_h, cur_th_l, cur_bs_h, cur_bs_l, best_e

    sc = (1.0 / np.maximum(np.abs(g_hi), 1e-300)) if kind == "rel" else np.ones_like(g_hi)
    w = np.ones(len(x), dtype=np.float64)

    def _apply_delta(dz, th_h0, th_l0, bs_h0, bs_l0):
        nh, nl = th_h0.copy(), th_l0.copy()
        if len(fi):
            nh[fi], nl[fi] = dd_add(nh[fi], nl[fi], dz[:len(fi)], 0.0)
        bh, bl = bs_h0.copy(), bs_l0.copy()
        if nb:
            sub = dz[len(fi):].reshape(k, len(free_amp))
            for r_idx in range(k):
                for off, ci in enumerate(free_amp):
                    s_h, s_l = dd_add(bh[r_idx, ci], bl[r_idx, ci], sub[r_idx, off], 0.0)
                    bh[r_idx, ci], bl[r_idx, ci] = s_h, s_l
        return nh, nl, bh, bl

    for l_idx in range(lawson_steps + 1):
        with np.errstate(all="ignore"):
            _, J_raw = forward_and_jac(core, amp, cur_th_h, cur_bs_h, fi, bool(nb), x)
        J = np.where(np.isfinite(J_raw) & (np.abs(J_raw) <= 1e120), J_raw * sc[:, None], 0.0)
        if not np.any(J):
            break

        yh0, yl0 = forward_dd(core, amp, cur_th_h, cur_th_l, cur_bs_h, cur_bs_l, x)
        if yh0 is None:
            break
        dh0, dl0 = dd_sub(yh0, yl0, g_hi, g_lo)
        r0 = (dd_div(dh0, dl0, g_hi, g_lo)[0] + dd_div(dh0, dl0, g_hi, g_lo)[1]) if kind == "rel" else (dh0 + dl0)
        if not np.all(np.isfinite(r0)):
            break
        r_scale = max(1e-30, float(np.max(np.abs(r0))))
        sw = np.sqrt(w)

        def res(dz_s):
            nh, nl, bh, bl = _apply_delta(dz_s * r_scale, cur_th_h, cur_th_l, cur_bs_h, cur_bs_l)
            yh, yl = forward_dd(core, amp, nh, nl, bh, bl, x)
            if yh is None:
                return np.full(len(x), 1e3)
            dh, dl = dd_sub(yh, yl, g_hi, g_lo)
            r = (dd_div(dh, dl, g_hi, g_lo)[0] + dd_div(dh, dl, g_hi, g_lo)[1]) if kind == "rel" else (dh + dl)
            return np.where(np.isfinite(r), (r / r_scale) * sw, 1e3)

        try:
            sol = least_squares(res, np.zeros(n_vars), jac=lambda _z: J * sw[:, None],
                                method="lm", x_scale="jac", ftol=1e-12, xtol=1e-12, gtol=1e-12,
                                max_nfev=max(15, steps))
        except Exception:
            break

        cand_h, cand_l, cbh, cbl = _apply_delta(sol.x * r_scale, cur_th_h, cur_th_l, cur_bs_h, cur_bs_l)
        e_cand = max_err_dd(core, amp, cand_h, cand_l, cbh, cbl, x, g_hi, g_lo, kind)
        if np.isfinite(e_cand) and e_cand <= best_e * 1.05:
            cur_th_h, cur_th_l, cur_bs_h, cur_bs_l = cand_h, cand_l, cbh, cbl
            if e_cand < best_e:
                best_e = e_cand
                best_state = (cur_th_h.copy(), cur_th_l.copy(), cur_bs_h.copy(), cur_bs_l.copy())
        else:
            break

        if l_idx == lawson_steps:
            break
        yh, yl = forward_dd(core, amp, cur_th_h, cur_th_l, cur_bs_h, cur_bs_l, x)
        if yh is None:
            break
        dh, dl = dd_sub(yh, yl, g_hi, g_lo)
        r_abs = np.abs((dd_div(dh, dl, g_hi, g_lo)[0] + dd_div(dh, dl, g_hi, g_lo)[1]) if kind == "rel" else (dh + dl))
        r_abs = np.where(np.isfinite(r_abs), r_abs, 1.0)
        w = w * (r_abs + 1e-300)
        ws = float(np.sum(w))
        if not np.isfinite(ws) or ws <= 0.0:
            break
        w = (w / ws) * len(w)

    return (*best_state, best_e)
