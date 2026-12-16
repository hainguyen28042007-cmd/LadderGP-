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

from .dag import Prog, identity, is_degenerate_amp
from .fitting import pullback

AMP_OPS = "+-*/"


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


def rational_ops(n, m):
    """Operations of a Horner (n, m) rational with monic denominator (see horner_core)."""
    return 2 * n + (2 * m if m else 0)


SURROGATE_TYPES = ([(n, 0) for n in range(0, 9)] +
                   [(n, m) for n in range(1, 7) for m in range(1, 5)])
FAST_TYPES = [(2, 0), (4, 0), (6, 0), (2, 1), (3, 2)]


# Generic core families: R(x), R(x^2) and x*R(x^2).  They cost 0, 1 and 2 extra
# operations and cover even/odd structure without any target-specific knowledge.
VARIABLES = {"x": 0, "x2": 1, "x_x2": 2}


def predicted_front(tg, amp, beta, k, cmax=16, n_nodes=200, fast=False):
    """Predicted {ops: (error, n, m, cheb_num, cheb_den, lo, hi, var)} of f = A_beta^k(core)."""
    x = tg.nodes(n_nodes)
    g = tg.g(x)
    betas = [np.atleast_1d(beta)] * k if (k and amp.cost()) else []
    with np.errstate(all="ignore"):
        h = pullback(amp, betas, g, x=x) if betas else g.copy()
        if h is None or not np.all(np.isfinite(h)):
            return {}
        # first-order error transfer |d A^k / dh| in the target's error norm
        eps = 1e-6 * np.maximum(np.abs(h), 1e-3)
        dA = ((compose_ladder(amp, betas, h + eps) - compose_ladder(amp, betas, h - eps)) / (2 * eps)
              if betas else np.ones_like(h))
    w0 = np.abs(dA) / (np.abs(g) if tg.kind == "rel" else 1.0)
    if not np.all(np.isfinite(w0)) or np.max(w0) <= 0:
        return {}
    xt = tg.test(1201)
    gt = tg.g(xt)
    amp_cost = len(betas) * amp.cost()
    front = {}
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
            ops = rational_ops(n, m) + extra + amp_cost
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
    return front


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


def stage2_ladder(tg, amp, k, beta0, cmax=16, cmin=7):
    """Refine beta locally (fast surrogate), then score the ladder with the full surrogate."""
    if amp.n_consts():
        b = float(np.atleast_1d(beta0)[0])
        for step in (0.5, 0.25, 0.1, 0.04):
            cands = [b * 10 ** (s * step) for s in (-1, 0, 1)]
            scored = [(hv_of(predicted_front(tg, amp, c, k, cmax, fast=True), cmax, 1), c)
                      for c in cands]
            b = max(scored)[1]
        beta = np.array([b])
    else:
        beta = np.zeros(0)
    fr = predicted_front(tg, amp, beta, k, cmax)
    return {"amp": amp, "beta": beta, "k": k, "front": fr, "hv": hv_of(fr, cmax, cmin)}


def screen(tg, amps=None, K=6, cmax=16, cmin=7, keep=8, mapper=map, verbose=False):
    """Rank ladders (A, beta, k) by predicted HV(cmin..cmax).

    ``mapper`` may be a process-pool ``map`` to parallelize both stages.  The flat
    ladder (identity, k = 0) is always included.
    """
    amps = enumerate_amplifiers() if amps is None else amps
    s1 = list(mapper(_stage1_task, [(tg.name, a, cmax) for a in amps]))
    ranked = sorted([(hv, b, a) for (hv, b), a in zip(s1, amps) if np.isfinite(hv)],
                    key=lambda t: -t[0])
    jobs = [(tg.name, None, 0, None, cmax, cmin)]
    for _, b, a in ranked[:keep]:
        jobs += [(tg.name, a, k, b, cmax, cmin) for k in range(1, K + 1)
                 if k * a.cost() <= cmax - 2]
    rows = [r for r in mapper(_stage2_task, jobs) if r["front"]]
    rows.sort(key=lambda r: -r["hv"])
    if verbose:
        print(f"[screen] {tg.name}: library={len(amps)} pullback-valid={len(ranked)}")
        for r in rows[:8]:
            print(f"  hv={r['hv']:6.2f} k={r['k']} beta={np.round(r['beta'], 4)} A: {amp_label(r['amp'])}")
    return rows


def _stage1_task(args):
    from .targets import TARGETS
    name, amp, cmax = args
    return stage1_score(TARGETS[name], amp, cmax)


def _stage2_task(args):
    from .targets import TARGETS
    name, amp, k, b, cmax, cmin = args
    tg = TARGETS[name]
    if amp is None:
        fr = predicted_front(tg, identity(), np.zeros(0), 0, cmax)
        return {"amp": identity(), "beta": np.zeros(0), "k": 0, "front": fr,
                "hv": hv_of(fr, cmax, cmin)}
    return stage2_ladder(tg, amp, k, b, cmax, cmin)


def merge_fronts(a, b):
    out = dict(a)
    for o, v in b.items():
        if o not in out or v[0] < out[o][0]:
            out[o] = v
    return out


def select_portfolio(rows, cmax=16, cmin=7, size=4, min_gain=1.0):
    """Greedy portfolio maximizing predicted union HV (facility location, submodular).

    The union HV  sum_c max_L a_L(c)  is monotone submodular in the ladder set, so
    greedy selection is a (1 - 1/e)-approximation of the best size-``size`` portfolio.
    The flat ladder is always included so the flat search space is never excluded;
    another ladder is added only if its predicted marginal gain exceeds ``min_gain``
    (default 1 HV unit = one decimal digit at one operation count), so targets that
    amplification cannot help reduce to a single flat search with the whole budget.
    """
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
