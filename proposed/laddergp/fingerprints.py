"""Probabilistic family fingerprints over a prime field."""
import math
import numpy as np


_P = 2_147_483_647

def _inv(a): return pow(a, _P - 2, _P)

def fingerprint(core, rng):
    """(n_consts, Jacobian rank over GF(p) w.r.t. the constants, order at inf, order at 0, cost)
    and the mask of non-redundant constants (pivot columns)."""
    n = core.n_consts()
    if n == 0:
        return (0, 0, 0, 0, core.cost()), np.zeros(0, bool)
    # Rank is evaluated separately for each of 3 random coefficient assignments (rows from different
    # assignments must NOT be stacked: the tangent directions of a redundant pair vary with theta and
    # stacking would hide the redundancy). We keep the smallest rank; it is a probabilistic heuristic.
    def elim(rows):
        M = [r[:] for r in rows]; piv = []; r0 = 0
        for c in range(n):
            p = next((i for i in range(r0, len(M)) if M[i][c] % _P), None)
            if p is None: continue
            M[r0], M[p] = M[p], M[r0]; iv = _inv(M[r0][c])
            M[r0] = [v * iv % _P for v in M[r0]]
            for i in range(len(M)):
                if i != r0 and M[i][c]:
                    f = M[i][c]; M[i] = [(v - f * w) % _P for v, w in zip(M[i], M[r0])]
            piv.append(c); r0 += 1
        return piv

    has_sqrt = any(n[1] == "sqrt" for n in core.nodes)
    max_tries = 180 if has_sqrt else 60
    best_piv = None
    for _probe in range(3):
        th = [rng.randrange(2, _P) for _ in range(n)]
        rows, tries = [], 0
        while len(rows) < n + 4:
            tries += 1
            if tries > max_tries:  # degenerate structure (e.g. division by x - x): undefined everywhere
                return (n, -1, 99, 99, core.cost()), np.ones(n, bool)
            xv = rng.randrange(2, _P); val = {0: (xv, [0] * n)}; ci = 0; ok = True
            for uid, op, a, b in core.nodes:
                if op == "c":
                    g = [0] * n; g[ci] = 1; val[uid] = (th[ci], g); ci += 1
                elif op == "sqrt":
                    av, ag = val[a]
                    av_mod = av % _P
                    if av_mod == 0:
                        ok = False; break
                    rv = pow(av_mod, (_P + 1) // 4, _P)
                    if (rv * rv) % _P != av_mod:
                        ok = False; break
                    inv_2r = _inv((2 * rv) % _P)
                    val[uid] = (rv, [(s * inv_2r) % _P for s in ag])
                else:
                    (av, ag), (bv, bg) = val[a], val[b]
                    if op == "+": val[uid] = ((av + bv) % _P, [(s + t) % _P for s, t in zip(ag, bg)])
                    elif op == "-": val[uid] = ((av - bv) % _P, [(s - t) % _P for s, t in zip(ag, bg)])
                    elif op == "*": val[uid] = (av * bv % _P, [(s * bv + av * t) % _P for s, t in zip(ag, bg)])
                    else:
                        if bv == 0: ok = False; break
                        ib = _inv(bv)
                        val[uid] = (av * ib % _P, [((s * bv - av * t) % _P) * ib % _P * ib % _P for s, t in zip(ag, bg)])
            if ok: rows.append(val[core.out][1])
        piv = elim(rows)
        if best_piv is None or len(piv) < len(best_piv): best_piv = piv
    piv = best_piv
    free = np.zeros(n, bool); free[piv] = True
    # Finite-point asymptotic estimates are bucket hints, not identities.
    rs = np.random.RandomState(rng.randrange(1 << 30))
    thr = rs.uniform(1.5, 6.0, n)

    def ev(x):
        with np.errstate(all="ignore"):
            return float(np.abs(core.eval(np.array([x]), thr))[0])
    try:
        ninf = round(math.log(ev(1e6) / ev(1e3)) / math.log(1e3))
        n0 = round(math.log(ev(1e-6) / ev(1e-3)) / math.log(1e-3))
    except Exception:
        ninf = n0 = 99
    return (n, len(piv), ninf, n0, core.cost()), free
