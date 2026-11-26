"""Fixed-structure refits and benchmark programs for exp2 and cosine."""
import math, time
import numpy as np
from .dag import Prog
from .targets import TARGETS
from .fitting import fit_minimax, max_err


def closed_form(k):
    import mpmath as mp
    kap = mp.log(2) / 2 ** k; aK = 15 + 3 * mp.sqrt(5); a = aK / kap; c3 = 2 * a / kap
    return [c3 * (aK / 6 - 1), -a, c3, 2 * a, mp.mpf(-1)]

def exp2_refit(k, p_start=None, dps=60, n_nodes=160, rounds=30, lm_steps=3, slp_iters=80, verbose=False):
    """Refit f = g^(2^k),  g = c4/(c2 + c1/u + u) - c5,  u = x + c3/x   in multiprecision
    (Lawson-reweighted LM on the log-domain residual; start = closed form (2))."""
    import mpmath as mp
    mp.mp.dps = dps
    kap = mp.log(2) / 2 ** k
    aK = 15 + 3 * mp.sqrt(5); a = aK / kap; c3 = 2 * a / kap; c1 = c3 * (aK / 6 - 1)
    p0 = [c1, -a, c3, 2 * a, mp.mpf(-1)]
    p_init = list(p0) if p_start is None else list(p_start)
    ln2 = mp.log(2)
    xs = [(1 + mp.cos((2 * j - 1) * mp.pi / (2 * n_nodes))) / 2 for j in range(1, n_nodes + 1)]

    def g_of(p, x):
        u = x + p[2] / x
        return p[3] / (p[1] + p[0] / u + u) - p[4]

    def res(p):
        return [2 ** k * mp.log(g_of(p, x)) - x * ln2 for x in xs]

    def relerr(p, pts):
        m = mp.mpf(0)
        for x in pts:
            e = abs(g_of(p, x) ** (2 ** k) / mp.power(2, x) - 1)
            m = max(m, e)
        return m

    # Keep the published-style uniform grid and add logarithmic stress points
    # toward zero. This improves coverage but is still not an interval proof.
    test = [mp.mpf(i) / 4000 for i in range(1, 4001)]
    test += [mp.power(10, mp.mpf(-12) + mp.mpf(i) *
                      (mp.log10(mp.mpf(1) / 4000) + 12) / 200) for i in range(201)]
    e_closed = relerr(p0, test)
    p = list(p_init); w = [mp.mpf(1) / n_nodes] * n_nodes; lam = mp.mpf("1e-6")
    best = (relerr(p, test), list(p))
    for rd in range(rounds):
        for _ in range(lm_steps):
            r = res(p)
            J = []
            for j in range(5):
                h = mp.mpf(10) ** (-dps // 2) * (abs(p[j]) + 1)
                q = list(p); q[j] = p[j] + h
                rj = res(q)
                J.append([(rj[i] - r[i]) / h for i in range(n_nodes)])
            A = mp.matrix(5, 5); bvec = mp.matrix(5, 1)
            for i in range(5):
                for j in range(5):
                    A[i, j] = sum(w[t] * J[i][t] * J[j][t] for t in range(n_nodes))
                bvec[i] = -sum(w[t] * J[i][t] * r[t] for t in range(n_nodes))
            cost0 = sum(w[t] * r[t] ** 2 for t in range(n_nodes))
            while lam < 1e12:
                B = A.copy()
                for i in range(5): B[i, i] += lam * A[i, i]
                try: d = mp.lu_solve(B, bvec)
                except ZeroDivisionError: lam *= 10; continue
                q = [p[i] + d[i] for i in range(5)]
                try: rq = res(q)
                except Exception: lam *= 10; continue
                if sum(w[t] * rq[t] ** 2 for t in range(n_nodes)) < cost0:
                    p = q; lam = max(lam / 10, mp.mpf("1e-12")); break
                lam *= 10
        r = res(p)
        w = [w[i] * abs(r[i]) for i in range(n_nodes)]; s = sum(w); w = [v / s for v in w]
        if rd % 5 == 4 or rd == rounds - 1:
            e = relerr(p, test)
            if e < best[0]: best = (e, list(p))
            if verbose: print(f"  k={k} round {rd + 1}: {mp.nstr(e, 4)}", flush=True)
    # minimax polish: sequential LP (linearise the log-residual, trust region, scaled to O(1) for the LP solver)
    from scipy.optimize import linprog
    p = list(best[1])
    dense = sorted(set([mp.mpf(i) / 800 for i in range(1, 801)] +
                       [mp.mpf(10) ** (-4 + mp.mpf(i) * mp.log10(mp.mpf(500)) / 150) / 10 for i in range(151)]))
    resd = lambda q: [2 ** k * mp.log(g_of(q, x)) - x * ln2 for x in dense]
    r = resd(p); rho = 1e-2
    for _ in range(slp_iters):
        E0 = max(abs(v) for v in r)
        cols = []
        for j in range(5):
            h = mp.mpf(10) ** (-dps // 2) * (abs(p[j]) + 1); q = list(p); q[j] += h
            rj = resd(q)
            cols.append([float((rj[i] - r[i]) / h * abs(p[j]) / E0) for i in range(len(dense))])
        J = np.array(cols).T; r0 = np.array([float(v / E0) for v in r])
        A = np.vstack([np.hstack([J, -np.ones((len(r0), 1))]), np.hstack([-J, -np.ones((len(r0), 1))])])
        bub = np.concatenate([-r0, r0])
        sol = linprog(np.r_[np.zeros(5), 1.0], A_ub=A, b_ub=bub,
                      bounds=[(-rho, rho)] * 5 + [(0, None)], method="highs")
        if sol.status != 0: rho /= 4; continue
        q = [p[j] + abs(p[j]) * mp.mpf(float(sol.x[j])) for j in range(5)]
        rq = resd(q)
        if max(abs(v) for v in rq) < E0: p, r = q, rq; rho = min(rho * 3, 0.3)
        else: rho /= 4
        if rho < 1e-12: break
    e = relerr(p, test)
    if e < best[0]: best = (e, list(p))
    return dict(k=k, ops=7 + k, closed=float(e_closed), refit=float(best[0]), params=best[1])

PAPER_F10 = """
c1 = 15141.981176922711
c2 = -250.55247494972059
c3 = 5783.5330096027765
x1 = c3 / x
x2 = x + x1
x3 = c1 / x2
x4 = x3 + x2
x5 = c2 + x4
c4 = 501.10494991027866
x6 = c4 / x5
c5 = -0.99999999999999956
x7 = x6 - c5
x8 = x7 * x7
x9 = x8 * x8
x10 = x9 * x9
return x10
"""

PROVEN = {7: 8.417e-10, 8: 1.360e-11, 9: 2.15e-13, 10: 5.40e-15}

def table1(kmax=5, **kw):
    print("Table 1: 2^x on (0,1], sampled max relative error (uniform + log grid; 60-digit evaluation)")
    print("         Estimates only; no interval-certified bounds are computed by this script.")
    print(f"{'ops':>4} {'k':>2} {'closed form':>12} {'refit*':>10} {'paper bound':>12} {'ratio to prev':>14}")
    print("  * refit is a sampled estimate; paper column is a published proof bound (not like-for-like).")
    prev = None; params = {}
    for k in range(kmax + 1):
        import mpmath as mp
        mp.mp.dps = 60
        t = time.time(); r = exp2_refit(k, **kw)
        ratio = "" if prev is None else f"{prev / r['refit']:.1f}"
        pb = PROVEN.get(r["ops"]); pbs = f"{pb:.1e}" if pb else "n/a"
        print(f"{r['ops']:>4} {k:>2} {r['closed']:>12.2e} {r['refit']:>10.2e} {pbs:>12} {ratio:>14}   ({time.time() - t:.1f}s)", flush=True)
        prev = r["refit"]; params[k] = r["params"]
    return params

def horner_even_core(m):
    """c_m x^2m + ... + c_0 in y = x*x : cost 1 + 2m (Horner)."""
    nodes = [[1, "*", 0, 0]]; nu = 2; acc = None
    nodes.append([nu, "c", 0.0, None]); acc = nu; nu += 1
    for _ in range(m):
        nodes.append([nu, "*", acc, 1]); nu += 1
        nodes.append([nu, "c", 0.0, None]); nu += 1
        nodes.append([nu, "+", nu - 2, nu - 1]); acc = nu; nu += 1
    return Prog(nodes, acc)

def shift_square_amp():
    """y*y - beta"""
    return Prog([[1, "*", 0, 0], [2, "c", 0.0, None], [3, "-", 1, 2]], 3)

def cos_ladder(m, k):
    tg = TARGETS["cos"]
    core, amp = horner_even_core(m), shift_square_amp()
    x = tg.nodes(400)
    # init: C ~ a0 cos(x/2^k), beta_j = a_j^2/2, a_{j+1} = a_j^2/2, a_k = 1  (Chebyshev-type doubling)
    a0 = 2 * 2 ** (-1 / 2 ** k) if k else 1.0
    a, betas = a0, []
    for _ in range(k): betas.append(a * a / 2); a = a * a / 2
    tgt = a0 * np.cos(x / 2 ** k)
    V = np.vander(x * x, m + 1, increasing=True)
    coef = np.linalg.lstsq(V, tgt, rcond=None)[0]
    # Horner order: acc=c_m first
    th0 = coef[::-1].copy()
    core.set_consts(th0)
    th, bs, _ = fit_minimax(core, amp, k, tg, th0, np.array(betas).reshape(k, 1), np.ones(m + 1, bool),
                            n_nodes=400, iters=200, lawson=25)
    xt = tg.test(4001)
    return core.cost() + 2 * k, max_err(core, amp, th, bs, xt, tg.g(xt), "abs")

def table2():
    print("Table 2: cos on [0,pi/2], sampled max absolute error on 4001 uniform points (float64)")
    paper = {7: 2.4e-8, 9: 1.6e-10, 11: 6.1e-13, 13: 1.4e-13}
    for ops, (m, k) in {7: (2, 1), 9: (3, 1), 11: (4, 1), 13: (5, 1)}.items():
        t = time.time(); c, e = cos_ladder(m, k); _, e0 = cos_ladder(m + k, 0)
        print(f"{ops:>3} ops  ladder (m={m},k={k}) cost={c}: {e:.1e}   poly only (m={m + k}) : {e0:.1e}   "
              f"paper evolved: {paper[ops]:.1e}   ({time.time() - t:.1f}s)", flush=True)

T1_RECORDED = {  # ops: (closed form, refit of this implementation, paper proven bound, proposal refit)
    7: (8.29e-08, 5.73e-10, 8.417e-10, 5.7e-10), 8: (1.30e-09, 9.17e-12, 1.360e-11, 9.0e-12),
    9: (2.02e-11, 1.40e-13, 2.15e-13, 1.4e-13), 10: (3.16e-13, 7.40e-15, 5.40e-15, 2.2e-15),
    11: (4.94e-15, 2.33e-16, None, 3.4e-17), 12: (7.72e-17, 3.65e-18, None, 5.5e-19)}

COS_PAPER = {7: 2.4e-8, 9: 1.6e-10, 11: 6.1e-13, 13: 1.4e-13}
