"""Fixed-structure refits and benchmark programs from AutoNumerics-Zero."""
import math, time
import numpy as np
from .dag import Prog, from_code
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

PROVEN_EXP2 = {
    2: 0.0415,
    3: 0.00123,
    4: 0.0003072,
    5: 6.372e-6,
    6: 4.016e-7,
    7: 8.417e-10,
    8: 1.360e-11,
    9: 2.15e-13,
    10: 5.40e-15,
}
PROVEN = {k: PROVEN_EXP2[k] for k in (7, 8, 9, 10)}

# Complete printed hardware-agnostic programs from AutoNumerics-Zero Appendix D (Figures 11-14).
PAPER_PROGRAMS = {
    "exp2": {
        2: """
c1 = -2.1258595374472384
c2 = -2.0413845597733418
x1 = c2 + x
x2 = c1 / x1
return x2
""",
        3: """
c1 = -8.387819235563974
c2 = 1.4427239805682266
c3 = -3.4355225277901402
x1 = c3 + x
x2 = c1 / x1
x3 = x2 - c2
return x3
""",
        4: """
c1 = -13.889185227358549
c2 = -6.3103598040432605
x1 = c2 + x
c3 = 1.2011665727304095
x2 = c1 / x1
x3 = x2 - c3
x4 = x3 * x3
return x4
""",
        5: """
c1 = 25.596749740144819
c2 = 17.746150088734609
x1 = c1 / x
c3 = -0.99999366143081858
c4 = -8.8505996518073289
x2 = x + x1
x3 = c4 + x2
x4 = c2 / x3
x5 = x4 - c3
return x5
""",
        6: """
c1 = 34.839796464204852
c2 = -17.414314151974395
c3 = 100.52501140663516
x1 = c3 / x
x2 = x + x1
x3 = c2 + x2
x4 = c1 / x3
c4 = -0.99999980025884683
x5 = x4 - c4
x6 = x5 * x5
return x6
""",
        7: """
c0 = -31.36503547149854
c1 = 237.4188094069423
c2 = 62.73011283808836
c3 = -0.9999999991613342
c4 = 90.500418999822784
x1 = c4 / x
x2 = x + x1
x3 = c1 / x2
x4 = x3 + x2
x5 = c0 + x4
x6 = c2 / x5
x7 = x6 - c3
return x7
""",
        8: """
c1 = 947.16279416218413
c2 = -62.660057097633249
c3 = 361.59742194279426
x1 = c3 / x
x2 = x + x1
c4 = 125.32011684077629
c5 = -0.99999999999334788
x3 = c1 / x2
x4 = x3 + x2
x5 = c2 + x4
x6 = c4 / x5
x7 = x6 - c5
x8 = x7 * x7
return x8
""",
        9: """
c1 = -125.28498998901401
c2 = 3786.1251186399709
c3 = -250.56998014383566
c4 = 1445.9842709817003
c5 = 0.99999999999994771
x1 = c4 / x
x2 = x + x1
x3 = c2 / x2
x4 = x3 + x2
x5 = c1 + x4
x6 = c3 / x5
x7 = x6 - c5
x8 = x7 * x7
x9 = x8 * x8
return x9
""",
        10: PAPER_F10,
    },
    "cos": {
        7: """
c0 = 2.4674011702973546
c1 = 250.80409460102419
c2 = 91.207637978888428
c3 = 2.1131948296213969
x1 = x * x
x2 = c2 + x1
x3 = c1 / x2
x4 = c3 - x3
x5 = c0 - x1
x6 = x5 * x4
x7 = x4 * x6
return x7
""",
        9: """
c0 = -0.49450071689490482
c1 = -1.1099381478093899
c2 = -156.23243421346098
c3 = -0.63212079837291657
c4 = 32.24336018217511
c5 = 75.474093940399285
x1 = x * x
x2 = c4 - x1
x3 = c2 / x2
x4 = c1 + x1
x5 = c5 / x4
x6 = x3 - c3
x7 = x6 - x5
x8 = x2 / x7
x9 = x8 - c0
return x9
""",
        11: """
c0 = 1.1461229561641841
c1 = 1565.7032878387506
c2 = -1047.174821944838
c3 = 3.4289487947191883
x1 = x * x
x2 = c2 - x1
x3 = c1 / x2
x4 = c0 + x3
x5 = x1 * x4
x6 = x4 * x5
x7 = c3 - x6
x8 = x7 * x7
x9 = x6 * x4
x10 = x8 * x9
c4 = 0.9999999999993856
x11 = x10 + c4
return x11
""",
        13: """
c0 = -1635.1048330260724
c1 = -2.2504924574881073
c2 = -0.44408342191793626
c3 = 1.0000000000001437
c4 = -2.3811015662151589
x1 = x * x
x2 = c0 - x1
x3 = c1 * x1
x4 = x3 / x2
x5 = c2 + x4
x6 = x1 * x5
x7 = x5 * x6
x8 = x7 + x4
x9 = x8 * x5
x10 = c4 - x9
x11 = x10 * x10
x12 = x11 * x9
x13 = x12 + c3
return x13
""",
        15: """
c0 = 0.77843204367750762
c1 = 9.7631361908027649e-05
c2 = 1.8362854876663448e-06
x1 = x * x
c3 = -0.999999999999994
c4 = 0.49999999999980405
x2 = x1 * c4
x3 = x2 + c3
x4 = x2 * c2
x5 = c1 + x4
x6 = x2 * x5
c5 = -0.012137371805859434
x7 = x6 + c5
x8 = x7 * x3
x9 = x8 + c0
c6 = -6.0000000001379634
x10 = c6 / x2
x11 = c4 / x9
x12 = x11 * x11
x13 = x12 - x10
x14 = x2 / x13
x15 = x14 - x3
return x15
""",
        17: """
c0 = 0.41257090582954775
c1 = 0.01276023775718047
c2 = -5.9999999999999751
c3 = 6.2152224398902045e-07
c4 = 1.0084581360976306e-07
c5 = 0.5
x1 = c5 * x
x2 = x * x1
c6 = -2.0694496116746564e-09
c7 = -1
x3 = c2 / x2
c8 = 0.00018933192802667576
x4 = x2 + c7
x5 = x4 * c6
x6 = c4 - x5
x7 = x2 * x6
x8 = c3 + x7
x9 = x8 * x2
x10 = x9 - c8
x11 = x10 * x4
x12 = c1 - x11
x13 = x12 * x4
x14 = x13 - x3
x15 = x14 + c0
x16 = x2 / x15
x17 = x16 - x4
return x17
""",
    },
    "erf": {
        5: """
c1 = 4.0187709297391407
c2 = 1.0627691883670383
c3 = 3.5501555239226601
x1 = c3 / x
x2 = x1 + x
x3 = c2 / x2
x4 = x3 + x2
x5 = c1 / x4
return x5
""",
    },
    "airy": {
        19: """
c0 = -8.9750363423828947
c1 = -1.6303208576046984
c2 = 0.55281262795996866
c3 = 0.045654921035323662
c4 = -4.895001676862365
c5 = -0.58175574420159881
c6 = 3.5505600959000212
c7 = 2.258822751204606
x1 = x * x
c8 = -3.6339794729813071
x2 = x1 - c1
x3 = c6 - x2
x4 = x3 * x
x5 = c7 - x4
x6 = x4 / c5
x7 = x4 - c4
x8 = x7 * x1
x9 = x8 - c2
x10 = x6 * x9
x11 = x10 - c8
x12 = x11 / x2
x13 = x11 * x12
x14 = c0 + x13
x15 = x5 + x14
x16 = x15 / x5
x17 = c3 * x16
c9 = 0.22861498335264485
x18 = x17 + c9
x19 = x15 * x18
return x19
""",
    },
    "bessel": {
        6: """
c1 = -14.790161576419349
x1 = sqrt(x)
x2 = x * x
c2 = -0.50520547016312367
c3 = 8.4104818471111855
x3 = c3 + x2
x4 = c1 / x3
x5 = c2 - x4
x6 = x1 / x5
return x6
""",
        7: """
c1 = -0.28933343602798889
c2 = 11.239628874567405
x1 = x * x
x2 = c2 + x1
c3 = -16.317483851738459
x3 = c3 / x2
x4 = c1 - x3
x5 = x / x4
x6 = sqrt(x5)
x7 = x6 / x4
return x7
""",
        8: """
c0 = 37.448138217964008
c1 = -6.5653672504702252
x1 = x * x
x2 = c0 + x1
x3 = sqrt(x)
c2 = -527.46767212888403
x4 = c2 / x2
x5 = c1 - x4
x6 = x1 / x5
c3 = 0.79788459329545558
x7 = c3 + x6
x8 = x7 * x3
return x8
""",
        9: """
c1 = -43.954690020361078
c2 = -0.16351626858324214
x1 = sqrt(x)
x2 = x * x
c3 = -20.266027650279021
c4 = 25.219714051793009
c5 = -9.9026589179219826
x3 = x2 - c5
x4 = c4 / x3
x5 = x3 - c3
x6 = c1 / x5
x7 = x4 + x6
x8 = x7 - c2
x9 = x1 / x8
return x9
""",
        10: """
x1 = x * x
c1 = 101.66701098222919
c2 = 0.13298075932556025
c3 = -4270.3580164057466
c4 = 28.393794772517104
x2 = x1 - c1
c5 = -0.79788456083308135
x3 = c3 / x1
x4 = x2 - x3
x5 = c4 / x4
x6 = x5 + c2
x7 = x6 * x1
x8 = x7 - c5
x9 = sqrt(x)
x10 = x8 * x9
return x10
""",
        11: """
c1 = -807.78602489533534
x1 = x * x
x2 = sqrt(x)
c2 = -106.06018473018399
c3 = 0.79788456080275849
c4 = 4662.5536983828852
c5 = 14.832695155546126
x3 = c5 - x1
x4 = c4 / x3
x5 = c2 + x4
c6 = 3.6415712200718193
x6 = x5 - x1
x7 = c1 / x6
x8 = x7 - c6
x9 = x1 / x8
x10 = c3 - x9
x11 = x2 * x10
return x11
""",
    },
}


def eval_prog_sampled(prog, tg, n_test=4001, unseen=False):
    """Evaluate a straight-line program in float64 on V (test) or dense unseen U (unseen_test)."""
    xt = tg.unseen_test(n_test) if unseen else tg.test(n_test)
    gt = tg.g(xt)
    ft = prog.eval(xt)
    if not np.all(np.isfinite(ft)):
        return float("inf")
    denom = np.maximum(np.abs(gt), np.finfo(float).tiny) if tg.kind == "rel" else 1.0
    return float(np.max(np.abs(ft - gt) / denom))


def eval_prog_mpmath(prog, target_name, dps=60, n_test=4001):
    """Evaluate a printed program in arbitrary precision (mpmath) on the test grid.

    Constants are converted from their exact printed decimal literals when
    parsed via float repr; for removable singularities at x=0 (such as c/x^2 in
    cos f15/f17), exact 0 is replaced by near-zero stress points down to 1e-15.
    """
    import mpmath as mp
    mp.mp.dps = dps
    tg = TARGETS[target_name]
    raw_x = tg.test(n_test)
    if np.any(raw_x == 0.0):
        pos = raw_x[raw_x > 0.0]
        near_zero = np.geomspace(1e-15, float(pos[0]), 64)
        pts = [mp.mpf(repr(float(v))) for v in np.unique(np.concatenate([near_zero, pos]))]
    else:
        pts = [mp.mpf(repr(float(v))) for v in raw_x]

    if target_name == "exp2":
        g_mp = lambda z: mp.power(2, z)
    elif target_name == "cos":
        g_mp = mp.cos
    elif target_name == "erf":
        g_mp = mp.erf
    elif target_name == "airy":
        g_mp = lambda z: mp.airyai(-7 * z)
    elif target_name == "bessel":
        half = mp.mpf("0.5")
        g_mp = lambda z: mp.besseli(half, z)
    elif target_name == "tanh":
        g_mp = mp.tanh
    elif target_name == "log1p":
        g_mp = mp.log1p
    else:
        raise ValueError(f"unsupported mpmath target {target_name!r}")

    const_mp = {uid: mp.mpf(repr(float(a))) for uid, op, a, _ in prog.nodes if op == "c"}
    worst = mp.mpf(0)
    for x in pts:
        v = {0: x}
        for uid, op, a, b in prog.nodes:
            if op == "c":
                v[uid] = const_mp[uid]
            elif op == "+":
                v[uid] = v[a] + v[b]
            elif op == "-":
                v[uid] = v[a] - v[b]
            elif op == "*":
                v[uid] = v[a] * v[b]
            elif op == "sqrt":
                v[uid] = mp.sqrt(v[a])
            else:
                v[uid] = v[a] / v[b]
        fx = v[prog.out]
        gx = g_mp(x)
        err = abs(fx - gx) / (abs(gx) if tg.kind == "rel" else 1)
        if err > worst:
            worst = err
    return float(worst)


def paper_front(target_name, n_test=4001, unseen=False):
    """Return sorted [(ops, sampled_f64_err)] for published AutoNumerics-Zero programs."""
    programs = PAPER_PROGRAMS.get(target_name, {})
    if not programs:
        return []
    tg = TARGETS[target_name]
    out = []
    for ops in sorted(programs):
        prog = from_code(programs[ops])
        out.append((prog.cost(), eval_prog_sampled(prog, tg, n_test=n_test, unseen=unseen)))
    return out


def discrete_hv_from_points(points, cmax=12, cmin=1):
    """Compute Archive-compatible discrete hypervolume on integer costs cmin..cmax."""
    hv, cur = 0.0, 0.0
    # Envelope at c includes any valid program with cost <= c.
    for c in range(1, cmax + 1):
        vals = [e for cost, e in points if cost <= c and np.isfinite(e) and e > 0]
        if vals:
            cur = max(cur, -math.log10(min(vals)))
        if c >= cmin:
            hv += cur
    return hv


def paper_table(target="all", cmax=12, use_mp=True):
    """Re-evaluate published AutoNumerics-Zero programs under LadderGP's protocol."""
    names = list(PAPER_PROGRAMS) if target == "all" else [target]
    has_mp = False
    if use_mp:
        try:
            import mpmath  # noqa: F401
            has_mp = True
        except ImportError:
            has_mp = False
    summary = {}
    print("Re-evaluation of published AutoNumerics-Zero programs (Appendix D) under LadderGP protocol")
    print("  sampled_f64: float64 execution on TARGETS[name].test(4001) (matches search metric)")
    if has_mp:
        print("  sampled_mp60: 60-digit real-arithmetic sampled error (reveals accuracy below float64 floor)")
    for name in names:
        if name not in PAPER_PROGRAMS:
            print(f"\n[{name}] no published AutoNumerics-Zero programs in Appendix D.")
            continue
        tg = TARGETS[name]
        rows = []
        lbr = "(" if tg.open_left else "["
        print(f"\n=== {name} ({tg.kind} error on {lbr}{tg.lo:.4g}, {tg.hi:.4g}]) ===")
        hdr = f"{'ops':>4} {'consts':>6} {'sampled_f64':>13} {'acc_f64':>8}"
        if has_mp:
            hdr += f" {'sampled_mp60':>13} {'acc_mp60':>9}"
        if name == "exp2":
            hdr += f" {'paper_bound':>12}"
        print(hdr)
        for expected_ops, src in sorted(PAPER_PROGRAMS[name].items()):
            prog = from_code(src)
            cost = prog.cost()
            assert cost == expected_ops, f"{name} f{expected_ops}: parsed cost {cost}"
            e64 = eval_prog_sampled(prog, tg)
            a64 = -math.log10(e64) if e64 > 0 and np.isfinite(e64) else 0.0
            emp = eval_prog_mpmath(prog, name, dps=60) if has_mp else None
            amp_acc = (-math.log10(emp) if emp and emp > 0 else 0.0) if has_mp else None
            bound = PROVEN_EXP2.get(cost) if name == "exp2" else None
            line = f"{cost:>4} {prog.n_consts():>6} {e64:>13.3e} {a64:>8.2f}"
            if has_mp:
                line += f" {emp:>13.3e} {amp_acc:>9.2f}"
            if name == "exp2":
                line += f" {bound:>12.3e}" if bound is not None else f" {'n/a':>12}"
            print(line, flush=True)
            rows.append({
                "ops": cost,
                "consts": prog.n_consts(),
                "sampled_f64": e64,
                "sampled_mp60": emp,
                "paper_bound": bound,
            })
        pts = [(r["ops"], r["sampled_f64"]) for r in rows]
        c_hi_min = min(r["ops"] for r in rows)
        hv_all = discrete_hv_from_points(pts, cmax, cmin=1)
        hv_win = discrete_hv_from_points(pts, max(cmax, c_hi_min), cmin=c_hi_min)
        hv20 = discrete_hv_from_points(pts, 20, cmin=c_hi_min)
        print(f"  Reference discrete HV (f64): HV(1..{cmax}) = {hv_all:.2f} | "
              f"Paper-range HV({c_hi_min}..{max(cmax, c_hi_min)}) = {hv_win:.2f} | HV({c_hi_min}..20) = {hv20:.2f}")
        summary[name] = {"rows": rows, f"hv_1_{cmax}": hv_all, f"hv_{c_hi_min}_{max(cmax, c_hi_min)}": hv_win, "hv_20": hv20}
    return summary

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
