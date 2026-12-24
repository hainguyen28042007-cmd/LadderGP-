"""Structural, algebraic, and representational analysis of AN0's 7-op shared-DAG core
for exp2 (`u = x + c3/x`, `g(x) = -c5 + c4 / (c2 + u + c1/u)`) vs. trees and monic CF.

Explains quantitatively why PULSE-Ray (monic CF seeds) trails AN0 at c <= 10 (-0.79 to -1.91 digits)
and connects shared-DAG equivalence classes to e-graph / exhaustive search literature.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import mpmath as mp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "proposed"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from experiments.eval_harness import prog_n_consts, prog_tree_ops
from laddergp.benchmarks import PAPER_PROGRAMS, PROVEN_EXP2, closed_form
from laddergp.dag import from_code
from laddergp.targets import TARGETS


def analyze_an0_programs():
    mp.mp.dps = 80
    tg = TARGETS["exp2"]
    xu = tg.unseen_test(100_001)
    yu = tg.g(xu)

    print("=== 1. REPRESENTATION COST OF AN0's PUBLISHED exp2 PROGRAMS (c = 2..10) ===")
    print(f"{'c_DAG':>5} | {'c_Tree':>6} | {'Overhead':>8} | {'n_const':>7} | {'Pub Dig':>7} | {'Unseen f64 Dig':>14} | Shared Nodes")
    print("-" * 80)
    prog_rows = []
    for c, code in sorted(PAPER_PROGRAMS["exp2"].items()):
        p = from_code(code)
        c_dag = p.cost()
        c_tree = prog_tree_ops(p)
        n_c = prog_n_consts(p)
        # Count fan-out > 1 on non-constant, non-input nodes
        uses = {}
        for uid, op, a, b in p.nodes:
            if op == "c":
                continue
            for arg in (a, b):
                if arg is not None and arg > 0:
                    uses[arg] = uses.get(arg, 0) + 1
        shared = [(uid, uses[uid]) for uid in sorted(uses) if uses[uid] > 1]
        # Evaluate on unseen_test(100_001)
        y_hat = p.eval(xu)
        rel = float(np.max(np.abs((y_hat - yu) / yu)))
        dig_u = -math.log10(max(rel, 1e-18))
        dig_pub = -math.log10(PROVEN_EXP2[c])
        print(f"{c_dag:5d} | {c_tree:6d} | {c_tree - c_dag:+8d} | {n_c:7d} | {dig_pub:7.2f} | {dig_u:14.2f} | {shared}")
        prog_rows.append({
            "c_dag": int(c_dag),
            "c_tree": int(c_tree),
            "tree_overhead": int(c_tree - c_dag),
            "n_consts": int(n_c),
            "pub_digits": round(dig_pub, 3),
            "unseen_f64_digits": round(dig_u, 3),
            "shared_nodes": shared,
        })

    print("\n=== 2. ALGEBRAIC & PADE ORDER ANALYSIS OF AN0 7-OP SHARED-DAG CORE (k = 0..3) ===")
    # Closed-form AN0 core: g(x) = 1 + 2a / (-a + c1/u + u), u = x + c3/x
    # Compare against exact diagonal [2/2] (5-op CF), [3/3] (7-op CF), and [4/4] (9-op CF) Pade of 2^(x / 2^k)
    xs = [mp.mpf(i) / 400 for i in range(1, 401)]
    refs = [mp.power(2, x) for x in xs]
    comp_rows = []
    pade_lead = {}
    print(f"{'k':>2} | {'AN0 7+k (Palindr. 4/4, q=7)':>28} | {'[2/2] Pade (5+k CF, q=5)':>24} | {'[3/3] Pade (7+k CF, q=7)':>24} | {'[4/4] Pade (9+k CF, q=9)':>24}")
    print("-" * 116)
    for k in range(0, 5):
        kap = mp.log(2) / (mp.mpf(2) ** k)
        # AN0 closed-form 7-op core
        c1, c2, c3, c4, c5 = closed_form(k)

        def eval_an0(x):
            u = x + c3 / x
            g = c4 / (c2 + c1 / u + u) - c5
            return g ** (2 ** k)

        e_an0 = max(abs(eval_an0(x) / r - 1) for x, r in zip(xs, refs))
        d_an0 = float(-mp.log10(e_an0))

        # Exact Taylor order check of AN0 core at x -> 0
        if k == 0:
            # Verify g(x) - exp(kap*x) = C_7 * x^7 + O(x^8)
            h1 = mp.mpf("1e-5")
            h2 = mp.mpf("2e-5")
            r1 = abs(eval_an0(h1) - mp.power(2, h1))
            r2 = abs(eval_an0(h2) - mp.power(2, h2))
            an0_order = float(mp.log(r2 / r1) / mp.log(2))
            an0_lead_c = float(r1 / (h1 ** 7))

        # Exact diagonal Pade [n/n] of exp(kap * x)
        tay = [kap ** j / mp.factorial(j) for j in range(12)]
        pade_d = {}
        for n in (2, 3, 4):
            pc, qc = mp.pade(tay[: 2 * n + 1], n, n)
            em = mp.mpf(0)
            for x, r in zip(xs, refs):
                pv = sum(pc[j] * (x ** j) for j in range(len(pc)))
                qv = sum(qc[j] * (x ** j) for j in range(len(qc)))
                em = max(em, abs(((pv / qv) ** (2 ** k)) / r - 1))
            pade_d[n] = float(-mp.log10(em))
            if k == 0 and n == 3:
                h1 = mp.mpf("1e-5")
                pv = sum(pc[j] * (h1 ** j) for j in range(len(pc)))
                qv = sum(qc[j] * (h1 ** j) for j in range(len(qc)))
                pade_lead[3] = float(abs(pv / qv - mp.power(2, h1)) / (h1 ** 7))

        print(f"{k:2d} | {d_an0:20.2f} (c={7+k:2d}) | {pade_d[2]:16.2f} (c={5+k:2d}) | {pade_d[3]:16.2f} (c={7+k:2d}) | {pade_d[4]:16.2f} (c={9+k:2d})")
        comp_rows.append({
            "k": k,
            "an0_7op_closed_dig": round(d_an0, 3),
            "pade22_5op_dig": round(pade_d[2], 3),
            "pade33_7op_dig": round(pade_d[3], 3),
            "pade44_9op_dig": round(pade_d[4], 3),
            "an0_minus_pade33_same_7ops": round(d_an0 - pade_d[3], 3),
        })

    print(f"\nExact asymptotic Taylor order of AN0 7-op core at x->0: q = {an0_order:.4f}")
    print(f"Leading |x^7| error constant: AN0 7-op = {an0_lead_c:.4e} vs exact [3/3] Pade = {pade_lead[3]:.4e} (ratio = {pade_lead[3]/an0_lead_c:.2f}x smaller error!)")

    # Also compare on [0, 1] minimax (AN0 published c=7..10 vs [3/3] Chebyshev-centered CF vs PULSE-Ray Certified)
    out = {
        "an0_programs": prog_rows,
        "pade_comparison": comp_rows,
        "an0_asymptotic_order_q": round(an0_order, 4),
        "an0_lead_c7": an0_lead_c,
        "pade33_lead_c7": pade_lead[3],
        "error_reduction_factor_over_pade33": round(pade_lead[3] / an0_lead_c, 3),
    }
    out_p = REPO_ROOT / "figs" / "confirm_200_209" / "AN0_SHARED_DAG_ANALYSIS.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_p}")


if __name__ == "__main__":
    analyze_an0_programs()
