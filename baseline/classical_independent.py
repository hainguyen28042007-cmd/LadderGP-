"""Independent deterministic classical numerical approximation baselines (C1, C2, C3, C4).

Completely standalone from `laddergp.pulse` and `laddergp.screen`.
Implements:
  C1  Taylor/Maclaurin + Horner (mpmath dps=80, strictly inside allowed op set)
  C2  Minimax polynomial & rational (LP/Differential-Correction, Horner + Euclidean CF)
  C3  AAA rational approximation (Nakatsukasa-Sete-Trefethen 2018 -> P/Q and Euclidean CF)
  C4  Independent Scaling-and-Squaring (algebraic range reduction + Padé/Minimax core,
      realized via both Horner and Euclidean CF; includes 106-bit dd mode for exp2)

Every candidate is converted to a canonical `laddergp.dag.Prog`, verified strictly inside
the target's allowed op set ({+,-,*,/} + sqrt only for bessel/airy), evaluated through the
unified harness (`experiments/eval_harness.py`) on the identical 100,001-point unseen grid,
and audited for pole-freedom (TaylorModel DEG=10, dps=60) before finalizing the valid front.

Usage:
  python baseline/classical_independent.py --targets all --audit-poles
  python baseline/classical_independent.py --targets exp2 --dd
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mpmath as mp
import numpy as np
from scipy.optimize import linprog

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "proposed"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from baseline.human_crafted import (
    DagBuilder,
    _cheb_nodes,
    _fit_cheb_minimax_lp,
    _fit_rational_diff_corr,
    _target_mp,
)
from experiments.eval_harness import (
    ALL_9_TARGETS,
    audit_pole_free,
    eval_prog_unseen,
    hv_sensitivity,
    target_window,
)
from laddergp.dag import Prog
from laddergp.targets import TARGETS


# ---------------------------------------------------------------------------
# Standalone Euclidean Continued-Fraction realization (independent of screen.py)
# ---------------------------------------------------------------------------
def _poly_div_asc(num: Sequence[float], den: Sequence[float]) -> Tuple[List[float], List[float]]:
    """Polynomial division for ascending-power coeff lists [c0, c1, ..., cd]."""
    p = np.asarray(num, dtype=float)[::-1]
    q = np.asarray(den, dtype=float)[::-1]
    # Trim leading zeros
    while len(p) > 1 and abs(p[0]) < 1e-15:
        p = p[1:]
    while len(q) > 1 and abs(q[0]) < 1e-15:
        q = q[1:]
    if len(q) == 0 or abs(q[0]) < 1e-15:
        raise ZeroDivisionError("zero divisor polynomial")
    quot, rem = np.polydiv(p, q)
    q_asc = [float(v) for v in quot[::-1]]
    r_asc = [float(v) for v in rem[::-1]]
    while len(r_asc) > 1 and abs(r_asc[-1]) < 1e-14:
        r_asc.pop()
    return q_asc, r_asc


def _horner_monic(db: DagBuilder, var_uid: int, coefs: Sequence[float]) -> int:
    """Evaluate sum_{j=0}^d coefs[j] * var^j, skipping `* 1` when leading coeff == 1 and `+ 0` when const == 0."""
    cs = [float(v) for v in coefs]
    while len(cs) > 1 and abs(cs[-1]) < 1e-15:
        cs.pop()
    if len(cs) == 1:
        return db.c(cs[0])
    # Leading term
    if abs(cs[-1] - 1.0) < 1e-13:
        acc = var_uid
    else:
        acc = db.op("*", db.c(cs[-1]), var_uid)
    for idx in range(len(cs) - 2, -1, -1):
        cval = cs[idx]
        if abs(cval) > 1e-15:
            acc = db.op("+", acc, db.c(cval))
        if idx > 0:
            acc = db.op("*", acc, var_uid)
    return acc


def build_euclid_cf_prog(
    p_asc: Sequence[float],
    q_asc: Sequence[float],
    var_mode: str = "x",
    post_mul: Optional[str] = None,
    k_squarings: int = 0,
    amp_kind: str = "none",
    check_z_grid: Optional[np.ndarray] = None,
) -> Optional[Prog]:
    """Convert rational P(z)/Q(z) (ascending coeffs) into a canonical monic Euclidean CF Prog DAG.

    Factors out the leading coefficient L_i of each partial quotient q_i(z) into the numerator
    constant above it, saving 1 multiply per linear quotient ([1/1]->3 ops, [2/2]->6 ops, etc.).
    If `check_z_grid` is provided, rejects CFs whose intermediate denominators cross zero on the domain.
    """
    num = [float(v) for v in p_asc]
    den = [float(v) for v in q_asc]
    while len(num) > 1 and abs(num[-1]) < 1e-15:
        num.pop()
    while len(den) > 1 and abs(den[-1]) < 1e-15:
        den.pop()
    if not den or (len(den) == 1 and abs(den[0]) < 1e-15):
        return None

    # Euclidean algorithm: P/Q = q0 + 1 / (q1 + 1 / (q2 + ...))
    quots: List[List[float]] = []
    a, b = num, den
    for _ in range(16):
        if len(b) == 1 and abs(b[0]) < 1e-14:
            break
        try:
            q_i, r_i = _poly_div_asc(a, b)
        except Exception:
            return None
        quots.append(q_i)
        if len(r_i) == 1 and abs(r_i[0]) < 1e-13:
            break
        if len(r_i) >= len(b):
            return None
        a, b = b, r_i
    else:
        return None

    if not quots or not all(all(math.isfinite(c) for c in qi) for qi in quots):
        return None

    # Canonical monic normalization: q_0 + a_1 / (m_1 + a_2 / (m_2 + ...))
    # where every m_i (i >= 1) has leading coefficient 1.0.
    monic_q: List[List[float]] = [list(quots[0])]
    scales: List[float] = [1.0]
    for i in range(1, len(quots)):
        qi = list(quots[i])
        L_i = qi[-1]
        if abs(L_i) < 1e-15:
            return None
        monic_q.append([c / L_i for c in qi])
        scales.append(L_i)
    # Numerator of fraction entering level i (i >= 1) is a_i = 1 / (scales[i-1] * scales[i])
    num_consts = [1.0 / (scales[i - 1] * scales[i]) for i in range(1, len(monic_q))]
    if not all(math.isfinite(v) for v in num_consts):
        return None

    # Fast check against interior zeros of intermediate CF denominators (removable poles)
    if check_z_grid is not None and len(monic_q) > 1:
        z_arr = np.asarray(check_z_grid, dtype=float)
        val = np.polyval(monic_q[-1][::-1], z_arr)
        if np.min(np.abs(val)) < 1e-8 or (np.min(val) < 0 < np.max(val)):
            return None
        for idx in range(len(monic_q) - 2, 0, -1):
            val = np.polyval(monic_q[idx][::-1], z_arr) + num_consts[idx] / val
            if not np.all(np.isfinite(val)) or np.min(np.abs(val)) < 1e-8 or (np.min(val) < 0 < np.max(val)):
                return None

    db = DagBuilder()
    if var_mode == "x":
        z_id = 0
    elif var_mode == "x2":
        z_id = db.op("*", 0, 0)
    else:
        raise ValueError(var_mode)

    acc = _horner_monic(db, z_id, monic_q[-1])
    for idx in range(len(monic_q) - 2, -1, -1):
        frac = db.op("/", db.c(num_consts[idx]), acc)
        qi = monic_q[idx]
        if len(qi) == 1 and abs(qi[0]) < 1e-15:
            acc = frac
        else:
            acc = db.op("+", _horner_monic(db, z_id, qi), frac)

    if post_mul == "x":
        acc = db.op("*", 0, acc)
    elif post_mul == "sqrt":
        acc = db.op("*", db.sqrt(0), acc)

    if amp_kind == "y2":
        for _ in range(k_squarings):
            acc = db.op("*", acc, acc)
    elif amp_kind == "cos_2y2_m2":
        for _ in range(k_squarings):
            acc = db.op("-", db.op("*", acc, acc), db.c(2.0))
        acc = db.op("*", db.c(0.5), acc)
    elif amp_kind == "tanh_double":
        for _ in range(k_squarings):
            y2 = db.op("*", acc, acc)
            acc = db.op("/", db.op("+", acc, acc), db.op("+", db.c(1.0), y2))

    return db.build(acc)


def build_euclid_cf_mp_dd(
    p_mp: Sequence[Any],
    q_mp: Sequence[Any],
    k_squarings: int = 0,
    check_z_grid: Optional[np.ndarray] = None,
) -> Optional[Tuple[Prog, np.ndarray]]:
    """High-precision (mpmath dps=80) canonical monic Euclidean CF -> Prog with exact (hi, lo) split."""
    mp.mp.dps = 80

    def trim(c):
        out = [mp.mpf(v) for v in c]
        while len(out) > 1 and abs(out[-1]) < mp.mpf("1e-55"):
            out.pop()
        return out

    def pdiv(a, b):
        a = trim(a)
        b = trim(b)
        da, db_deg = len(a) - 1, len(b) - 1
        if abs(b[-1]) < mp.mpf("1e-55"):
            raise ZeroDivisionError
        if da < db_deg:
            return [mp.mpf(0)], a
        q = [mp.mpf(0)] * (da - db_deg + 1)
        r = list(a)
        for k in range(da - db_deg, -1, -1):
            ck = r[k + db_deg] / b[-1]
            q[k] = ck
            for j in range(db_deg + 1):
                r[k + j] -= ck * b[j]
        return trim(q), trim(r)

    a, b = trim(p_mp), trim(q_mp)
    quots = []
    for _ in range(16):
        q_i, r_i = pdiv(a, b)
        quots.append(q_i)
        if len(r_i) == 1 and abs(r_i[0]) < mp.mpf("1e-45"):
            break
        if len(r_i) >= len(b):
            return None
        a, b = b, r_i
    else:
        return None

    # Canonical monic normalization in mpmath
    monic_q = [list(quots[0])]
    scales = [mp.mpf(1)]
    for i in range(1, len(quots)):
        qi = list(quots[i])
        L_i = qi[-1]
        if abs(L_i) < mp.mpf("1e-55"):
            return None
        monic_q.append([c / L_i for c in qi])
        scales.append(L_i)
    num_consts = [mp.mpf(1) / (scales[i - 1] * scales[i]) for i in range(1, len(monic_q))]

    if check_z_grid is not None and len(monic_q) > 1:
        z_arr = np.asarray(check_z_grid, dtype=float)
        val = np.polyval([float(v) for v in monic_q[-1][::-1]], z_arr)
        if np.min(np.abs(val)) < 1e-8 or (np.min(val) < 0 < np.max(val)):
            return None
        for idx in range(len(monic_q) - 2, 0, -1):
            val = np.polyval([float(v) for v in monic_q[idx][::-1]], z_arr) + float(num_consts[idx]) / val
            if not np.all(np.isfinite(val)) or np.min(np.abs(val)) < 1e-8 or (np.min(val) < 0 < np.max(val)):
                return None

    # Build Prog and record exact mpmath values for every constant node
    db = DagBuilder()
    mp_consts: List[Tuple[float, float]] = []

    def add_c(val_mp) -> int:
        val_mp = mp.mpf(val_mp)
        hi = float(val_mp)
        lo = float(val_mp - mp.mpf(hi))
        mp_consts.append((hi, lo))
        return db.c(hi)

    def horner_monic_mp(var_uid: int, coefs) -> int:
        cs = trim(coefs)
        if len(cs) == 1:
            return add_c(cs[0])
        if abs(cs[-1] - mp.mpf(1)) < mp.mpf("1e-45"):
            acc = var_uid
        else:
            acc = db.op("*", add_c(cs[-1]), var_uid)
        for idx in range(len(cs) - 2, -1, -1):
            if abs(cs[idx]) > mp.mpf("1e-55"):
                acc = db.op("+", acc, add_c(cs[idx]))
            if idx > 0:
                acc = db.op("*", acc, var_uid)
        return acc

    acc = horner_monic_mp(0, monic_q[-1])
    for idx in range(len(monic_q) - 2, -1, -1):
        frac = db.op("/", add_c(num_consts[idx]), acc)
        qi = monic_q[idx]
        if len(qi) == 1 and abs(qi[0]) < mp.mpf("1e-55"):
            acc = frac
        else:
            acc = db.op("+", horner_monic_mp(0, qi), frac)

    for _ in range(k_squarings):
        acc = db.op("*", acc, acc)

    prog = db.build(acc)
    th_lo = np.array([lo for _, lo in mp_consts], dtype=float)
    return prog, th_lo


def _keep_best(cands: Dict[int, Dict[str, Any]], prog: Prog, tgt_name: str, family: str,
               note: str, cmax: int, precision: str = "f64",
               theta_lo: Optional[np.ndarray] = None, dd_grid=None):
    cost = prog.cost()
    if cost < 1 or cost > cmax:
        return
    # Verify strict op-set compliance: sqrt only allowed on bessel and airy
    if tgt_name not in ("bessel", "airy"):
        if any(nd[1] == "sqrt" for nd in prog.nodes):
            return
    ev = eval_prog_unseen(prog, tgt_name, precision=precision, n_test=100_001,
                          theta_lo=theta_lo, dd_unseen_grid=dd_grid)
    if not math.isfinite(ev["error"]):
        return
    prev = cands.get(cost)
    if prev is None or ev["error"] < prev["error"]:
        cands[cost] = {
            "family": family,
            "note": note,
            "ops": int(ev["ops"]),
            "tree_ops": int(ev["tree_ops"]),
            "n_consts": int(ev["n_consts"]),
            "error": float(ev["error"]),
            "digits": float(ev["digits"]),
            "core_code": prog.to_code("core"),
            "theta": [float(v) for v in prog.consts()],
            "theta_lo": [float(v) for v in theta_lo] if theta_lo is not None else None,
            "precision": precision,
        }


# ---------------------------------------------------------------------------
# C1: Taylor / Maclaurin + Horner (mpmath dps=80)
# ---------------------------------------------------------------------------
def build_c1_taylor(tgt_name: str, cmax: int = 16) -> Dict[int, Dict[str, Any]]:
    mp.mp.dps = 80
    tg = TARGETS[tgt_name]
    cands: Dict[int, Dict[str, Any]] = {}
    x0 = mp.mpf("0.5") * (mp.mpf(repr(tg.lo)) + mp.mpf(repr(tg.hi)))
    # Try expansion around 0 (Maclaurin) and around domain midpoint x0
    centers = [mp.mpf(0)]
    if abs(x0) > mp.mpf("1e-9") and not tg.open_left:
        centers.append(x0)

    # Even/odd/sqrt symmetry Maclaurin forms (standard textbook optimizations inside op set)
    if tgt_name in ("cos", "cos_wide"):
        tay = list(mp.taylor(mp.cos, mp.mpf(0), 2 * (cmax // 2 + 2)))
        even_c = [float(tay[2 * j]) for j in range(len(tay) // 2)]
        for deg in range(1, len(even_c)):
            db = DagBuilder()
            z = db.op("*", 0, 0)
            out = db.horner(z, even_c[:deg + 1])
            _keep_best(cands, db.build(out), tgt_name, "C1_taylor", f"Maclaurin_x2 deg={2*deg}", cmax)
    elif tgt_name in ("erf", "tanh"):
        fn = mp.erf if tgt_name == "erf" else mp.tanh
        tay = list(mp.taylor(fn, mp.mpf(0), 2 * (cmax // 2 + 2) + 1))
        odd_c = [float(tay[2 * j + 1]) for j in range(len(tay) // 2)]
        for deg in range(1, len(odd_c)):
            db = DagBuilder()
            z = db.op("*", 0, 0)
            out = db.op("*", 0, db.horner(z, odd_c[:deg + 1]))
            _keep_best(cands, db.build(out), tgt_name, "C1_taylor", f"Maclaurin_odd deg={2*deg+1}", cmax)
    elif tgt_name == "bessel":
        # I_{1/2}(x) = sqrt(2/(pi*x)) * sinh(x) = sqrt(x) * sqrt(2/pi) * sum x^(2j)/(2j+1)!
        pref = mp.sqrt(mp.mpf(2) / mp.pi)
        even_c = [float(pref / mp.factorial(2 * j + 1)) for j in range(cmax // 2 + 2)]
        for deg in range(1, len(even_c)):
            db = DagBuilder()
            z = db.op("*", 0, 0)
            out = db.op("*", db.sqrt(0), db.horner(z, even_c[:deg + 1]))
            _keep_best(cands, db.build(out), tgt_name, "C1_taylor", f"Maclaurin_sqrt_x2 deg={deg}", cmax)

    # General Taylor series around 0 and midpoint x0 (skip 0 for bessel due to sqrt branch point)
    max_d = cmax // 2 + 2
    for c_pt in centers:
        if tgt_name == "bessel" and c_pt == 0:
            continue
        try:
            tay = list(mp.taylor(lambda z: _target_mp(tgt_name, z), c_pt, max_d))
        except Exception:
            continue
        real_tay = []
        valid_tay = True
        for v in tay:
            if isinstance(v, mp.mpc):
                if abs(v.imag) > mp.mpf("1e-30"):
                    valid_tay = False
                    break
                v = v.real
            real_tay.append(float(v))
        if not valid_tay or not all(math.isfinite(c) for c in real_tay):
            continue
        for deg in range(1, len(real_tay)):
            db = DagBuilder()
            if c_pt == 0:
                u = 0
                lbl = f"Maclaurin deg={deg}"
            else:
                u = db.op("-", 0, db.c(float(c_pt)))
                lbl = f"Taylor(x0={float(c_pt):.2f}) deg={deg}"
            out = db.horner(u, real_tay[:deg + 1])
            _keep_best(cands, db.build(out), tgt_name, "C1_taylor", lbl, cmax)

    return cands


# ---------------------------------------------------------------------------
# C2: Minimax Polynomial & Rational (Horner + Euclidean CF)
# ---------------------------------------------------------------------------
def build_c2_minimax(tgt_name: str, cmax: int = 16) -> Dict[int, Dict[str, Any]]:
    tg = TARGETS[tgt_name]
    cands: Dict[int, Dict[str, Any]] = {}
    x = _cheb_nodes(tg.lo, tg.hi, 480, open_left=tg.open_left)
    y = tg.g(x)
    w = np.maximum(np.abs(y), np.finfo(float).tiny) if tg.kind == "rel" else np.ones_like(y)

    # 1. Direct polynomial minimax P(x)
    for d in range(1, cmax // 2 + 2):
        out = _fit_cheb_minimax_lp(x, y, w, d, tg.lo, tg.hi)
        if out is None:
            continue
        db = DagBuilder()
        _keep_best(cands, db.build(db.horner(0, out[0])), tgt_name, "C2_minimax", f"poly({d})", cmax)

    # 2. Direct rational minimax P(x)/Q(x) realized as BOTH Horner and Euclidean CF
    for dp in range(1, cmax // 2 + 1):
        for dq in range(1, cmax // 2 + 1):
            if dp + dq > cmax // 2 + 3:
                continue
            out = _fit_rational_diff_corr(x, y, w, dp, dq, tg.lo, tg.hi)
            if out is None:
                continue
            px, qx = out[0]
            db = DagBuilder()
            _keep_best(cands, db.build(db.op("/", db.horner(0, px), db.horner(0, qx))),
                       tgt_name, "C2_minimax", f"rat_horner[{dp}/{dq}]", cmax)
            cf_p = build_euclid_cf_prog(px, qx, var_mode="x", check_z_grid=x)
            if cf_p is not None:
                _keep_best(cands, cf_p, tgt_name, "C2_minimax", f"rat_cf[{dp}/{dq}]", cmax)

    # 3. Symmetry-aware even/odd/sqrt minimax (standard numerical analysis practice)
    z = x * x
    zlo, zhi = float(z.min()), float(z.max())
    sym_modes: List[Tuple[str, Optional[np.ndarray], Optional[str]]] = []
    if tgt_name in ("cos", "cos_wide"):
        sym_modes.append(("x2", None, None))
    elif tgt_name in ("erf", "tanh"):
        sym_modes.append(("x2", x, "x"))
    elif tgt_name == "bessel":
        sym_modes.append(("x2", np.sqrt(x), "sqrt"))
    elif tgt_name == "log1p":
        # x * P(x)/Q(x) for exact zero at x=0 under rel error
        sym_modes.append(("x", x, "x"))

    for vmode, pre_arr, post_m in sym_modes:
        g_var = z if vmode == "x2" else x
        glo, ghi = (zlo, zhi) if vmode == "x2" else (tg.lo, tg.hi)
        for d in range(1, cmax // 2 + 1):
            out = _fit_cheb_minimax_lp(g_var, y, w, d, glo, ghi, pre_mul=pre_arr)
            if out is None:
                continue
            db = DagBuilder()
            vid = db.op("*", 0, 0) if vmode == "x2" else 0
            core = db.horner(vid, out[0])
            if post_m == "x":
                core = db.op("*", 0, core)
            elif post_m == "sqrt":
                core = db.op("*", db.sqrt(0), core)
            _keep_best(cands, db.build(core), tgt_name, "C2_minimax", f"sym_{vmode}_poly({d})", cmax)

        for dp in range(0, cmax // 2):
            for dq in range(1, cmax // 2):
                if dp + dq > cmax // 2 + 2:
                    continue
                out = _fit_rational_diff_corr(g_var, y, w, dp, dq, glo, ghi, pre_mul=pre_arr)
                if out is None:
                    continue
                pz, qz = out[0]
                db = DagBuilder()
                vid = db.op("*", 0, 0) if vmode == "x2" else 0
                core = db.op("/", db.horner(vid, pz), db.horner(vid, qz))
                if post_m == "x":
                    core = db.op("*", 0, core)
                elif post_m == "sqrt":
                    core = db.op("*", db.sqrt(0), core)
                _keep_best(cands, db.build(core), tgt_name, "C2_minimax", f"sym_{vmode}_rat[{dp}/{dq}]", cmax)
                cf_p = build_euclid_cf_prog(pz, qz, var_mode=vmode, post_mul=post_m, check_z_grid=g_var)
                if cf_p is not None:
                    _keep_best(cands, cf_p, tgt_name, "C2_minimax", f"sym_{vmode}_cf[{dp}/{dq}]", cmax)

    return cands


# ---------------------------------------------------------------------------
# C3: AAA Rational Approximation (Nakatsukasa-Sete-Trefethen 2018 -> P/Q & CF)
# ---------------------------------------------------------------------------
def _aaa_barycentric(Z: np.ndarray, F: np.ndarray, mmax: int = 8, tol: float = 1e-13):
    """Standard AAA greedy barycentric rational algorithm returning iterates (z_j, f_j, w_j)."""
    Z = np.asarray(Z, dtype=float)
    F = np.asarray(F, dtype=float)
    M = len(Z)
    J = list(range(M))
    z_supp, f_supp = [], []
    R = np.full(M, np.mean(F), dtype=float)
    results = []
    for _ in range(mmax):
        err_vec = np.abs(F - R)
        j_idx = int(np.argmax(err_vec))
        if err_vec[j_idx] <= tol * max(1.0, float(np.max(np.abs(F)))):
            break
        if j_idx not in J:
            break
        z_supp.append(Z[j_idx])
        f_supp.append(F[j_idx])
        J.remove(j_idx)
        if not J:
            break
        zs = np.array(z_supp)
        fs = np.array(f_supp)
        Zj = Z[J]
        Fj = F[J]
        # Cauchy matrix C_ij = 1 / (Z_i - z_j)
        diff = Zj[:, None] - zs[None, :]
        if np.any(diff == 0):
            break
        C = 1.0 / diff
        A = (Fj[:, None] - fs[None, :]) * C
        try:
            _, _, Vt = np.linalg.svd(A, full_matrices=False)
        except np.linalg.LinAlgError:
            break
        w = Vt[-1, :]
        N_val = C @ (w * fs)
        D_val = C @ w
        R = F.copy()
        R[J] = N_val / D_val
        results.append((zs.copy(), fs.copy(), w.copy()))
    return results


def _barycentric_to_pq(zs: np.ndarray, fs: np.ndarray, ws: np.ndarray) -> Tuple[List[float], List[float]]:
    """Convert barycentric sum(w_j f_j / (x - z_j)) / sum(w_j / (x - z_j)) to monomial P/Q."""
    m = len(zs)
    # Use mpmath to avoid floating-point cancellation when multiplying (x - z_k)
    mp.mp.dps = 50

    def poly_mul(a, b):
        out = [mp.mpf(0)] * (len(a) + len(b) - 1)
        for i, va in enumerate(a):
            for j, vb in enumerate(b):
                out[i + j] += va * vb
        return out

    P = [mp.mpf(0)] * m
    Q = [mp.mpf(0)] * m
    for j in range(m):
        basis = [mp.mpf(1)]
        for k in range(m):
            if k != j:
                basis = poly_mul(basis, [-mp.mpf(repr(float(zs[k]))), mp.mpf(1)])
        wj = mp.mpf(repr(float(ws[j])))
        fj = mp.mpf(repr(float(fs[j])))
        for i, coeff in enumerate(basis):
            P[i] += wj * fj * coeff
            Q[i] += wj * coeff
    scale = max(abs(v) for v in Q)
    if scale == 0:
        raise ZeroDivisionError
    return [float(v / scale) for v in P], [float(v / scale) for v in Q]


def build_c3_aaa(tgt_name: str, cmax: int = 16) -> Dict[int, Dict[str, Any]]:
    tg = TARGETS[tgt_name]
    cands: Dict[int, Dict[str, Any]] = {}
    x = _cheb_nodes(tg.lo, tg.hi, 320, open_left=tg.open_left)
    y = tg.g(x)

    # Direct AAA in x
    for m_idx, (zs, fs, ws) in enumerate(_aaa_barycentric(x, y, mmax=8), start=1):
        if m_idx < 2:
            continue
        try:
            px, qx = _barycentric_to_pq(zs, fs, ws)
        except Exception:
            continue
        db = DagBuilder()
        _keep_best(cands, db.build(db.op("/", db.horner(0, px), db.horner(0, qx))),
                   tgt_name, "C3_aaa", f"AAA_horner(m={m_idx})", cmax)
        cf_p = build_euclid_cf_prog(px, qx, var_mode="x")
        if cf_p is not None:
            _keep_best(cands, cf_p, tgt_name, "C3_aaa", f"AAA_cf(m={m_idx})", cmax)

    # Symmetry-aware AAA in z = x^2 for even/odd/sqrt targets
    z = x * x
    sym_target = None
    post_m = None
    if tgt_name in ("cos", "cos_wide"):
        sym_target, post_m = y, None
    elif tgt_name in ("erf", "tanh"):
        mask = np.abs(x) > 1e-12
        z, sym_target, post_m = z[mask], y[mask] / x[mask], "x"
    elif tgt_name == "bessel":
        mask = x > 1e-12
        z, sym_target, post_m = z[mask], y[mask] / np.sqrt(x[mask]), "sqrt"

    if sym_target is not None:
        for m_idx, (zs, fs, ws) in enumerate(_aaa_barycentric(z, sym_target, mmax=7), start=1):
            if m_idx < 2:
                continue
            try:
                pz, qz = _barycentric_to_pq(zs, fs, ws)
            except Exception:
                continue
            db = DagBuilder()
            zid = db.op("*", 0, 0)
            core = db.op("/", db.horner(zid, pz), db.horner(zid, qz))
            if post_m == "x":
                core = db.op("*", 0, core)
            elif post_m == "sqrt":
                core = db.op("*", db.sqrt(0), core)
            _keep_best(cands, db.build(core), tgt_name, "C3_aaa", f"AAA_x2_horner(m={m_idx})", cmax)
            cf_p = build_euclid_cf_prog(pz, qz, var_mode="x2", post_mul=post_m)
            if cf_p is not None:
                _keep_best(cands, cf_p, tgt_name, "C3_aaa", f"AAA_x2_cf(m={m_idx})", cmax)

    return cands


# ---------------------------------------------------------------------------
# C4: Independent Scaling-and-Squaring (Horner + Euclidean CF, f64 & dd)
# ---------------------------------------------------------------------------
def build_c4_scaling_squaring(
    tgt_name: str, cmax: int = 16, precision: str = "f64"
) -> Dict[int, Dict[str, Any]]:
    mp.mp.dps = 80
    tg = TARGETS[tgt_name]
    cands: Dict[int, Dict[str, Any]] = {}
    dd_grid = None
    if precision == "dd":
        from laddergp.dd import get_dd_unseen
        dd_grid = get_dd_unseen(tg, 100_001)

    if tgt_name in ("exp2", "exp2_wide"):
        x_full = _cheb_nodes(tg.lo, tg.hi, 480, open_left=tg.open_left)
        k_hi = 13 if precision == "dd" else 11
        for k in range(1, k_hi + 1):
            # 4A. Exact mpmath Pade[L/M] of 2^(x/2^k) -> Horner & Euclidean CF -> k squarings
            kap = mp.log(2) / (mp.mpf(2) ** k)
            tay = [kap ** n / mp.factorial(n) for n in range(14)]
            for L in range(1, 6):
                for M in range(1, 6):
                    if L + M > 8:
                        continue
                    try:
                        p_c, q_c = mp.pade(tay[:L + M + 1], L, M)
                    except Exception:
                        continue
                    if precision == "dd":
                        res = build_euclid_cf_mp_dd(p_c, q_c, k_squarings=k, check_z_grid=x_full)
                        if res is not None:
                            prog_dd, th_lo = res
                            _keep_best(cands, prog_dd, tgt_name, "C4_ss_cf",
                                       f"dd k={k} Pade_CF[{L}/{M}]", cmax,
                                       precision="dd", theta_lo=th_lo, dd_grid=dd_grid)
                    else:
                        pf = [float(v) for v in p_c]
                        qf = [float(v) for v in q_c]
                        db = DagBuilder()
                        y_id = db.op("/", db.horner(0, pf), db.horner(0, qf))
                        for _ in range(k):
                            y_id = db.op("*", y_id, y_id)
                        _keep_best(cands, db.build(y_id), tgt_name, "C4_ss_horner",
                                   f"k={k} Pade[{L}/{M}]", cmax)
                        cf_p = build_euclid_cf_prog(pf, qf, var_mode="x", k_squarings=k, amp_kind="y2", check_z_grid=x_full)
                        if cf_p is not None:
                            _keep_best(cands, cf_p, tgt_name, "C4_ss_cf",
                                       f"k={k} Pade_CF[{L}/{M}]", cmax)

            if precision == "dd":
                continue

            # 4B. Independent Differential-Correction Minimax rational core -> Horner & CF -> k squarings
            scale = 2.0 ** (-k)
            y_sub = 2.0 ** (scale * x_full)
            w_sub = y_sub / float(2 ** k)
            for dp in range(1, 5):
                for dq in range(1, 5):
                    if dp + dq > 6:
                        continue
                    out_r = _fit_rational_diff_corr(x_full, y_sub, w_sub, dp, dq, tg.lo, tg.hi)
                    if out_r is None:
                        continue
                    px, qx = out_r[0]
                    db = DagBuilder()
                    y_id = db.op("/", db.horner(0, px), db.horner(0, qx))
                    for _ in range(k):
                        y_id = db.op("*", y_id, y_id)
                    _keep_best(cands, db.build(y_id), tgt_name, "C4_ss_horner",
                               f"k={k} minimax[{dp}/{dq}]", cmax)
                    cf_p = build_euclid_cf_prog(px, qx, var_mode="x", k_squarings=k, amp_kind="y2", check_z_grid=x_full)
                    if cf_p is not None:
                        _keep_best(cands, cf_p, tgt_name, "C4_ss_cf",
                                   f"k={k} minimax_CF[{dp}/{dq}]", cmax)

    elif tgt_name in ("cos", "cos_wide") and precision == "f64":
        x_full = _cheb_nodes(tg.lo, tg.hi, 480)
        z_grid = x_full * x_full
        zlo, zhi = float(z_grid.min()), float(z_grid.max())
        for k in range(1, 6):
            tay_z = [mp.mpf(2) * ((-1) ** n) * ((mp.mpf(2) ** (-k)) ** (2 * n)) / mp.factorial(2 * n)
                     for n in range(10)]
            for L in range(1, 5):
                for M in range(1, 5):
                    if L + M > 6:
                        continue
                    try:
                        p_c, q_c = mp.pade(tay_z[:L + M + 1], L, M)
                    except Exception:
                        continue
                    pf, qf = [float(v) for v in p_c], [float(v) for v in q_c]
                    cf_p = build_euclid_cf_prog(pf, qf, var_mode="x2", k_squarings=k, amp_kind="cos_2y2_m2")
                    if cf_p is not None:
                        _keep_best(cands, cf_p, tgt_name, "C4_ss_cf", f"k={k} cos_Pade_CF[{L}/{M}]", cmax)
            v_sub = 2.0 * np.cos(x_full * (2.0 ** (-k)))
            w_sub = np.ones_like(v_sub)
            for dp in range(1, 4):
                for dq in range(1, 4):
                    out_r = _fit_rational_diff_corr(z_grid, v_sub, w_sub, dp, dq, zlo, zhi)
                    if out_r is None:
                        continue
                    pz, qz = out_r[0]
                    cf_p = build_euclid_cf_prog(pz, qz, var_mode="x2", k_squarings=k, amp_kind="cos_2y2_m2")
                    if cf_p is not None:
                        _keep_best(cands, cf_p, tgt_name, "C4_ss_cf", f"k={k} cos_minimax_CF[{dp}/{dq}]", cmax)

    elif tgt_name == "tanh" and precision == "f64":
        x_full = _cheb_nodes(tg.lo, tg.hi, 480, open_left=tg.open_left)
        z_grid = x_full * x_full
        zlo, zhi = float(z_grid.min()), float(z_grid.max())
        for k in range(1, 4):
            y_sub = np.tanh((2.0 ** (-k)) * x_full)
            w_sub = np.maximum(np.abs(y_sub), np.finfo(float).tiny)
            for dp in range(0, 4):
                for dq in range(1, 4):
                    out_r = _fit_rational_diff_corr(z_grid, y_sub, w_sub, dp, dq, zlo, zhi, pre_mul=x_full)
                    if out_r is None:
                        continue
                    pz, qz = out_r[0]
                    cf_p = build_euclid_cf_prog(pz, qz, var_mode="x2", post_mul="x",
                                                k_squarings=k, amp_kind="tanh_double")
                    if cf_p is not None:
                        _keep_best(cands, cf_p, tgt_name, "C4_ss_cf", f"k={k} tanh_minimax_CF[{dp}/{dq}]", cmax)

    return cands


def run_target(tgt_name: str, precision: str = "f64", do_audit_poles: bool = True,
               include_aaa: bool = True) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cmin, cmax = target_window(tgt_name)
    families: Dict[str, Dict[int, Dict[str, Any]]] = {}
    if precision == "dd":
        families["C4_ss"] = build_c4_scaling_squaring(tgt_name, cmax=cmax, precision="dd")
    else:
        families["C1_taylor"] = build_c1_taylor(tgt_name, cmax=cmax)
        families["C2_minimax"] = build_c2_minimax(tgt_name, cmax=cmax)
        if include_aaa:
            families["C3_aaa"] = build_c3_aaa(tgt_name, cmax=cmax)
        families["C4_ss"] = build_c4_scaling_squaring(tgt_name, cmax=cmax, precision="f64")

    # Uniform TaylorModel pole filter on every Pareto point of every family
    fam_summary: Dict[str, Any] = {}
    envelope_raw: Dict[int, Dict[str, Any]] = {}
    envelope_valid: Dict[int, Dict[str, Any]] = {}

    for fname, by_c in families.items():
        pts_raw, pts_valid = [], []
        n_poles = 0
        for c, rec in sorted(by_c.items()):
            pts_raw.append((c, rec["error"]))
            if c not in envelope_raw or rec["error"] < envelope_raw[c]["error"]:
                envelope_raw[c] = dict(rec, source_family=fname)
            if do_audit_poles:
                pa = audit_pole_free(
                    tgt_name, rec["core_code"], theta=rec["theta"], theta_lo=rec.get("theta_lo")
                )
                rec["pole_audit"] = pa
                is_ok = (pa["pole_free"] is not False)  # True or None (sqrt not covered)
            else:
                is_ok = True
            if is_ok:
                pts_valid.append((c, rec["error"]))
                if c not in envelope_valid or rec["error"] < envelope_valid[c]["error"]:
                    envelope_valid[c] = dict(rec, source_family=fname)
            else:
                n_poles += 1

        fam_summary[fname] = {
            "hv_raw": hv_sensitivity(pts_raw, tgt_name),
            "hv_valid": hv_sensitivity(pts_valid, tgt_name),
            "n_points": len(pts_raw),
            "n_poles_excluded": n_poles,
            "by_cost": {str(c): rec for c, rec in sorted(by_c.items())},
        }

    env_raw_pts = [(c, r["error"]) for c, r in sorted(envelope_raw.items())]
    env_val_pts = [(c, r["error"]) for c, r in sorted(envelope_valid.items())]
    return {
        "target": tgt_name,
        "precision": precision,
        "window": [cmin, cmax],
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "families": fam_summary,
        "best_envelope_hv_raw": hv_sensitivity(env_raw_pts, tgt_name),
        "best_envelope_hv_valid": hv_sensitivity(env_val_pts, tgt_name),
        "best_envelope_front": env_val_pts,
        "best_envelope_by_cost": {str(c): r for c, r in sorted(envelope_valid.items())},
    }


def main():
    ap = argparse.ArgumentParser(description="Independent deterministic classical baselines (C1-C4)")
    ap.add_argument("--targets", nargs="+", default=["all"], help="Target names or 'all'")
    ap.add_argument("--dd", action="store_true", help="Also run C4 106-bit dd on exp2")
    ap.add_argument("--no-aaa", action="store_true", help="Skip C3 AAA")
    ap.add_argument("--no-poles", action="store_true", help="Skip TaylorModel pole audit")
    ap.add_argument("--force", action="store_true", help="Recompute even if JSON already exists")
    ap.add_argument("--outdir", default="figs/classical_independent", help="Output directory")
    a = ap.parse_args()

    tgts = list(ALL_9_TARGETS) if a.targets == ["all"] else list(a.targets)
    out_dir = REPO_ROOT / a.outdir
    out_dir.mkdir(parents=True, exist_ok=True)

    md_lines = [
        "# Independent Deterministic Classical Baselines (C1 Taylor, C2 Minimax, C3 AAA, C4 S&S)",
        "",
        "Strict op-set compliance (`{+,-,*,/}` + `sqrt` only for `bessel`/`airy`). "
        "Zero code shared with `pulse.py` or `screen.py`.",
        "",
        "| Target | Window | C1 Taylor | C2 Minimax | C3 AAA | C4 S&S (CF+Horner) | **Best Classical (Valid)** | Poles excl. |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for t in tgts:
        jf = out_dir / f"classical_{t}.json"
        if jf.exists() and not a.force:
            res = json.loads(jf.read_text(encoding="utf-8"))
            tag_s = "skip"
        else:
            res = run_target(t, precision="f64", do_audit_poles=not a.no_poles, include_aaa=not a.no_aaa)
            jf.write_text(json.dumps(res, indent=2), encoding="utf-8")
            tag_s = "done"
        fams = res["families"]
        c1 = fams["C1_taylor"]["hv_valid"]["hv_primary"]
        c2 = fams["C2_minimax"]["hv_valid"]["hv_primary"]
        c3 = fams["C3_aaa"]["hv_valid"]["hv_primary"] if "C3_aaa" in fams else 0.0
        c4 = fams["C4_ss"]["hv_valid"]["hv_primary"]
        best = res["best_envelope_hv_valid"]["hv_primary"]
        npol = sum(f["n_poles_excluded"] for f in fams.values())
        w0, w1 = res["window"]
        md_lines.append(
            f"| `{t}` | {w0}..{w1} | {c1:.2f} | {c2:.2f} | {c3:.2f} | {c4:.2f} | **{best:.2f}** | {npol} |"
        )
        print(f"[{tag_s}] classical {t:10s}: C1={c1:6.2f} C2={c2:6.2f} C3={c3:6.2f} C4={c4:6.2f} BEST={best:6.2f} ({res['elapsed_s']}s)", flush=True)

    if a.dd:
        jf_dd = out_dir / "classical_exp2_dd.json"
        if jf_dd.exists() and not a.force:
            res_dd = json.loads(jf_dd.read_text(encoding="utf-8"))
            tag_dd = "skip"
        else:
            res_dd = run_target("exp2", precision="dd", do_audit_poles=not a.no_poles, include_aaa=False)
            jf_dd.write_text(json.dumps(res_dd, indent=2), encoding="utf-8")
            tag_dd = "done"
        c4dd = res_dd["families"]["C4_ss"]["hv_valid"]["hv_primary"]
        max_dig = max((r["digits"] for r in res_dd["best_envelope_by_cost"].values()), default=0.0)
        md_lines.append(
            f"| `exp2 (dd)` | 7..16 | - | - | - | **{c4dd:.2f}** ({max_dig:.2f} dig) | **{c4dd:.2f}** | {res_dd['families']['C4_ss']['n_poles_excluded']} |"
        )
        print(f"[{tag_dd}] classical exp2 dd: C4_dd={c4dd:.2f} max_dig={max_dig:.2f} ({res_dd['elapsed_s']}s)", flush=True)

    summary_p = out_dir / "CLASSICAL_SUMMARY.md"
    summary_p.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nSaved summary: {summary_p}")


if __name__ == "__main__":
    main()
