"""Unified evaluation harness for GECCO 2027 (PULSE-Ray, SOTA SR, and Classical baselines).

Single authoritative evaluator ensuring identical:
  1. Unseen 100,001-point test grid (f64 and 106-bit dd with mpmath dps=60 reference).
  2. Normalized L_inf error and digits = -log10(max_err) per op count c = cmin..cmax.
  3. Discrete Hypervolume (HV) + sensitivity check across reference/floor/cap settings.
  4. Unified op-count accounting (DAG ops, tree ops for tree-based SR, and #constants theta).
  5. Uniform pole-free validation via TaylorModel (DEG=10, dps=60); pole programs excluded equally.
  6. Dual L_inf rescoring for data-driven SR competitors: (a) raw L_inf, (b) L_inf minimax polish.
  7. Statistical testing: two-sided MWU + Cliff's delta + Holm (m=15 primary, m=5 per competitor)
     for stochastic SOTA; exact two-sided sign test + one-sample Wilcoxon (+ Holm m=9) vs best
     deterministic classical envelope.

Usage:
  python experiments/eval_harness.py --reproduce-an0
  python experiments/eval_harness.py --compare-c10 --out figs/ch1_an0_c10_report.md
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "proposed"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from laddergp.benchmarks import (
    PAPER_PROGRAMS,
    PROVEN_EXP2,
    discrete_hv_from_points,
    paper_front,
)
from laddergp.dag import Prog, from_code, identity
from laddergp.fitting import fit_minimax, max_err
from laddergp.targets import HIGH_ACC_CMIN, TARGETS

ALL_9_TARGETS = ("exp2", "cos", "erf", "tanh", "log1p", "bessel", "airy", "exp2_wide", "cos_wide")
SOTA_5_TARGETS = ("exp2", "cos", "erf", "exp2_wide", "tanh")
NO_SQRT_7_TARGETS = ("exp2", "cos", "erf", "tanh", "log1p", "exp2_wide", "cos_wide")


def target_window(tgt_name: str, default_cmax: int = 16) -> Tuple[int, int]:
    cmin = int(HIGH_ACC_CMIN.get(tgt_name, 7))
    cmax = 20 if tgt_name == "airy" else int(default_cmax)
    return cmin, max(cmin, cmax)


def prog_dag_ops(prog: Prog) -> int:
    """Canonical DAG arithmetic operation count (number of non-constant nodes)."""
    return int(prog.cost())


def prog_tree_ops(prog: Prog) -> int:
    """Expanded expression-tree op count (counts shared DAG subexpressions per use)."""
    by_id = {int(n[0]): n for n in prog.nodes}

    def count(nid: int) -> int:
        if nid == 0:
            return 0
        nd = by_id[nid]
        op = nd[1]
        if op == "c":
            return 0
        if op == "sqrt":
            return 1 + count(int(nd[2]))
        return 1 + count(int(nd[2])) + count(int(nd[3]))

    return int(count(int(prog.out)))


def prog_n_consts(prog: Prog) -> int:
    """Count of numerical constant nodes (theta) in a Prog."""
    return int(prog.n_consts())


def eval_prog_unseen(
    prog: Prog,
    tgt_name: str,
    precision: str = "f64",
    n_test: int = 100_001,
    amp: Optional[Prog] = None,
    k: int = 0,
    betas: Optional[np.ndarray] = None,
    theta_lo: Optional[np.ndarray] = None,
    betas_lo: Optional[np.ndarray] = None,
    dd_unseen_grid=None,
) -> Dict[str, Any]:
    """Evaluate a Prog (or ladder amp^k o prog) on the identical 100,001-point unseen grid."""
    tg = TARGETS[tgt_name]
    a_prog = identity() if amp is None else amp
    th = prog.consts()
    bs = np.zeros((0, a_prog.n_consts())) if (betas is None or k == 0) else np.asarray(betas, float)
    total_ops = int(prog.cost() + int(k) * a_prog.cost())
    tree_ops = prog_tree_ops(prog) if k == 0 else total_ops
    n_consts = int(prog.n_consts() + (int(k) * a_prog.n_consts() if k > 0 else 0))

    if precision == "dd":
        from laddergp.dd import get_dd_unseen, max_err_dd
        if dd_unseen_grid is None:
            dd_unseen_grid = get_dd_unseen(tg, n_test)
        xu, gu_h, gu_l = dd_unseen_grid
        th_l = np.zeros_like(th) if theta_lo is None else np.asarray(theta_lo, float)
        bs_l = np.zeros_like(bs) if betas_lo is None else np.asarray(betas_lo, float)
        err = float(max_err_dd(prog, a_prog, th, th_l, bs, bs_l, xu, gu_h, gu_l, tg.kind))
    else:
        xu = tg.unseen_test(n_test)
        gu = tg.g(xu)
        err = float(max_err(prog, a_prog, th, bs, xu, gu, tg.kind))

    digits = -math.log10(err) if (err > 0.0 and math.isfinite(err)) else (300.0 if err == 0.0 else 0.0)
    return {
        "target": tgt_name,
        "precision": precision,
        "ops": total_ops,
        "tree_ops": tree_ops,
        "n_consts": n_consts,
        "error": err,
        "digits": digits,
        "core_ops": int(prog.cost()),
        "amp_ops": int(a_prog.cost()),
        "k": int(k),
    }


def benchmark_ns_per_eval(
    prog: Prog,
    tgt_name: str,
    precision: str = "f64",
    n_points: int = 10_000,
    repeats: int = 5,
    amp: Optional[Prog] = None,
    k: int = 0,
    betas: Optional[np.ndarray] = None,
    theta_lo: Optional[np.ndarray] = None,
    betas_lo: Optional[np.ndarray] = None,
) -> float:
    """Measure wall-clock execution cost in nanoseconds per point (f64 vs 106-bit dd)."""
    tg = TARGETS[tgt_name]
    a_prog = identity() if amp is None else amp
    th = prog.consts()
    bs = np.zeros((0, a_prog.n_consts())) if (betas is None or k == 0) else np.asarray(betas, float)
    x = tg.unseen_test(n_points)

    if precision == "dd":
        from laddergp.dd import eval_ladder_dd
        th_l = np.zeros_like(th) if theta_lo is None else np.asarray(theta_lo, float)
        bs_l = np.zeros_like(bs) if betas_lo is None else np.asarray(betas_lo, float)
        # Warm-up
        eval_ladder_dd(prog, a_prog, th, th_l, bs, bs_l, x)
        best_dt = math.inf
        for _ in range(repeats):
            t0 = time.perf_counter()
            eval_ladder_dd(prog, a_prog, th, th_l, bs, bs_l, x)
            best_dt = min(best_dt, time.perf_counter() - t0)
    else:
        from laddergp.fitting import eval_ladder
        # Warm-up
        eval_ladder(prog, a_prog, th, bs, x)
        best_dt = math.inf
        for _ in range(repeats):
            t0 = time.perf_counter()
            eval_ladder(prog, a_prog, th, bs, x)
            best_dt = min(best_dt, time.perf_counter() - t0)
    return float(best_dt * 1e9 / max(1, len(x)))


def rescore_sr_program(
    prog: Prog,
    tgt_name: str,
    n_test: int = 100_001,
    do_polish: bool = True,
) -> Dict[str, Any]:
    """Dual L_inf rescoring for a data-driven SR competitor: raw L_inf + L_inf minimax polish."""
    raw = eval_prog_unseen(prog, tgt_name, precision="f64", n_test=n_test)
    out = {"raw": raw, "polished": None}
    if not do_polish:
        return out
    tg = TARGETS[tgt_name]
    p_copy = prog.copy()
    th0 = p_copy.consts()
    if len(th0) == 0:
        out["polished"] = dict(raw)
        return out
    free = np.ones(len(th0), bool)
    id_amp = identity()
    th_pol, _, _ = fit_minimax(p_copy, id_amp, 0, tg, th0, np.zeros((0, 0)), free, 300, 40, 6)
    p_copy.set_consts(th_pol)
    pol = eval_prog_unseen(p_copy, tgt_name, precision="f64", n_test=n_test)
    # Keep polished only if it did not worsen unseen L_inf error
    if pol["error"] <= raw["error"]:
        out["polished"] = pol
        out["polished_prog"] = p_copy
    else:
        out["polished"] = dict(raw)
        out["polished_prog"] = prog.copy()
    return out


def hv_sensitivity(
    front_pts: Sequence[Tuple[int, float]],
    tgt_name: str,
    cmax_override: Optional[int] = None,
) -> Dict[str, float]:
    """Compute HV under primary and sensitivity reference points/windows."""
    cmin, cmax = target_window(tgt_name)
    if cmax_override is not None:
        cmax = int(cmax_override)
    pts = [(int(c), float(e)) for c, e in front_pts]
    best_by_c: Dict[int, float] = {}
    for c, e in pts:
        if math.isfinite(e) and e > 0:
            best_by_c[c] = min(e, best_by_c.get(c, math.inf))

    def hv_custom(lo: int, hi: int, floor_dig: float = 0.0, cap_dig: Optional[float] = None) -> float:
        total = 0.0
        cur_best = math.inf
        for c in range(1, hi + 1):
            if c in best_by_c:
                cur_best = min(cur_best, best_by_c[c])
            if c >= lo and math.isfinite(cur_best):
                d = max(0.0, -math.log10(cur_best) - floor_dig)
                if cap_dig is not None:
                    d = min(d, max(0.0, cap_dig - floor_dig))
                total += d
        return float(total)

    return {
        "hv_primary": float(discrete_hv_from_points(pts, cmax, cmin=cmin)),
        "hv_full_1_cmax": float(discrete_hv_from_points(pts, cmax, cmin=1)),
        "hv_floor1": hv_custom(cmin, cmax, floor_dig=1.0, cap_dig=None),
        "hv_cap16": hv_custom(cmin, cmax, floor_dig=0.0, cap_dig=16.0),
    }


def audit_pole_free(
    tgt_name: str,
    core_code: str,
    amp_code: Optional[str] = None,
    betas: Optional[Sequence[Sequence[float]]] = None,
    theta: Optional[Sequence[float]] = None,
    theta_lo: Optional[Sequence[float]] = None,
    betas_lo: Optional[Sequence[Sequence[float]]] = None,
    dps: int = 60,
    n_iv: int = 48,
    max_boxes: int = 160,
) -> Dict[str, Any]:
    """Uniform TaylorModel (DEG=10, dps=60) pole check. Flags bessel/airy honestly."""
    if tgt_name in ("bessel", "airy"):
        return {
            "covered": False,
            "pole_free": None,
            "iv_bound_err": None,
            "iv_bound_digits": None,
            "note": "TaylorModel does not cover sqrt (bessel/airy)",
        }
    from experiments.certify_programs import certify_program
    try:
        r = certify_program(
            tgt_name,
            core_code,
            amp_code,
            betas,
            theta=theta,
            theta_lo=theta_lo,
            betas_lo=betas_lo,
            dps=dps,
            n_iv=n_iv,
            max_boxes=max_boxes,
            n_ulp=201,
            rel_tol=0.05,
        )
    except Exception as exc:
        return {
            "covered": True,
            "pole_free": False,
            "iv_bound_err": None,
            "iv_bound_digits": None,
            "f64_digits": None,
            "iv_boxes": None,
            "note": f"ERROR: {exc}",
        }
    return {
        "covered": True,
        "pole_free": bool(r.get("iv_pole_free", False)),
        "iv_bound_err": r.get("iv_bound_err"),
        "iv_bound_digits": r.get("iv_bound_digits"),
        "f64_digits": r.get("f64_digits"),
        "iv_boxes": r.get("iv_boxes"),
        "note": "OK" if r.get("iv_pole_free") else "POLE/FAIL",
    }


# ---------------------------------------------------------------------------
# Exact non-parametric statistics (GECCO 2027 protocol)
# ---------------------------------------------------------------------------
def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float:
    gt = sum(1 for a in x for b in y if a > b)
    lt = sum(1 for a in x for b in y if a < b)
    return (gt - lt) / (len(x) * len(y))


def exact_mwu_two_sided(x: Sequence[float], y: Sequence[float]) -> float:
    """Exact two-sided Mann-Whitney U p-value (handles ties; exact for n1+n2 <= 20)."""
    n1, n2 = len(x), len(y)
    if n1 + n2 > 20:
        from scipy.stats import mannwhitneyu
        return float(mannwhitneyu(x, y, alternative="two-sided").pvalue)
    combined = sorted([(float(v), 0) for v in x] + [(float(v), 1) for v in y], key=lambda t: t[0])
    ranks = [0.0] * len(combined)
    i = 0
    while i < len(combined):
        j = i
        while j + 1 < len(combined) and combined[j + 1][0] == combined[i][0]:
            j += 1
        avg_r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[k] = avg_r
        i = j + 1
    r1_obs = sum(r for r, (_, g) in zip(ranks, combined) if g == 0)
    u1_obs = r1_obs - n1 * (n1 + 1) / 2.0
    u_min = min(u1_obs, n1 * n2 - u1_obs)
    total = 0
    extreme = 0
    for comb in itertools.combinations(ranks, n1):
        total += 1
        u1 = sum(comb) - n1 * (n1 + 1) / 2.0
        if min(u1, n1 * n2 - u1) <= u_min + 1e-12:
            extreme += 1
    return extreme / total


def exact_sign_test_two_sided(x: Sequence[float], const_val: float) -> Tuple[int, int, float]:
    """Exact two-sided sign test of stochastic sample x against deterministic baseline."""
    nz = [v - const_val for v in x if abs(v - const_val) > 1e-12]
    n = len(nz)
    wins = sum(1 for d in nz if d > 0)
    if n == 0:
        return 0, 0, 1.0
    k = min(wins, n - wins)
    p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return wins, n, min(1.0, 2.0 * p)


def exact_wilcoxon_one_sample(x: Sequence[float], const_val: float) -> float:
    """Exact two-sided one-sample Wilcoxon signed-rank test against deterministic constant."""
    nz = [v - const_val for v in x if abs(v - const_val) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    indexed = sorted([(abs(d), 1 if d > 0 else -1) for d in nz], key=lambda t: t[0])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][0] == indexed[i][0]:
            j += 1
        avg_r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[k] = avg_r
        i = j + 1
    w_plus = sum(r for r, (_, s) in zip(ranks, indexed) if s > 0)
    w_tot = sum(ranks)
    w_min = min(w_plus, w_tot - w_plus)
    extreme = 0
    for mask in range(1 << n):
        wp = sum(ranks[b] for b in range(n) if (mask >> b) & 1)
        if min(wp, w_tot - wp) <= w_min + 1e-12:
            extreme += 1
    return extreme / (1 << n)


def holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


# ---------------------------------------------------------------------------
# AN0 published programs reproduction & c <= 10 comparison
# ---------------------------------------------------------------------------
def reproduce_an0(audit_poles: bool = True) -> Dict[str, Any]:
    """Re-evaluate every published AutoNumerics-Zero program through the unified harness.

    For `cos`, reports both the closed grid [0, pi/2] (including x=0) and the open-left
    grid (0, pi/2] matching the AN0 paper, because AN0's 15- and 17-op cos programs divide
    by 0.5*x^2 (removable singularity at x=0) and 9-op cos has an interior removable zero.
    """
    report: Dict[str, Any] = {}
    for tgt_name, progs_by_c in PAPER_PROGRAMS.items():
        cmin, cmax = target_window(tgt_name)
        tg = TARGETS[tgt_name]
        xu_open = None
        gu_open = None
        if tgt_name == "cos":
            xu_all = tg.unseen_test(100_001)
            mask = xu_all > 1e-12
            xu_open = xu_all[mask]
            gu_open = tg.g(xu_open)
        rows = []
        front_pts = []
        front_pts_open = []
        for c_pub, code in sorted(progs_by_c.items()):
            prog = from_code(code)
            ev = eval_prog_unseen(prog, tgt_name, precision="f64", n_test=100_001)
            ev_open_err, ev_open_dig = None, None
            if xu_open is not None:
                e_op = float(max_err(prog, identity(), prog.consts(), np.zeros((0, 0)), xu_open, gu_open, tg.kind))
                ev_open_err = e_op
                ev_open_dig = -math.log10(e_op) if (e_op > 0 and math.isfinite(e_op)) else 0.0
                front_pts_open.append((ev["ops"], e_op))
            pole = audit_pole_free(tgt_name, prog.to_code("core"), theta=prog.consts()) if audit_poles else {"covered": False}
            prov = PROVEN_EXP2.get(c_pub) if tgt_name == "exp2" else None
            rows.append({
                "pub_ops": int(c_pub),
                "dag_ops": ev["ops"],
                "tree_ops": ev["tree_ops"],
                "n_consts": ev["n_consts"],
                "unseen_err": ev["error"],
                "unseen_digits": ev["digits"],
                "open_unseen_err": ev_open_err,
                "open_unseen_digits": ev_open_dig,
                "proven_err": prov,
                "proven_digits": (-math.log10(prov) if prov else None),
                "pole_free": pole.get("pole_free"),
                "iv_bound_digits": pole.get("iv_bound_digits"),
            })
            front_pts.append((ev["ops"], ev["error"]))
        entry = {
            "window": [cmin, cmax],
            "hv": hv_sensitivity(front_pts, tgt_name),
            "programs": rows,
        }
        if front_pts_open:
            entry["hv_open_domain"] = hv_sensitivity(front_pts_open, tgt_name)
        report[tgt_name] = entry
    return report


def _load_front_digits_by_c(json_path: Path) -> Dict[int, float]:
    j = json.loads(json_path.read_text(encoding="utf-8"))
    out: Dict[int, float] = {}
    for c, e in j.get("front", []):
        if e > 0 and math.isfinite(e):
            out[int(c)] = -math.log10(float(e))
    return out


def build_c10_markdown(an0_rep: Dict[str, Any], out_md: Optional[Path] = None) -> str:
    """Build exact op-by-op comparison table (c <= 10 and full window) vs AN0 published bounds."""
    lines = [
        "# Unified Harness: AutoNumerics-Zero Reproduction & Op-by-Op Comparison (`c <= 10`)",
        "",
        "Evaluated on the identical 100,001-point unseen test grid (`f64` and `dd` where applicable).",
        "",
    ]

    # Load static CF baselines if already generated
    sc_base = REPO_ROOT / "figs" / "confirm_200_209" / "screen_only"
    cls_base = REPO_ROOT / "figs" / "classical_independent"

    for tgt_name, info in an0_rep.items():
        cmin, cmax = info["window"]
        hv = info["hv"]
        lines.append(f"## Target `{tgt_name}` (window `{cmin}..{cmax}`)")
        open_note = ""
        if "hv_open_domain" in info:
            open_note = f" | **Open `(0, hi]` HV = `{info['hv_open_domain']['hv_primary']:.2f}`**"
        lines.append(
            f"- **AN0 Reproduced HV:** `HV({cmin}..{cmax}) = {hv['hv_primary']:.2f}`{open_note} | "
            f"`HV(1..{cmax}) = {hv['hv_full_1_cmax']:.2f}` | `HV_floor1 = {hv['hv_floor1']:.2f}` | "
            f"`HV_cap16 = {hv['hv_cap16']:.2f}`"
        )
        lines.append("")

        # Optional comparison fronts (static CF, independent classical C4/C2)
        flat_cf_p = sc_base / "screen_only_flat_cf" / "seed_fronts" / f"{tgt_name}_seed_000_front.json"
        ray_cf_dd_p = sc_base / "screen_only_ray_cf_dd" / "seed_fronts" / f"{tgt_name}_seed_000_front.json"
        cls_best_p = cls_base / f"classical_{tgt_name}.json"

        flat_cf = _load_front_digits_by_c(flat_cf_p) if flat_cf_p.exists() else {}
        ray_cf_dd = _load_front_digits_by_c(ray_cf_dd_p) if ray_cf_dd_p.exists() else {}
        cls_best: Dict[int, float] = {}
        if cls_best_p.exists():
            cj = json.loads(cls_best_p.read_text(encoding="utf-8"))
            for c, e in cj.get("best_envelope_front", []):
                if e > 0 and math.isfinite(e):
                    cls_best[int(c)] = -math.log10(float(e))

        lines.append("| ops | AN0 Closed dig | AN0 Open / Proven dig | `#theta` | IV Cert | `screen_flat_cf` | Classical Best | `ray_cf_dd` |")
        lines.append("|---:|---:|---:|---:|---|---:|---:|---:|")
        for r in info["programs"]:
            c = r["dag_ops"]
            if r.get("open_unseen_digits") is not None:
                prov_s = f"{r['open_unseen_digits']:.2f} (open)"
            elif r["proven_digits"] is not None:
                prov_s = f"{r['proven_digits']:.2f}"
            else:
                prov_s = "-"
            if r["pole_free"] is None:
                pf_s = "N/A (sqrt)"
            elif r["pole_free"]:
                pf_s = f"OK ({r['iv_bound_digits']:.2f})" if r["iv_bound_digits"] is not None else "OK"
            else:
                pf_s = "Unverified (IV)"
            fc_s = f"{flat_cf[c]:.2f}" if c in flat_cf else "-"
            cb_s = f"{cls_best[c]:.2f}" if c in cls_best else "-"
            dd_s = f"{ray_cf_dd[c]:.2f}" if c in ray_cf_dd else "-"
            lines.append(
                f"| {c} | {r['unseen_digits']:.2f} | {prov_s} | {r['n_consts']} | {pf_s} | {fc_s} | {cb_s} | {dd_s} |"
            )
        lines.append("")

    txt = "\n".join(lines)
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(txt, encoding="utf-8")
    return txt


def main():
    ap = argparse.ArgumentParser(description="Unified GECCO 2027 evaluation harness")
    ap.add_argument("--reproduce-an0", action="store_true", help="Reproduce AN0 published programs + pole audit")
    ap.add_argument("--no-poles", action="store_true", help="Skip slow TaylorModel audit during quick checks")
    ap.add_argument("--out", default="figs/ch1_an0_reproduction.md", help="Output Markdown report path")
    a = ap.parse_args()
    if a.reproduce_an0 or True:
        rep = reproduce_an0(audit_poles=not a.no_poles)
        out_p = Path(a.out)
        md = build_c10_markdown(rep, out_md=out_p)
        json_out = out_p.with_suffix(".json")
        json_out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(md)
        print(f"\nSaved: {out_p} and {json_out}")


if __name__ == "__main__":
    main()
