"""Uniform TaylorModel pole audit & ns/eval benchmark for confirm_200_209 (P0-4).

Audits all saved best_program ASTs across figs/confirm_200_209/ using degree-10
TaylorModel (dps=60) in parallel, and measures wall-clock ns/eval (f64 vs 106-bit dd)
using experiments/eval_harness.py.

Usage:
  python experiments/audit_confirm_200_209.py
"""
from __future__ import annotations

import json
import math
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "proposed"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from experiments.certify_programs import _parse_ssa_func, certify_program
from experiments.eval_harness import benchmark_ns_per_eval
from laddergp.dag import Prog


def _ssa_to_prog(code: str, arg_name: str = "x", override_theta=None) -> Prog:
    consts, ops, ret_var, _ = _parse_ssa_func(code, arg_name)
    nodes = []
    vmap = {arg_name: 0}
    c_idx = 0
    for cname, cval in consts.items():
        uid = len(nodes) + 1
        val = float(override_theta[c_idx]) if (override_theta is not None and c_idx < len(override_theta)) else float(cval)
        nodes.append([uid, "c", val, 0])
        vmap[cname] = uid
        c_idx += 1

    def _ref(tok):
        if isinstance(tok, (int, float)):
            uid = len(nodes) + 1
            nodes.append([uid, "c", float(tok), 0])
            return uid
        return vmap[tok]

    for lhs, op, a, b in ops:
        if op == "sqrt":
            uid = len(nodes) + 1
            nodes.append([uid, "sqrt", _ref(a), 0])
        elif op == "neg":
            z_uid = _ref(0.0)
            uid = len(nodes) + 1
            nodes.append([uid, "-", z_uid, _ref(a)])
        else:
            ra, rb = _ref(a), _ref(b)
            uid = len(nodes) + 1
            nodes.append([uid, op, ra, rb])
        vmap[lhs] = uid
    return Prog(nodes, vmap[ret_var])

CONFIRM_DIR = REPO_ROOT / "figs" / "confirm_200_209"
SKIP_SQRT = {"bessel", "airy"}


def _audit_one(item):
    folder, jf_str = item
    jf = Path(jf_str)
    d = json.loads(jf.read_text(encoding="utf-8"))
    tgt = d["target"]
    bp = d.get("best_program")
    if not bp or not bp.get("core_code"):
        return {
            "folder": folder, "file": jf.name, "target": tgt, "seed": d.get("seed", -1),
            "status": "NO_BP", "iv_pole_free": False, "iv_bound_digits": 0.0,
            "ops": 0, "k": 0, "unseen_dig": 0.0,
        }
    err = float(bp.get("error", 1.0))
    unseen_dig = -math.log10(max(err, 1e-35))
    if tgt in SKIP_SQRT:
        return {
            "folder": folder, "file": jf.name, "target": tgt, "seed": d.get("seed", -1),
            "status": "N/A_SQRT", "iv_pole_free": None, "iv_bound_digits": None,
            "ops": int(bp.get("ops", 0)), "k": int(bp.get("k", 0)),
            "unseen_dig": round(unseen_dig, 4),
        }
    res = certify_program(
        tgt,
        bp["core_code"],
        bp.get("amp_code"),
        bp.get("betas"),
        theta=bp.get("theta"),
        theta_lo=bp.get("theta_lo"),
        betas_lo=bp.get("betas_lo"),
        dps=60,
        n_iv=48,
        max_boxes=160,
        n_ulp=101,
        rel_tol=0.05,
    )
    return {
        "folder": folder,
        "file": jf.name,
        "target": tgt,
        "seed": int(d.get("seed", -1)),
        "status": "PASS" if res["iv_pole_free"] else "FAIL",
        "iv_pole_free": bool(res["iv_pole_free"]),
        "iv_bound_digits": round(float(res.get("iv_bound_digits", 0.0)), 4) if res["iv_pole_free"] else 0.0,
        "iv_boxes": int(res.get("iv_boxes", 0)),
        "ops": int(bp.get("ops", 0)),
        "core_ops": int(bp.get("core_ops", 0)),
        "amp_ops": int(bp.get("amp_ops", 0)),
        "k": int(bp.get("k", 0)),
        "unseen_dig": round(unseen_dig, 4),
    }


def _bench_ns_for_folder(folder: str, precision: str) -> dict:
    sf_dir = CONFIRM_DIR / folder / "seed_fronts"
    files = sorted(sf_dir.glob("*_seed_*_front.json"))
    ns_f64_list = []
    ns_dd_list = []
    ops_list = []
    for jf in files:
        d = json.loads(jf.read_text(encoding="utf-8"))
        bp = d.get("best_program")
        if not bp or not bp.get("core_code"):
            continue
        core = _ssa_to_prog(bp["core_code"], "x", bp.get("theta"))
        amp = _ssa_to_prog(bp["amp_code"], "y") if bp.get("amp_code") else None
        k = int(bp.get("k", 0))
        betas = np.asarray(bp.get("betas"), float) if bp.get("betas") else None
        th_lo = np.asarray(bp.get("theta_lo"), float) if bp.get("theta_lo") else None
        b_lo = np.asarray(bp.get("betas_lo"), float) if bp.get("betas_lo") else None
        ns64 = benchmark_ns_per_eval(core, d["target"], precision="f64", n_points=10_000, repeats=5, amp=amp, k=k, betas=betas)
        ns_f64_list.append(ns64)
        ops_list.append(int(bp.get("ops", 0)))
        if precision == "dd":
            nsdd = benchmark_ns_per_eval(core, d["target"], precision="dd", n_points=10_000, repeats=5, amp=amp, k=k, betas=betas, theta_lo=th_lo, betas_lo=b_lo)
            ns_dd_list.append(nsdd)
    med64 = statistics.median(ns_f64_list) if ns_f64_list else float("nan")
    meddd = statistics.median(ns_dd_list) if ns_dd_list else None
    med_ops = statistics.median(ops_list) if ops_list else 0
    return {
        "folder": folder,
        "n": len(ns_f64_list),
        "med_ops": med_ops,
        "med_ns_f64": round(med64, 2),
        "med_ns_dd": round(meddd, 2) if meddd is not None else None,
        "ratio_dd_over_f64": round(meddd / med64, 2) if (meddd is not None and med64 > 0) else None,
    }


def main():
    t0 = time.perf_counter()
    jobs = []
    for sub in sorted(CONFIRM_DIR.iterdir()):
        if not sub.is_dir():
            continue
        sf = sub / "seed_fronts"
        if sf.exists():
            for jf in sorted(sf.glob("*_seed_*_front.json")):
                jobs.append((sub.name, str(jf)))
        elif sub.name == "screen_only":
            for child in sorted(sub.iterdir()):
                csf = child / "seed_fronts"
                if csf.exists():
                    for jf in sorted(csf.glob("*_seed_*_front.json")):
                        jobs.append((f"screen_only/{child.name}", str(jf)))

    # 1) Benchmark ns/eval FIRST (fast, ~3s) so any parsing issue fails fast
    dd_folders = [
        ("exp2_dd_pulse_ray_cf", "dd"),
        ("exp2_dd_pulse_noscreen_cf", "dd"),
        ("exp2_dd_flat_clean", "dd"),
        ("exp2_dd_legacy", "dd"),
        ("exp2_f64_pulse_ray_cf", "f64"),
        ("exp2_wide_f64_pulse_ray_cf", "f64"),
    ]
    ns_rows = []
    for fld, prec in dd_folders:
        if (CONFIRM_DIR / fld / "seed_fronts").exists():
            ns_rows.append(_bench_ns_for_folder(fld, prec))
    sc_dd = CONFIRM_DIR / "screen_only" / "screen_only_ray_cf_dd" / "seed_fronts"
    if sc_dd.exists():
        ns_rows.append(_bench_ns_for_folder("screen_only/screen_only_ray_cf_dd", "dd"))
    print("ns/eval benchmark DONE:", len(ns_rows), "rows", flush=True)

    # 2) Uniform TaylorModel audit in parallel
    print(f"Auditing {len(jobs)} best_program ASTs with TaylorModel (DEG=10, dps=60)...", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for r in ex.map(_audit_one, jobs):
            results.append(r)

    # Group audit by folder
    by_folder: dict[str, list[dict]] = {}
    for r in results:
        by_folder.setdefault(r["folder"], []).append(r)

    elapsed = time.perf_counter() - t0
    lines = [
        "# Uniform TaylorModel Pole Audit & ns/eval Benchmark (`confirm_200_209`)",
        f"- Total ASTs audited: `{len(results)}` in `{elapsed:.1f}s` (`DEG=10, dps=60`)",
        "",
        "## 1. TaylorModel Pole-Free Audit Summary",
        "| Folder | Audited | PASS | FAIL | N/A (sqrt) | Med Unseen Dig | Med Certified IV Dig |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    total_pass = total_fail = total_na = 0
    for fld, rs in sorted(by_folder.items()):
        n_pass = sum(1 for x in rs if x["status"] == "PASS")
        n_fail = sum(1 for x in rs if x["status"] == "FAIL")
        n_na = sum(1 for x in rs if x["status"] == "N/A_SQRT")
        total_pass += n_pass
        total_fail += n_fail
        total_na += n_na
        u_digs = [x["unseen_dig"] for x in rs if x["unseen_dig"] > 0]
        iv_digs = [x["iv_bound_digits"] for x in rs if x["status"] == "PASS"]
        med_u = f"{statistics.median(u_digs):.2f}" if u_digs else "-"
        med_iv = f"{statistics.median(iv_digs):.2f}" if iv_digs else "-"
        lines.append(f"| `{fld}` | {len(rs)} | **{n_pass}** | {n_fail} | {n_na} | {med_u} | {med_iv} |")
    lines.append(f"| **TOTAL** | **{len(results)}** | **{total_pass}** | **{total_fail}** | **{total_na}** | - | - |")

    lines += [
        "",
        "## 2. Execution Cost Benchmark (`ns/eval` per point, vectorized `n=10,000`, `min of 5`)",
        "| Method / Folder | `N` | Med `ops` | `f64` (`ns/eval`) | `106-bit dd` (`ns/eval`) | Overhead (`dd / f64`) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for nr in ns_rows:
        dd_s = f"{nr['med_ns_dd']:.1f}" if nr["med_ns_dd"] is not None else "-"
        rat_s = f"**{nr['ratio_dd_over_f64']:.1f}x**" if nr["ratio_dd_over_f64"] is not None else "-"
        lines.append(f"| `{nr['folder']}` | {nr['n']} | {nr['med_ops']:.0f} | {nr['med_ns_f64']:.1f} | {dd_s} | {rat_s} |")

    out_md = CONFIRM_DIR / "AUDIT_POLES_AND_NS_200_209.md"
    out_json = CONFIRM_DIR / "AUDIT_POLES_AND_NS_200_209.json"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out_json.write_text(json.dumps({"audit": results, "ns_eval": ns_rows}, indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
