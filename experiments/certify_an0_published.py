"""TaylorModel-certify AN0's published programs with the same settings as
compute_certified_hv.py, so Table 2 compares Cert vs Cert.
(screen_only fronts store no per-point code: certify them via
`python -m baseline.fair_static_baselines --mode screen_only`.)

Usage:
  python experiments/certify_an0_published.py --workers 8
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import textwrap
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "proposed"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from experiments.certify_programs import certify_program
from laddergp.benchmarks import PAPER_PROGRAMS, PROVEN_EXP2, discrete_hv_from_points
from laddergp.dag import from_code
from laddergp.targets import HIGH_ACC_CMIN, TARGETS

CONFIRM_DIR = REPO_ROOT / "figs" / "confirm_200_209"
OUT = CONFIRM_DIR / "sota_external" / "CERTIFIED_AN0_PUBLISHED.json"


def _an0_item(item):
    tgt, c = item
    code = PAPER_PROGRAMS[tgt][c]
    tg = TARGETS[tgt]
    xu = tg.unseen_test(100_001)
    yu = tg.g(xu)
    yh = from_code(code).eval(xu)
    err = np.abs(yh - yu) / (np.abs(yu) if tg.kind == "rel" else 1.0)
    grid_err = float(np.max(err))
    if "sqrt" in code:  # sqrt has no TaylorModel (certify_programs.py raises/returns not pole-free)
        verdict, why = None, "N/A: sqrt not supported by TaylorModel"
    else:
      try:
        res = certify_program(tgt, "def f(x):\n" + textwrap.indent(code.strip(), "    "),
                              dps=60, n_iv=48, max_boxes=160, n_ulp=51, rel_tol=0.05)
        verdict, why = bool(res["iv_pole_free"]), ""
      except ZeroDivisionError:  # exact 1/0 at a certification sample point = pole on the domain
        verdict, why = False, "ZeroDivisionError at an mp sample point"
    return {"target": tgt, "c": c, "grid_err": grid_err, "grid_digits": round(-math.log10(max(grid_err, 1e-18)), 3),
            "published_err": PROVEN_EXP2.get(c) if tgt == "exp2" else None, "cert_pass": verdict, "note": why}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    an0_items = [(t, c) for t, d in PAPER_PROGRAMS.items() for c in sorted(d)]
    with ProcessPoolExecutor(args.workers) as ex:
        an0 = list(ex.map(_an0_item, an0_items))

    # exp2 HV in the paper's convention: published proven MRE per op count, window 7..16
    hv = {}
    for name, keep in (("all", lambda r: True), ("cert_pass_only", lambda r: r["cert_pass"])):
        pts = [(r["c"], r["published_err"]) for r in an0 if r["target"] == "exp2" and keep(r)]
        hv[name] = round(float(discrete_hv_from_points(pts, 16, cmin=HIGH_ACC_CMIN.get("exp2", 7))), 4)
    OUT.write_text(json.dumps({"an0_programs": an0, "an0_exp2_hv_7_16": hv}, indent=1), encoding="utf-8")

    for r in an0:
        print(f"AN0 {r['target']:7s} c={r['c']:2d} grid_dig={r['grid_digits']:6.2f} cert={r['cert_pass']} {r['note']}")
    print("AN0 exp2 HV(7..16) published-err:", hv)
    print("wrote", OUT.relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()
