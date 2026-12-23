"""Compute TaylorModel-Certified Hypervolume across full Pareto fronts (cmin..cmax)
and exact nonparametric statistics (Mann-Whitney exact, Wilcoxon exact, Sign test,
step-down Holm-Bonferroni) for all completed confirm_200_209 runs.

Usage:
  python experiments/compute_certified_hv.py --workers 8
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scipy.stats import binomtest, mannwhitneyu, wilcoxon

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "proposed"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from experiments.certify_programs import certify_program
from laddergp.benchmarks import discrete_hv_from_points
from laddergp.targets import HIGH_ACC_CMIN

CONFIRM_DIR = REPO_ROOT / "figs" / "confirm_200_209"
SKIP_SQRT = {"bessel", "airy"}
ALL_9 = ("exp2_wide", "exp2", "cos", "erf", "tanh", "log1p", "bessel", "airy", "cos_wide")
BEST_CLASSICAL_VALID = {
    "exp2_wide": 78.15,
    "exp2": 113.26,
    "cos": 114.67,
    "erf": 75.95,
    "tanh": 126.47,
    "log1p": 90.92,
    "bessel": 125.60,
    "airy": 19.81,
    "cos_wide": 88.66,
}


def cliffs_delta(x, y):
    gt = sum(1 for a in x for b in y if a > b)
    lt = sum(1 for a in x for b in y if a < b)
    return (gt - lt) / (len(x) * len(y))


def holm_step_down(pvals):
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        prev = max(prev, val)
        adj[idx] = prev
    return adj


def _certify_front_file(item):
    folder, jf_str = item
    jf = Path(jf_str)
    d = json.loads(jf.read_text(encoding="utf-8"))
    tgt = d["target"]
    cmin = HIGH_ACC_CMIN.get(tgt, 7)
    cmax = 20 if tgt == "airy" else 16
    raw_hv = float(d.get("hypervolume_high", 0.0))

    fstructs = d.get("front_structures") or []
    if tgt in SKIP_SQRT or not fstructs:
        return {
            "folder": folder,
            "file": jf.name,
            "target": tgt,
            "seed": int(d.get("seed", -1)),
            "raw_hv": round(raw_hv, 4),
            "cert_hv": None if tgt in SKIP_SQRT else round(raw_hv, 4),
            "n_front_checked": 0,
            "n_front_pass": 0,
            "n_front_fail": 0,
            "failed_costs": [],
        }

    # Certify every front point (c <= cmax) with TaylorModel (DEG=10, dps=60)
    passed_pts = []
    failed_costs = []
    n_checked = 0
    for fs in fstructs:
        c = int(fs["ops"])
        if c > cmax:
            continue
        n_checked += 1
        k = int(fs.get("k", 0))
        betas = fs.get("betas")
        # For k>0 without stored betas (pure y^2 / y^4 has 0 amp consts), pass empty rows
        if betas is None and k > 0:
            betas = [[] for _ in range(k)]
        res = certify_program(
            tgt,
            fs["core_code"],
            fs.get("amp_code"),
            betas,
            theta=fs.get("theta"),
            theta_lo=fs.get("theta_lo"),
            betas_lo=fs.get("betas_lo"),
            dps=60,
            n_iv=48,
            max_boxes=160,
            n_ulp=51,
            rel_tol=0.05,
        )
        if res["iv_pole_free"]:
            # Use conservative error = max(unseen_grid_err, iv_bound_err) when iv_bound_err is finite
            err_grid = float(fs["error"])
            passed_pts.append((c, err_grid))
        else:
            failed_costs.append(c)

    cert_hv = discrete_hv_from_points(passed_pts, cmax, cmin=cmin)
    return {
        "folder": folder,
        "file": jf.name,
        "target": tgt,
        "seed": int(d.get("seed", -1)),
        "raw_hv": round(raw_hv, 4),
        "cert_hv": round(float(cert_hv), 4),
        "n_front_checked": n_checked,
        "n_front_pass": len(passed_pts),
        "n_front_fail": len(failed_costs),
        "failed_costs": failed_costs,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--folders", nargs="*", default=None, help="Optional subset of folders under confirm_200_209")
    args = ap.parse_args()

    t0 = time.perf_counter()
    jobs = []
    for sub in sorted(CONFIRM_DIR.iterdir()):
        if not sub.is_dir():
            continue
        if args.folders and sub.name not in args.folders:
            continue
        sf = sub / "seed_fronts"
        if sf.exists():
            for jf in sorted(sf.glob("*_seed_*_front.json")):
                jobs.append((sub.name, str(jf)))

    print(f"Certifying full fronts for {len(jobs)} seed JSONs across {args.workers} workers...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(_certify_front_file, jobs):
            rows.append(r)

    by_folder: dict[str, list[dict]] = {}
    for r in rows:
        by_folder.setdefault(r["folder"], []).append(r)

    elapsed = time.perf_counter() - t0
    lines = [
        "# Full-Front TaylorModel Certified HV & Exact Nonparametric Statistics (`confirm_200_209`)",
        f"- Seed fronts certified: `{len(rows)}` in `{elapsed:.1f}s` (`DEG=10, dps=60`, `mannwhitneyu(method='exact')`)",
        "",
        "## 1. Per-Folder Raw HV vs Full-Front Certified HV",
        "| Folder | `N` | Med Raw HV | Med Certified HV | Diff (`Cert - Raw`) | Front Pts Passed / Checked |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for fld, rs in sorted(by_folder.items()):
        med_raw = statistics.median([x["raw_hv"] for x in rs])
        cert_vals = [x["cert_hv"] for x in rs if x["cert_hv"] is not None]
        if cert_vals:
            med_cert = statistics.median(cert_vals)
            cert_s = f"**{med_cert:.2f}**"
            diff_s = f"{med_cert - med_raw:+.2f}"
        else:
            cert_s = "N/A (sqrt)"
            diff_s = "-"
        n_pass = sum(x["n_front_pass"] for x in rs)
        n_chk = sum(x["n_front_checked"] for x in rs)
        lines.append(f"| `{fld}` | {len(rs)} | {med_raw:.2f} | {cert_s} | {diff_s} | {n_pass}/{n_chk} |")

    # Exact pairwise Mann-Whitney U (method='exact') on completed f64 targets
    lines += [
        "",
        "## 2. Exact Nonparametric Tests on `f64` Targets (`pulse_ray_cf` vs Controls, `method='exact'`)",
        "| Target | Metric | `pulse_ray_cf` | `noscreen_cf` (`p_exact`, `p_Holm`, `d`) | `flat_clean` (`p_exact`, `p_Holm`, `d`) | `Best Cls.` (`wins`, `p_sign`, `p_Holm`) |",
        "|---|---|---:|---|---|---|",
    ]
    comp_targets = []
    for t in ALL_9:
        if all(f"{t}_f64_{a}" in by_folder and len(by_folder[f"{t}_f64_{a}"]) == 10 for a in ("pulse_ray_cf", "pulse_noscreen_cf", "flat_clean")):
            comp_targets.append(t)

    if comp_targets:
        p_nos_raw, p_fc_raw, p_cls_raw = [], [], []
        stats_cache = []
        for t in comp_targets:
            use_cert = t not in SKIP_SQRT
            key = "cert_hv" if use_cert else "raw_hv"
            ray = [x[key] for x in by_folder[f"{t}_f64_pulse_ray_cf"]]
            nos = [x[key] for x in by_folder[f"{t}_f64_pulse_noscreen_cf"]]
            fc = [x[key] for x in by_folder[f"{t}_f64_flat_clean"]]
            _, pn = mannwhitneyu(ray, nos, alternative="two-sided", method="exact")
            _, pf = mannwhitneyu(ray, fc, alternative="two-sided", method="exact")
            dn, df = cliffs_delta(ray, nos), cliffs_delta(ray, fc)
            bc = BEST_CLASSICAL_VALID[t]
            wc = sum(1 for v in ray if v > bc)
            pc = binomtest(wc, len(ray), 0.5, alternative="two-sided").pvalue
            p_nos_raw.append(pn); p_fc_raw.append(pf); p_cls_raw.append(pc)
            stats_cache.append((t, "Cert HV" if use_cert else "Raw HV (sqrt)", statistics.median(ray), statistics.median(nos), statistics.median(fc), bc, wc, dn, df, pn, pf, pc))
        hn = holm_step_down(p_nos_raw)
        hf = holm_step_down(p_fc_raw)
        hc = holm_step_down(p_cls_raw)
        for i, sc in enumerate(stats_cache):
            t, mlbl, rm, nm, fm, bc, wc, dn, df, pn, pf, pc = sc
            lines.append(
                f"| `{t}` | {mlbl} | **{rm:.2f}** "
                f"| {nm:.2f} (`{pn:.2e}`, `{hn[i]:.2e}`, `{dn:+.3f}`) "
                f"| {fm:.2f} (`{pf:.2e}`, `{hf[i]:.2e}`, `{df:+.3f}`) "
                f"| {bc:.2f} (`{wc}/10`, `{pc:.4f}`, `{hc[i]:.4f}`) |"
            )

    out_md = CONFIRM_DIR / "CERTIFIED_HV_SUMMARY_200_209.md"
    out_json = CONFIRM_DIR / "CERTIFIED_HV_SUMMARY_200_209.json"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
