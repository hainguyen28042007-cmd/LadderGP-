"""Quantitative verification of Slope Law (H4) and Domain-Width x Precision Boundary.

First-principles ray slope law (H4):
    s_ray(q, beta, |A|, alpha_amp) = (q - alpha_amp) * log10(beta) / |A|   [digits / op]
where:
  - q          = local rational approximation order of core C (q = n + m + 1 for type (n, m))
  - beta       = input domain contraction factor per rung (beta=2 for y^2 and 2y^2-1; beta=4 for y^4)
  - |A|        = arithmetic op cost per rung (|y^2|=1, |y^4|=2, |2y^2-1|=3, |2y/(1+y^2)|=4)
  - alpha_amp  = derivative error amplification exponent (1 for y^2/y^4; 2 for Chebyshev 2y^2-1 near y=1)

Checks:
  1. Empirical ray slopes measured directly from saved Pareto fronts (consecutive rungs on identical
     core DAGs in exp2, exp2_wide, exp2 dd) vs exact theoretical predictions (1.204, 1.806, etc.).
  2. Rounding-floor cutoff k* where truncation meets beta^(alpha_amp * k) * eps_prec.
  3. Domain-width R x Precision (f32, f64, 106-bit dd) crossover map predicting when amplification
     beats spending extra ops on a deeper flat rational core (Pade/CF).

Usage:
  python experiments/verify_slope_law_h4.py --out figs/ch1_slope_law_h4.md
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mpmath as mp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "proposed"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def predicted_ray_slope(q: int, beta: float, amp_ops: int, alpha_amp: int = 1) -> float:
    """Theoretical digits gained per additional arithmetic op along a ray."""
    return (q - alpha_amp) * math.log10(beta) / float(amp_ops)


def _core_struct_sig(core_code: str, c_ops: int) -> str:
    """Strip numeric constant literals so identical core DAG topologies group across rungs k."""
    if not core_code:
        return f"c{c_ops}"
    lines = []
    for ln in core_code.splitlines():
        s = ln.strip()
        if not s or s.startswith("def ") or s.startswith("c"):
            continue
        lines.append(s)
    return ";".join(lines) if lines else f"c{c_ops}"


def extract_ray_slopes_from_json(json_path: Path) -> List[Dict[str, Any]]:
    """Find groups of Pareto points sharing the same core DAG topology & amp_ops across consecutive k."""
    if not json_path.exists():
        return []
    j = json.loads(json_path.read_text(encoding="utf-8"))
    fs = j.get("front_structures") or []
    groups: Dict[Tuple[int, int, str], List[Tuple[int, int, float]]] = {}
    for pt in fs:
        k = int(pt.get("k", 0))
        if k <= 0:
            continue
        c_ops = int(pt["core_ops"])
        a_ops = int(pt["amp_ops"])
        c_sig = _core_struct_sig(pt.get("core_code", ""), c_ops)
        e = float(pt["error"])
        if e > 0 and math.isfinite(e):
            groups.setdefault((c_ops, a_ops, c_sig), []).append((k, int(pt["ops"]), -math.log10(e)))

    rays = []
    for (c_ops, a_ops, _), pts in groups.items():
        pts = sorted(pts, key=lambda t: t[0])
        if len(pts) < 3:
            continue
        # Only use unsaturated interior points (digits < 14.2 for f64, < 28 for dd)
        prec = (j.get("best_program") or {}).get("precision", "f64")
        cap = 26.0 if prec == "dd" else 14.0
        clean = [p for p in pts if 1.0 < p[2] < cap]
        if len(clean) < 3:
            continue
        ops_arr = np.array([p[1] for p in clean], dtype=float)
        dig_arr = np.array([p[2] for p in clean], dtype=float)
        slope, intercept = np.polyfit(ops_arr, dig_arr, 1)
        pred = slope * ops_arr + intercept
        ss_res = float(np.sum((dig_arr - pred) ** 2))
        ss_tot = float(np.sum((dig_arr - np.mean(dig_arr)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0
        step_slopes = [
            (clean[i + 1][2] - clean[i][2]) / max(1, clean[i + 1][1] - clean[i][1])
            for i in range(len(clean) - 1)
        ]
        rays.append({
            "file": str(json_path.relative_to(REPO_ROOT)),
            "precision": prec,
            "core_ops": c_ops,
            "amp_ops": a_ops,
            "n_rungs": len(clean),
            "k_range": [clean[0][0], clean[-1][0]],
            "ops_range": [clean[0][1], clean[-1][1]],
            "dig_range": [round(clean[0][2], 2), round(clean[-1][2], 2)],
            "emp_slope": float(slope),
            "step_med_slope": float(np.median(step_slopes)),
            "r2": float(r2),
        })
    return rays


def exp2_domain_precision_crossover() -> List[Dict[str, Any]]:
    """Analytical + mpmath exact crossover: flat Pade-CF vs S&S Pade-CF across (R, precision)."""
    mp.mp.dps = 60
    precisions = [
        ("f32", mp.mpf("1.19e-7"), 7.0),
        ("f64", mp.mpf("2.22e-16"), 15.65),
        ("dd106", mp.mpf("4.93e-32"), 31.3),
    ]
    half_widths = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    cmax = 16
    cmin = 7

    def eval_pade_cf_family(R: float, eps_p, cap_dig: float, k_max: int) -> Tuple[float, int, float]:
        """Exact end-to-end error (truncation + first-order rounding) for exp2 on [0, R]."""
        # Op cost of [n/n] Euclidean CF is ~2*n + 1 (e.g., [2/2]->5 ops, [3/3]->7 ops, [4/4]->9 ops)
        xs = [mp.mpf(R) * mp.mpf(i) / 40 for i in range(1, 41)]
        best_by_c: Dict[int, Tuple[float, int]] = {}
        for k in range(0, k_max + 1):
            kap = mp.log(2) / (mp.mpf(2) ** k)
            tay = [kap ** n / mp.factorial(n) for n in range(16)]
            for n in range(1, 7):
                ops = 2 * n + 1 + k
                if ops > cmax:
                    continue
                try:
                    p_c, q_c = mp.pade(tay[:2 * n + 1], n, n)
                except Exception:
                    continue
                # Truncation error on [0, R]
                max_rel = mp.mpf(0)
                for xv in xs:
                    pv = sum(p_c[j] * (xv ** j) for j in range(len(p_c)))
                    qv = sum(q_c[j] * (xv ** j) for j in range(len(q_c)))
                    if abs(qv) < mp.mpf("1e-50"):
                        max_rel = mp.mpf("1")
                        break
                    val = (pv / qv) ** (2 ** k)
                    ref = mp.power(2, xv)
                    max_rel = max(max_rel, abs(val - ref) / ref)
                # First-order rounding amplification through k squarings: ~(2^k + 2*n) * eps_p
                err_tot = float(max_rel + (mp.mpf(2) ** k + 2 * n) * eps_p)
                dig = min(cap_dig, -math.log10(max(err_tot, 1e-300)))
                if ops not in best_by_c or dig > best_by_c[ops][0]:
                    best_by_c[ops] = (dig, k)
        # Discrete HV(cmin..cmax)
        hv = 0.0
        cur = 0.0
        best_k_at_cmax = 0
        for c in range(1, cmax + 1):
            if c in best_by_c and best_by_c[c][0] > cur:
                cur = best_by_c[c][0]
                best_k_at_cmax = best_by_c[c][1]
            if c >= cmin:
                hv += cur
        return hv, best_k_at_cmax, cur

    rows = []
    for pname, eps_p, cap_d in precisions:
        for R in half_widths:
            hv_flat, _, dig_flat = eval_pade_cf_family(R, eps_p, cap_d, k_max=0)
            hv_amp, best_k, dig_amp = eval_pade_cf_family(R, eps_p, cap_d, k_max=12)
            rows.append({
                "precision": pname,
                "R": R,
                "hv_flat": round(hv_flat, 2),
                "hv_amp": round(hv_amp, 2),
                "delta_hv": round(hv_amp - hv_flat, 2),
                "best_k": int(best_k),
                "dig_flat_c16": round(dig_flat, 2),
                "dig_amp_c16": round(dig_amp, 2),
            })
    return rows


def main():
    ap = argparse.ArgumentParser(description="Verify Slope Law (H4) and Domain x Precision crossover")
    ap.add_argument("--out", default="figs/ch1_slope_law_h4.md", help="Output Markdown report")
    a = ap.parse_args()

    # 1. Theoretical reference table
    theory = [
        ("exp2 / exp2_wide — CF (2,2) 5-op core + y^2", 5, 2, 1, 1),
        ("exp2 / exp2_wide — CF (2,2) 5-op core + y^4", 5, 4, 2, 1),
        ("exp2 / exp2_wide — (3,3) 7-op core + y^2",    7, 2, 1, 1),
        ("exp2 / exp2_wide — (4,4) 9-op core + y^2",    9, 2, 1, 1),
        ("cos / cos_wide — even (1,1) in x^2 (q=6) + 2y^2-1", 6, 2, 3, 2),
        ("cos / cos_wide — even (2,2) in x^2 (q=10) + 2y^2-1", 10, 2, 3, 2),
        ("tanh — odd (1,1) in x^2 (q=7) + 2y/(1+y^2)",  7, 2, 4, 1),
    ]

    # 2. Scan existing saved fronts for empirical multi-rung rays
    search_globs = [
        REPO_ROOT / "figs" / "confirm_200_209" / "exp2_wide_f64_pulse_ray_cf" / "seed_fronts",
        REPO_ROOT / "figs" / "confirm_200_209" / "exp2_dd_pulse_ray_cf" / "seed_fronts",
        REPO_ROOT / "figs" / "dev2b_dd_pulse_ray_cf" / "seed_fronts",
        REPO_ROOT / "figs" / "dev2b_dd_legacy" / "seed_fronts",
        REPO_ROOT / "results" / "st_pulse_ray_cf_exp2_wide_300s" / "seed_fronts",
        REPO_ROOT / "results" / "st_full_exp2_wide_300s" / "seed_fronts",
    ]
    emp_rays: List[Dict[str, Any]] = []
    for d in search_globs:
        if d.exists():
            for jf in sorted(d.glob("*_front.json")):
                emp_rays.extend(extract_ray_slopes_from_json(jf))

    # 3. Domain x Precision crossover
    cross = exp2_domain_precision_crossover()

    lines = [
        "# Quantitative Verification of Slope Law (H4) & Domain x Precision Boundary",
        "",
        "## 1. First-Principles Ray Slope Formula",
        "",
        r"$$s_{\mathrm{ray}}(q, \beta, |A|, \alpha_{\mathrm{amp}}) = \frac{(q - \alpha_{\mathrm{amp}})\log_{10}(\beta)}{|A|} \quad \text{(digits / op)}$$",
        "",
        "| Core & Amplifier Regime | $q$ | $\\beta$ | $|A|$ | $\\alpha_{\\mathrm{amp}}$ | Predicted $s_{\\mathrm{ray}}$ (dig/op) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, q, beta, a_ops, alpha in theory:
        s = predicted_ray_slope(q, beta, a_ops, alpha)
        lines.append(f"| {name} | {q} | {beta} | {a_ops} | {alpha} | **{s:.4f}** |")

    lines += [
        "",
        "## 2. Empirical Multi-Rung Rays Extracted from Saved Fronts",
        "",
        "| Source JSON | Prec | `|C|` | `|A|` | Rungs (`k`) | `ops` | `digits` | OLS Slope | Med Step Slope | $R^2$ |",
        "|---|---|---:|---:|---|---|---|---:|---:|---:|",
    ]
    for r in emp_rays[:30]:
        lines.append(
            f"| `{r['file']}` | `{r['precision']}` | {r['core_ops']} | {r['amp_ops']} | "
            f"{r['n_rungs']} (`{r['k_range'][0]}..{r['k_range'][1]}`) | `{r['ops_range'][0]}..{r['ops_range'][1]}` | "
            f"`{r['dig_range'][0]:.2f}..{r['dig_range'][1]:.2f}` | **{r['emp_slope']:.3f}** | "
            f"{r['step_med_slope']:.3f} | {r['r2']:.4f} |"
        )
    if not emp_rays:
        lines.append("| *(No multi-rung rays found yet — run after Batch 1 completes)* | - | - | - | - | - | - | - | - | - |")

    lines += [
        "",
        "## 3. Domain Width ($R$) $\\times$ Precision Crossover Map for $2^x$ on $[0, R]$ (`c=7..16`)",
        "",
        "| Precision | Domain $[0, R]$ | Flat CF HV | S&S CF HV | $\\Delta$HV (Amp Gain) | Optimal $k$ at $c=16$ | Dig Flat (`c=16`) | Dig Amp (`c=16`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in cross:
        lines.append(
            f"| `{row['precision']}` | `[0, {row['R']}]` | {row['hv_flat']:.2f} | {row['hv_amp']:.2f} | "
            f"**{row['delta_hv']:+.2f}** | {row['best_k']} | {row['dig_flat_c16']:.2f} | {row['dig_amp_c16']:.2f} |"
        )

    out_p = REPO_ROOT / a.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    md = "\n".join(lines) + "\n"
    out_p.write_text(md, encoding="utf-8")
    print(md)
    print(f"Saved: {out_p}")


if __name__ == "__main__":
    main()
