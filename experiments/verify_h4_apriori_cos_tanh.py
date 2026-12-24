"""A priori verification of Ray Slope Law (H4) on cos (2y^2 - 1) and tanh (2y / (1 + y^2)).

Strictly executes the protocol pre-registered in docs/PREREGISTRATION_H4_COS_TANH.md
(committed at edd0851 BEFORE this script was written or executed).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import mpmath as mp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def eval_poly_mp(coeffs, z):
    acc = mp.mpf(0)
    for c in reversed(coeffs):
        acc = acc * z + c
    return acc


def eval_poly_f64(coeffs_f64, z):
    acc = np.zeros_like(z, dtype=np.float64)
    for c in reversed(coeffs_f64):
        acc = acc * z + c
    return acc


def verify_cos_family():
    """Family A: cos(x) with A_cos(y) = 2y^2 - 1 (beta=2, |A|=3, alpha_amp=2)."""
    mp.mp.dps = 80
    # Taylor series of cos(u) as a function of z = u^2: sum_{j>=0} (-1)^j z^j / (2j)!
    tay_z = [((-1) ** j) / mp.factorial(2 * j) for j in range(12)]

    # Pre-registered cores: (d, m) in z = u^2 -> local order q = 2*(d + m) + 2
    cores = [
        ("[1/1] in x^2", 1, 1, 6, 4 * math.log10(2) / 3.0),
        ("[2/1] in x^2", 2, 1, 8, 6 * math.log10(2) / 3.0),
        ("[2/2] in x^2", 2, 2, 10, 8 * math.log10(2) / 3.0),
    ]
    domains = [("narrow [0, pi/2]", mp.pi / 2), ("wide [0, 4*pi]", 4 * mp.pi)]
    amp_ops = 3
    results = []

    for dom_name, R in domains:
        xs_mp = [R * mp.mpf(i) / 80 for i in range(1, 81)]
        refs_mp = [mp.cos(x) for x in xs_mp]
        xs_f64 = np.linspace(0.0, float(R), 4001, dtype=np.float64)[1:]
        refs_f64 = np.cos(xs_f64)

        for cname, d, m, q, pred_s_op in cores:
            p_c, q_c = mp.pade(tay_z, d, m)
            p_f64 = [float(c) for c in p_c]
            q_f64 = [float(c) for c in q_c]

            mp_digs = {}
            f64_digs = {}
            for k in range(2, 13):
                # High-precision mpmath dps=80 (truncation regime)
                if k <= 8:
                    scale = mp.mpf(2) ** k
                    max_e = mp.mpf(0)
                    for x, ref in zip(xs_mp, refs_mp):
                        u = x / scale
                        z = u * u
                        y = eval_poly_mp(p_c, z) / eval_poly_mp(q_c, z)
                        for _ in range(k):
                            y = 2 * y * y - 1
                        max_e = max(max_e, abs(y - ref))
                    mp_digs[k] = float(-mp.log10(max(max_e, mp.mpf("1e-75"))))

                # float64 evaluation (rounding floor & post-floor degradation)
                u64 = xs_f64 / float(2 ** k)
                z64 = u64 * u64
                y64 = eval_poly_f64(p_f64, z64) / eval_poly_f64(q_f64, z64)
                for _ in range(k):
                    y64 = 2.0 * y64 * y64 - 1.0
                e64 = float(np.max(np.abs(y64 - refs_f64)))
                f64_digs[k] = float(-math.log10(max(e64, 1e-18)))

            ks_fit = np.array([3, 4, 5, 6, 7], dtype=float)
            digs_fit = np.array([mp_digs[int(k)] for k in ks_fit], dtype=float)
            slope_rung, _ = np.polyfit(ks_fit, digs_fit, 1)
            slope_op = slope_rung / amp_ops
            pred_fit = slope_rung * ks_fit + np.mean(digs_fit - slope_rung * ks_fit)
            ss_res = float(np.sum((digs_fit - pred_fit) ** 2))
            ss_tot = float(np.sum((digs_fit - np.mean(digs_fit)) ** 2))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
            rel_err_pct = 100.0 * (slope_op - pred_s_op) / pred_s_op
            passed = (abs(rel_err_pct) <= 2.0) and (r2 >= 0.9999)

            # Post-floor f64 degradation slope (k where f64 peaks -> k=12)
            k_peak = max(range(2, 13), key=lambda kk: f64_digs[kk])
            post_ks = [kk for kk in range(max(k_peak + 1, 6), 13)]
            f64_deg_rung = None
            if len(post_ks) >= 3:
                f64_deg_rung = float(np.polyfit(np.array(post_ks, float), np.array([f64_digs[kk] for kk in post_ks], float), 1)[0])

            results.append({
                "family": "cos",
                "domain": dom_name,
                "core": cname,
                "q": q,
                "pred_s_op": round(pred_s_op, 5),
                "emp_s_op": round(float(slope_op), 5),
                "rel_err_pct": round(float(rel_err_pct), 3),
                "r2": round(float(r2), 6),
                "passed_2pct": bool(passed),
                "mp_digs_k3_7": [round(mp_digs[k], 2) for k in range(3, 8)],
                "f64_peak_k": int(k_peak),
                "f64_peak_dig": round(f64_digs[k_peak], 2),
                "f64_post_floor_dig_per_rung": round(f64_deg_rung, 3) if f64_deg_rung is not None else None,
            })
    return results


def verify_tanh_family():
    """Family B: tanh(x) with A_tanh(y) = 2y / (1 + y^2) (beta=2, |A|=4, alpha_amp=1)."""
    mp.mp.dps = 80
    # tanh(u)/u = sum_{j>=0} c_j z^j where z = u^2
    # Compute Taylor coefficients of tanh(u)/u exactly via mp.taylor
    t_all = mp.taylor(mp.tanh, 0, 21)
    tay_z = [t_all[2 * j + 1] for j in range(10)]

    # Pre-registered cores: (d, m) in z = u^2 times u -> local order q = 2*(d + m) + 3
    cores = [
        ("[0/1] in x^2", 0, 1, 5, 4 * math.log10(2) / 4.0),
        ("[1/1] in x^2", 1, 1, 7, 6 * math.log10(2) / 4.0),
        ("[1/2] in x^2", 1, 2, 9, 8 * math.log10(2) / 4.0),
    ]
    domains = [("narrow (0, 2]", mp.mpf(2)), ("wide (0, 8]", mp.mpf(8))]
    amp_ops = 4
    results = []

    for dom_name, R in domains:
        xs_mp = [R * mp.mpf(i) / 80 for i in range(1, 81)]
        refs_mp = [mp.tanh(x) for x in xs_mp]
        xs_f64 = np.linspace(0.0, float(R), 4001, dtype=np.float64)[1:]
        refs_f64 = np.tanh(xs_f64)

        for cname, d, m, q, pred_s_op in cores:
            p_c, q_c = mp.pade(tay_z, d, m)
            p_f64 = [float(c) for c in p_c]
            q_f64 = [float(c) for c in q_c]

            mp_digs = {}
            f64_digs = {}
            for k in range(2, 13):
                if k <= 8:
                    scale = mp.mpf(2) ** k
                    max_e = mp.mpf(0)
                    for x, ref in zip(xs_mp, refs_mp):
                        u = x / scale
                        z = u * u
                        y = u * eval_poly_mp(p_c, z) / eval_poly_mp(q_c, z)
                        for _ in range(k):
                            y = (2 * y) / (1 + y * y)
                        max_e = max(max_e, abs(y - ref) / ref)
                    mp_digs[k] = float(-mp.log10(max(max_e, mp.mpf("1e-75"))))

                u64 = xs_f64 / float(2 ** k)
                z64 = u64 * u64
                y64 = u64 * eval_poly_f64(p_f64, z64) / eval_poly_f64(q_f64, z64)
                for _ in range(k):
                    y64 = (2.0 * y64) / (1.0 + y64 * y64)
                e64 = float(np.max(np.abs(y64 - refs_f64) / refs_f64))
                f64_digs[k] = float(-math.log10(max(e64, 1e-18)))

            ks_fit = np.array([3, 4, 5, 6, 7], dtype=float)
            digs_fit = np.array([mp_digs[int(k)] for k in ks_fit], dtype=float)
            slope_rung, _ = np.polyfit(ks_fit, digs_fit, 1)
            slope_op = slope_rung / amp_ops
            pred_fit = slope_rung * ks_fit + np.mean(digs_fit - slope_rung * ks_fit)
            ss_res = float(np.sum((digs_fit - pred_fit) ** 2))
            ss_tot = float(np.sum((digs_fit - np.mean(digs_fit)) ** 2))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
            rel_err_pct = 100.0 * (slope_op - pred_s_op) / pred_s_op
            passed = (abs(rel_err_pct) <= 2.0) and (r2 >= 0.9999)

            k_peak = max(range(2, 13), key=lambda kk: f64_digs[kk])
            post_ks = [kk for kk in range(max(k_peak + 1, 6), 13)]
            f64_deg_rung = None
            if len(post_ks) >= 3:
                f64_deg_rung = float(np.polyfit(np.array(post_ks, float), np.array([f64_digs[kk] for kk in post_ks], float), 1)[0])

            results.append({
                "family": "tanh",
                "domain": dom_name,
                "core": cname,
                "q": q,
                "pred_s_op": round(pred_s_op, 5),
                "emp_s_op": round(float(slope_op), 5),
                "rel_err_pct": round(float(rel_err_pct), 3),
                "r2": round(float(r2), 6),
                "passed_2pct": bool(passed),
                "mp_digs_k3_7": [round(mp_digs[k], 2) for k in range(3, 8)],
                "f64_peak_k": int(k_peak),
                "f64_peak_dig": round(f64_digs[k_peak], 2),
                "f64_post_floor_dig_per_rung": round(f64_deg_rung, 3) if f64_deg_rung is not None else None,
            })
    return results


def main():
    res_cos = verify_cos_family()
    res_tanh = verify_tanh_family()
    all_res = res_cos + res_tanh

    print(f"{'Fam':<5} | {'Domain':<16} | {'Core':<13} | {'q':>2} | {'Pred s':>8} | {'Emp s':>8} | {'Err%':>7} | {'R^2':>8} | {'Pass':>4} | {'f64 pk(k)':>10} | {'f64 deg/r':>9}")
    print("-" * 116)
    for r in all_res:
        deg_s = f"{r['f64_post_floor_dig_per_rung']:+.3f}" if r["f64_post_floor_dig_per_rung"] is not None else "   N/A"
        print(
            f"{r['family']:<5} | {r['domain']:<16} | {r['core']:<13} | {r['q']:>2} | "
            f"{r['pred_s_op']:8.5f} | {r['emp_s_op']:8.5f} | {r['rel_err_pct']:+6.3f}% | "
            f"{r['r2']:8.6f} | {'PASS' if r['passed_2pct'] else 'FAIL':>4} | "
            f"{r['f64_peak_dig']:5.2f} (k={r['f64_peak_k']}) | {deg_s:>9}"
        )

    out_p = REPO_ROOT / "figs" / "confirm_200_209" / "H4_APRIORI_COS_TANH.json"
    out_p.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
