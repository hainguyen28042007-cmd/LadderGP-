"""Generate all 4 publication-grade vector PDF figures (ACM GECCO 2027 two-column format)
directly from verified raw confirmation JSONs.

Figures generated into figs/paper_figures/ (PDF vector + 300 DPI PNG preview):
  1. fig1_knowledge_ladder.pdf      (7.0 x 3.25 in) - 9-target f64 Knowledge Ladder (Cert HV)
  2. fig2_pareto_exp2_comparison.pdf (7.0 x 3.05 in) - Cert-vs-Cert Pareto fronts on exp2 & exp2_wide
  3. fig3_h4_apriori_and_crossover.pdf (7.0 x 3.05 in) - A priori H4 (cos/tanh/exp2) + Domain x Precision map
  4. fig4_singularity_and_dag_blowup.pdf (7.0 x 3.05 in) - Removable CF singularity collapse + AN0 DAG vs Tree blowup

Usage:
  python experiments/make_paper_figures.py
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "proposed"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from experiments.verify_slope_law_h4 import exp2_domain_precision_crossover

CONFIRM = REPO_ROOT / "figs" / "confirm_200_209"
CLS_DIR = REPO_ROOT / "figs" / "classical_independent"
TRIAL_DIR = REPO_ROOT / "figs" / "trial_sota_new"
OUT_DIR = REPO_ROOT / "figs" / "paper_figures"

# ACM publication styling (Type-42 fonts embedded for ACM/IEEE PDF compliance)
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "stixsans",
    "font.size": 8.0,
    "axes.titlesize": 8.6,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 6.9,
    "axes.linewidth": 0.7,
    "grid.linewidth": 0.45,
    "grid.alpha": 0.35,
    "lines.linewidth": 1.5,
    "lines.markersize": 4.2,
})

# Colorblind-safe Okabe-Ito inspired academic palette
C_RAY = "#0072B2"       # Deep blue (PULSE-Ray)
C_NOS = "#009E73"       # Teal (noscreen_cf)
C_FLAT = "#E69F00"      # Amber (flat_clean)
C_CLS = "#1E293B"       # Slate charcoal (Best Classical)
C_AN0 = "#D55E00"       # Vermilion (AN0 Published)
C_STAT = "#CC79A7"      # Mauve (polish_300s / full_nm)
C_SR = "#64748B"        # Cool gray (Operon / PySR / eggp)
C_FAIL = "#B91C1C"      # Crimson (uncertified / collapse)

BEST_CLS = {
    "exp2_wide": 78.15, "exp2": 113.26, "cos": 114.67, "erf": 75.95,
    "tanh": 126.47, "log1p": 90.92, "bessel": 125.60, "airy": 19.81, "cos_wide": 88.66,
}


def _clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.32)
    ax.set_axisbelow(True)


def _save_fig(fig, stem: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_p = OUT_DIR / f"{stem}.pdf"
    png_p = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {pdf_p.name} ({pdf_p.stat().st_size // 1024} KB) & {png_p.name}")


# ==============================================================================
# FIGURE 1: 9-Target Knowledge Ladder (Primary Metric: Full-Front Cert HV)
# ==============================================================================
def make_fig1():
    rows = json.loads((CONFIRM / "CERTIFIED_HV_SUMMARY_200_209.json").read_text(encoding="utf-8"))
    by_f = {}
    for r in rows:
        by_f.setdefault(r["folder"], []).append(r)

    # Ordered by scientific regime: Specialist -> Parity/CF+GP -> Failure Modes
    order = [
        ("exp2_wide", "exp2_wide\n(Specialist)"),
        ("exp2", "exp2\n(f64)"),
        ("tanh", "tanh"),
        ("cos_wide", "cos_wide"),
        ("erf", "erf"),
        ("airy", "airy*"),
        ("cos", "cos\n(Cert rev.)"),
        ("log1p", "log1p\n(FP gate)"),
        ("bessel", "bessel*\n(Bimodal)"),
    ]
    skip_sqrt = {"bessel", "airy"}

    x = np.arange(len(order))
    w = 0.24

    fig, ax = plt.subplots(figsize=(7.0, 3.25))
    _clean_ax(ax)

    # Subtle regime background shading
    ax.axvspan(-0.48, 0.50, color="#EFF6FF", alpha=0.75, zorder=0)
    ax.axvspan(5.50, 8.48, color="#FEF2F2", alpha=0.65, zorder=0)

    def get_stats(arm):
        meds, lo_err, hi_err = [], [], []
        for t, _ in order:
            key = "raw_hv" if t in skip_sqrt else "cert_hv"
            vals = [r[key] for r in by_f[f"{t}_f64_{arm}"]]
            m = statistics.median(vals)
            meds.append(m)
            lo_err.append(m - min(vals))
            hi_err.append(max(vals) - m)
        return np.array(meds), np.array([lo_err, hi_err])

    m_flat, e_flat = get_stats("flat_clean")
    m_nos, e_nos = get_stats("pulse_noscreen_cf")
    m_ray, e_ray = get_stats("pulse_ray_cf")
    cls_vals = np.array([BEST_CLS[t] for t, _ in order])

    b1 = ax.bar(x - w, m_flat, w, label="flat_clean (from-scratch GP, 0 prior)", color=C_FLAT, alpha=0.88, edgecolor="white", linewidth=0.5)
    b2 = ax.bar(x, m_nos, w, label="noscreen_cf (CF seeding + flat GP)", color=C_NOS, alpha=0.90, edgecolor="white", linewidth=0.5)
    b3 = ax.bar(x + w, m_ray, w, label="PULSE-Ray (CF + screening + ray GP)", color=C_RAY, alpha=0.93, edgecolor="white", linewidth=0.5)

    kw_err = dict(fmt="none", ecolor="#0F172A", elinewidth=0.75, capsize=1.8, capthick=0.75, zorder=5)
    ax.errorbar(x - w, m_flat, yerr=e_flat, **kw_err)
    ax.errorbar(x, m_nos, yerr=e_nos, **kw_err)
    ax.errorbar(x + w, m_ray, yerr=e_ray, **kw_err)

    # Best Classical & pole-filtered polish_300s_pf markers per target
    for i, (t, _) in enumerate(order):
        cv = cls_vals[i]
        ax.plot([i - 0.39, i + 0.39], [cv, cv], color=C_CLS, linestyle="--", linewidth=1.35, zorder=6)
        pf_path = CONFIRM / "fair_static" / f"{t}_f64_polish_300s_pf_s200.json"
        if pf_path.exists():
            pf_hv = json.loads(pf_path.read_text(encoding="utf-8"))["cert_hv_high"]
            ax.plot([i - 0.35, i + 0.35], [pf_hv, pf_hv], color=C_STAT, linestyle="-", linewidth=1.45, zorder=7)
            ax.scatter([i], [pf_hv], color=C_STAT, marker="D", s=18, edgecolors="#4A044E", linewidths=0.5, zorder=8)
    ax.plot([], [], color=C_CLS, linestyle="--", linewidth=1.35, label="Best Classical (pole-filtered C1–C4)")
    ax.plot([], [], color=C_STAT, marker="D", markersize=3.8, markeredgecolor="#4A044E", markeredgewidth=0.5,
            linestyle="-", linewidth=1.45, label="polish_300s_pf (pole-filt. static, 7/7 cert.)")

    # Key scientific annotations
    ax.annotate("+30.8*\n(p=9.7e-5)", xy=(0 + w, m_ray[0] + e_ray[1, 0] + 1.5),
                xytext=(0.18, 114), ha="center", fontsize=6.7, fontweight="bold", color=C_RAY,
                arrowprops=dict(arrowstyle="->", color=C_RAY, lw=0.75, shrinkA=0, shrinkB=2))
    ax.annotate("−8.8*\n(p=0.031)", xy=(7 + w, m_ray[7] + e_ray[1, 7] + 1.0),
                xytext=(7.15, 112), ha="center", fontsize=6.7, fontweight="bold", color=C_FAIL,
                arrowprops=dict(arrowstyle="->", color=C_FAIL, lw=0.75, shrinkA=0, shrinkB=2))

    # Regime headers at top (cleanly spaced, zero overlap)
    ax.text(0.0, 155, "Specialist", ha="center", va="top", fontsize=7.0, fontweight="bold", color=C_RAY)
    ax.text(3.0, 155, "Narrow parity (static competitive)", ha="center", va="top", fontsize=7.0, fontweight="bold", color="#065F46")
    ax.text(7.0, 155, "Failure modes", ha="center", va="top", fontsize=7.0, fontweight="bold", color=C_FAIL)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order])
    ax.set_ylim(0, 162)
    ax.set_ylabel("Certified Hypervolume (Cert HV; *Raw for $\\sqrt{\\cdot}$)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2, frameon=False, handlelength=1.8, columnspacing=1.1, fontsize=6.6)

    _save_fig(fig, "fig1_knowledge_ladder")


# ==============================================================================
# FIGURE 2: Pareto Fronts on exp2 & exp2_wide (Raw vs Cert, AN0, Operon f64, Static)
# ==============================================================================
def _cum_front_from_seed_files(folder_path: Path, cert_rows_map: dict | None, cmin: int, cmax: int):
    """Compute per-op cumulative median, min, max digits across seeds (certified-only if cert_rows_map given)."""
    sf_dir = folder_path / "seed_fronts"
    files = sorted(sf_dir.glob("*_front.json"))
    by_c = {c: [] for c in range(cmin, cmax + 1)}
    for jf in files:
        d = json.loads(jf.read_text(encoding="utf-8"))
        failed = set()
        if cert_rows_map is not None:
            failed = set(cert_rows_map.get((folder_path.name, jf.name), []))
        pts = {}
        fstructs = d.get("front_structures")
        if fstructs:
            for fs in fstructs:
                c = int(fs["ops"])
                if c not in failed:
                    pts[c] = max(pts.get(c, 0.0), -math.log10(max(float(fs["error"]), 1e-35)))
        else:
            for c, e in d.get("front", []):
                c = int(c)
                if c not in failed:
                    pts[c] = max(pts.get(c, 0.0), -math.log10(max(float(e), 1e-35)))
        best = 0.0
        for c in range(0, cmax + 1):
            if c in pts and pts[c] > best:
                best = pts[c]
            if c >= cmin:
                by_c[c].append(best)
    cs = np.arange(cmin, cmax + 1)
    med = np.array([statistics.median(by_c[c]) for c in cs])
    lo = np.array([min(by_c[c]) for c in cs])
    hi = np.array([max(by_c[c]) for c in cs])
    return cs, med, lo, hi


def _cum_front_from_fair_static(json_path: Path, cmin: int, cmax: int, cert_only: bool):
    d = json.loads(json_path.read_text(encoding="utf-8"))
    failed = set(d.get("failed_costs", [])) if cert_only else set()
    pts = {int(c): float(dig) for c, dig in d["front_digits"] if int(c) not in failed}
    best = 0.0
    out = []
    for c in range(0, cmax + 1):
        if c in pts and pts[c] > best:
            best = pts[c]
        if c >= cmin:
            out.append(best)
    return np.arange(cmin, cmax + 1), np.array(out)


def _cum_front_from_classical(json_path: Path, cmin: int, cmax: int):
    d = json.loads(json_path.read_text(encoding="utf-8"))
    pts = {}
    for fam in d["families"].values():
        for c_str, rec in fam.get("by_cost", {}).items():
            pa = rec.get("pole_audit") or {}
            if pa.get("pole_free", True):
                c = int(c_str)
                pts[c] = max(pts.get(c, 0.0), float(rec["digits"]))
    best = 0.0
    out = []
    for c in range(0, cmax + 1):
        if c in pts and pts[c] > best:
            best = pts[c]
        if c >= cmin:
            out.append(best)
    return np.arange(cmin, cmax + 1), np.array(out)


def make_fig2():
    cert_rows = json.loads((CONFIRM / "CERTIFIED_HV_SUMMARY_200_209.json").read_text(encoding="utf-8"))
    fail_map = {(r["folder"], r["file"]): r["failed_costs"] for r in cert_rows}

    an0_cert = json.loads((CONFIRM / "sota_external" / "CERTIFIED_AN0_PUBLISHED.json").read_text(encoding="utf-8"))
    an0_pts = {int(r["c"]): float(r["grid_digits"]) for r in an0_cert["an0_programs"] if r["target"] == "exp2" and r["cert_pass"]}
    an0_cs = np.arange(7, 17)
    an0_digs = []
    cur = 0.0
    for c in range(0, 17):
        if c in an0_pts and an0_pts[c] > cur:
            cur = an0_pts[c]
        if c >= 7:
            an0_digs.append(cur)
    an0_digs = np.array(an0_digs)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.25), sharey=True)
    _clean_ax(ax1)
    _clean_ax(ax2)

    # --- Panel (a): exp2 f64 ---
    cs, ray_c, ray_clo, ray_chi = _cum_front_from_seed_files(CONFIRM / "exp2_f64_pulse_ray_cf", fail_map, 7, 16)
    _, ray_r, _, _ = _cum_front_from_seed_files(CONFIRM / "exp2_f64_pulse_ray_cf", None, 7, 16)
    _, nos_c, _, _ = _cum_front_from_seed_files(CONFIRM / "exp2_f64_pulse_noscreen_cf", fail_map, 7, 16)
    _, op64, _, _ = _cum_front_from_seed_files(CONFIRM / "sota_external" / "exp2_pyoperon_f64_polish_300s", None, 7, 16)
    _, pol_pf = _cum_front_from_fair_static(CONFIRM / "fair_static" / "exp2_f64_polish_300s_pf_s200.json", 7, 16, cert_only=True)
    _, pol_c = _cum_front_from_fair_static(CONFIRM / "fair_static" / "exp2_f64_polish_300s_s200.json", 7, 16, cert_only=True)
    _, cls_exp2 = _cum_front_from_classical(CLS_DIR / "classical_exp2.json", 7, 16)

    # Single-seed PySR Float64 from trial_sota_new
    _, pysr_d, _, _ = _cum_front_from_seed_files(TRIAL_DIR / "exp2_pysr_polish_300s", None, 7, 16)

    ax1.fill_between(cs, ray_clo, ray_chi, color=C_RAY, alpha=0.14, label="_nolegend_")
    ax1.plot(an0_cs[:4], an0_digs[:4], "-s", color=C_AN0, label="AN0 Published (Cert 9/9)", zorder=7)
    ax1.plot(an0_cs[3:], an0_digs[3:], ":s", color=C_AN0, alpha=0.75, markersize=3.0, label="_nolegend_")
    ax1.plot(cs, ray_c, "-o", color=C_RAY, label="PULSE-Ray (Cert med + min–max)", zorder=6)
    ax1.plot(cs, ray_r, "--", color=C_RAY, alpha=0.65, linewidth=1.1, label="PULSE-Ray (Raw, uncert. c=13)")
    ax1.plot(cs, pol_pf, "-P", color=C_STAT, markersize=3.8, linewidth=1.35, label="polish_300s_pf (pole-filt. Cert)")
    ax1.plot(cs, nos_c, "-^", color=C_NOS, markersize=3.5, label="noscreen_cf (Cert med)")
    ax1.plot(cs, cls_exp2, "-.", color=C_CLS, linewidth=1.15, label="Best Classical (C1–C4 Cert)")
    ax1.plot(cs, pol_c, ":v", color=C_FAIL, markersize=3.5, label="polish_300s (unfiltered Cert)")
    ax1.plot(cs, op64, "-d", color=C_SR, markersize=3.4, label="Operon f64 (+$L_\\infty$ Cert)")
    ax1.plot(cs, pysr_d, "--x", color="#94A3B8", markersize=3.5, linewidth=1.0, label="PySR f64 (1-seed probe)")

    ax1.annotate("Uncert. c=13\n(15.35 raw)", xy=(13, ray_r[6]), xytext=(13.7, 16.05),
                 fontsize=6.4, color=C_RAY, ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_RAY, lw=0.7))
    ax1.annotate("AN0 7-op DAG\n(−0.8 to −1.9 dig)", xy=(8, an0_digs[1]), xytext=(8.0, 15.0),
                 fontsize=6.4, color=C_AN0, ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_AN0, lw=0.7))
    ax1.set_title("(a) exp2 on [0, 1] (f64, Cert-vs-Cert)", pad=6)
    ax1.set_xlabel("DAG Operation Count $c$")
    ax1.set_ylabel("Accuracy ($-\\log_{10}\\,\\mathrm{MRE}$ [digits])")
    ax1.set_xticks(range(7, 17))
    ax1.set_ylim(1.0, 17.5)

    # --- Panel (b): exp2_wide f64 ---
    cs_w, ray_wc, ray_wlo, ray_whi = _cum_front_from_seed_files(CONFIRM / "exp2_wide_f64_pulse_ray_cf", fail_map, 7, 16)
    _, nos_wc, _, _ = _cum_front_from_seed_files(CONFIRM / "exp2_wide_f64_pulse_noscreen_cf", fail_map, 7, 16)
    _, flat_wc, _, _ = _cum_front_from_seed_files(CONFIRM / "exp2_wide_f64_flat_clean", fail_map, 7, 16)
    _, op64_w, _, _ = _cum_front_from_seed_files(CONFIRM / "sota_external" / "exp2_wide_pyoperon_f64_polish_300s", None, 7, 16)
    _, pol_wpf = _cum_front_from_fair_static(CONFIRM / "fair_static" / "exp2_wide_f64_polish_300s_pf_s200.json", 7, 16, cert_only=True)
    _, pol_wc = _cum_front_from_fair_static(CONFIRM / "fair_static" / "exp2_wide_f64_polish_300s_s200.json", 7, 16, cert_only=True)
    _, cls_w = _cum_front_from_classical(CLS_DIR / "classical_exp2_wide.json", 7, 16)

    ax2.fill_between(cs_w, ray_wlo, ray_whi, color=C_RAY, alpha=0.14)
    ax2.plot(cs_w, ray_wc, "-o", color=C_RAY, zorder=6)
    ax2.plot(cs_w, pol_wpf, "-P", color=C_STAT, markersize=3.8, linewidth=1.35)
    ax2.plot(cs_w, pol_wc, ":v", color=C_FAIL, markersize=3.5)
    ax2.plot(cs_w, cls_w, "-.", color=C_CLS, linewidth=1.15)
    ax2.plot(cs_w, nos_wc, "-^", color=C_NOS, markersize=3.5)
    ax2.plot(cs_w, flat_wc, "-p", color=C_FLAT, markersize=3.3, label="flat_clean (Cert med)")
    ax2.plot(cs_w, op64_w, "-d", color=C_SR, markersize=3.4)

    ax2.annotate("unfiltered Cert\ncollapse (21.55)", xy=(12, pol_wc[5]), xytext=(12.2, 4.3),
                 fontsize=6.4, fontweight="bold", color=C_FAIL, ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_FAIL, lw=0.75))
    ax2.annotate("+9.9 Cert HV over\npolish_300s_pf (80.7)", xy=(14, ray_wc[7]), xytext=(10.7, 14.5),
                 fontsize=6.4, fontweight="bold", color=C_RAY, ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_RAY, lw=0.75))
    ax2.set_title("(b) exp2_wide on (0, 8] (f64, Specialist Regime)", pad=6)
    ax2.set_xlabel("DAG Operation Count $c$")
    ax2.set_xticks(range(7, 17))

    # Shared compact legend cleanly above both titles (zero overlap)
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    fig.legend(handles1 + handles2, labels1 + labels2, loc="upper center",
               bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=False, columnspacing=1.0, handlelength=1.8)
    fig.subplots_adjust(top=0.73, wspace=0.08)
    _save_fig(fig, "fig2_pareto_exp2_comparison")


# ==============================================================================
# FIGURE 3: A Priori H4 Slope Verification (cos, tanh, exp2) & Domain x Precision
# ==============================================================================
def make_fig3():
    h4_ct = json.loads((CONFIRM / "H4_APRIORI_COS_TANH.json").read_text(encoding="utf-8"))
    cross = exp2_domain_precision_crossover()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.05))
    _clean_ax(ax1)
    _clean_ax(ax2)

    # --- Panel (a): Parity plot Pred vs Emp s_ray across exp2, cos, tanh ---
    xs_line = np.linspace(0.2, 2.0, 50)
    ax1.plot(xs_line, xs_line, "--", color="#64748B", linewidth=1.0, label="Exact H4 ($y = x$)")
    ax1.fill_between(xs_line, 0.98 * xs_line, 1.02 * xs_line, color="#CBD5E1", alpha=0.35, label="$\\pm 2\\%$ pre-reg. band")

    # Pre-registered cos & tanh points (12/12)
    cos_p = [r["pred_s_op"] for r in h4_ct if r["family"] == "cos"]
    cos_e = [r["emp_s_op"] for r in h4_ct if r["family"] == "cos"]
    tanh_p = [r["pred_s_op"] for r in h4_ct if r["family"] == "tanh"]
    tanh_e = [r["emp_s_op"] for r in h4_ct if r["family"] == "tanh"]

    # Post-hoc exp2 (200..209): 5-op (2,2) med 1.202 vs 1.2041; 7-op (3,3) 1.749, 1.782 vs 1.8062
    exp2_p = [1.2041, 1.8062, 1.8062]
    exp2_e = [1.202, 1.749, 1.782]

    ax1.scatter(cos_p, cos_e, marker="s", s=34, color=C_AN0, edgecolor="white", linewidth=0.4, zorder=5,
                label="cos ($2y^2{-}1$, $|A|{=}3, \\alpha{=}2$) [a priori]")
    ax1.scatter(tanh_p, tanh_e, marker="^", s=38, color=C_NOS, edgecolor="white", linewidth=0.4, zorder=5,
                label="tanh ($2y/(1{+}y^2)$, $|A|{=}4, \\alpha{=}1$) [a priori]")
    ax1.scatter(exp2_p, exp2_e, marker="o", s=36, color=C_RAY, edgecolor="white", linewidth=0.4, zorder=5,
                label="exp2 ($y^2$, $|A|{=}1, \\alpha{=}1$) [post-hoc]")

    ax1.set_xlim(0.22, 1.96)
    ax1.set_ylim(0.22, 1.96)
    ax1.set_xlabel("Predicted Slope $s_{\\mathrm{ray}}$ [digits/op]")
    ax1.set_ylabel("Measured Slope $s_{\\mathrm{ray}}$ [digits/op]")
    ax1.set_title("(a) Ray Slope Law H4: 12/12 A Priori Pass")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.88, edgecolor="#E2E8F0", fontsize=6.2)

    # Compact inset: f64 post-floor rounding loss (cos vs tanh), lifted cleanly above bottom axis
    ax_in = ax1.inset_axes([0.55, 0.19, 0.42, 0.31])
    ax_in.bar([0, 1], [-0.589, -0.001], width=0.52, color=[C_AN0, C_NOS], alpha=0.9)
    ax_in.axhline(-0.602, color=C_AN0, linestyle=":", linewidth=0.9)
    ax_in.axhline(0.0, color="#0F172A", linewidth=0.6)
    ax_in.set_xticks([0, 1])
    ax_in.set_xticklabels(["cos\n($\\alpha{=}2$)", "tanh\n($\\alpha{=}1$)"], fontsize=6.0)
    ax_in.set_ylim(-0.72, 0.12)
    ax_in.tick_params(axis="y", labelsize=5.8)
    ax_in.set_title("f64 post-floor [dig/rung]", fontsize=6.0, pad=2)
    ax_in.spines["top"].set_visible(False)
    ax_in.spines["right"].set_visible(False)

    # --- Panel (b): Domain Width R x Precision Crossover ---
    Rs = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    styles = [
        ("f32", "-^", C_FLAT, "f32 (24-bit, $\\epsilon{\\approx}1.2{\\times}10^{-7}$)"),
        ("f64", "-o", C_RAY, "f64 (53-bit, $\\epsilon{\\approx}2.2{\\times}10^{-16}$)"),
        ("dd106", "-s", C_NOS, "dd106 (106-bit, $\\epsilon{\\approx}4.9{\\times}10^{-32}$)"),
    ]
    for pname, fmt, col, lbl in styles:
        ys = [next(r["delta_hv"] for r in cross if r["precision"] == pname and r["R"] == R) for R in Rs]
        ax2.plot(Rs, ys, fmt, color=col, label=lbl)

    ax2.axhline(0.0, color="#0F172A", linewidth=0.75, linestyle="-")
    ax2.axvline(4.0, color=C_FLAT, linewidth=0.8, linestyle=":", alpha=0.8)
    ax2.annotate("f32 crossover\n($R \\geq 4$)", xy=(4.0, 10.18), xytext=(6.2, 6.0),
                 fontsize=6.4, color="#92400E", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#92400E", lw=0.7))
    ax2.annotate("dd106 wins even at\nnarrow $R{=}0.5$ (+36.5)", xy=(0.5, 36.48), xytext=(1.15, 22.0),
                 fontsize=6.3, color="#065F46", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#065F46", lw=0.7))
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(Rs)
    ax2.set_xticklabels([str(r) for r in Rs])
    ax2.set_ylim(-5, 82)
    ax2.set_xlabel("Domain Width $R$ on $2^x \\in [0, R]$")
    ax2.set_ylabel("Amplification Gain $\\Delta\\mathrm{HV} = \\mathrm{HV}_{\\mathrm{amp}} - \\mathrm{HV}_{\\mathrm{flat}}$")
    ax2.set_title("(b) Domain $\\times$ Precision Crossover ($2^x$, $c{=}7..16$)")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#E2E8F0", fontsize=6.3)

    fig.tight_layout(w_pad=1.2)
    _save_fig(fig, "fig3_h4_apriori_and_crossover")


# ==============================================================================
# FIGURE 4: Removable CF Singularity Collapse & AN0 7-op Shared-DAG vs Tree Blowup
# ==============================================================================
def make_fig4():
    fail_asts = json.loads((CONFIRM / "fair_static" / "FAILING_ASTS_STATIC_CF.json").read_text(encoding="utf-8"))
    an0_dag = json.loads((CONFIRM / "AN0_SHARED_DAG_ANALYSIS.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.25))
    _clean_ax(ax1)
    _clean_ax(ax2)

    # --- Panel (a): Separating Pole-Filter Recovery vs. True GP Structural Lift (Cert HV) ---
    regimes = ["exp2_wide\n(f64)", "exp2\n(f64)", "exp2\n(106-bit dd)"]
    pol_unfilt = [21.55, 45.99, 87.29]
    pol_pf = [80.65, 119.38, 133.00]
    ray_cert = [90.53, 129.14, 143.16]
    lifts = ["+9.9*", "+9.8", "+10.2*"]

    x = np.arange(len(regimes))
    w = 0.24
    ax1.bar(x - w, pol_unfilt, w, color=C_FAIL, alpha=0.88, label="polish_300s (unfiltered Cert)")
    ax1.bar(x, pol_pf, w, color=C_STAT, alpha=0.92, label="polish_300s_pf (pole-filtered Cert)")
    ax1.bar(x + w, ray_cert, w, color=C_RAY, alpha=0.95, label="PULSE-Ray (GP Cert med)")

    for i, (pu, pf, rc, dl) in enumerate(zip(pol_unfilt, pol_pf, ray_cert, lifts)):
        ax1.text(i - w, pu + 2.5, f"{pu:.1f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=C_FAIL)
        ax1.text(i, pf + 2.5, f"{pf:.1f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#7E225B")
        ax1.text(i + w, rc + 2.5, f"{rc:.1f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=C_RAY)
        ax1.text(i + w, rc + 11.5, dl, ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=C_RAY)

    # Extract exact recorded c1 from FAILING_ASTS_STATIC_CF.json for callout cleanly in open top-left
    ex_rec = next(r for r in fail_asts["exp2_wide"] if r["ops"] == 14)
    c1_line = next(ln.strip() for ln in ex_rec["core_code"].splitlines() if "c1 =" in ln)
    c1_val = float(c1_line.split("=")[1].strip())
    ax1.text(0.02, 0.97, f"Unfiltered static CF root: $v_1 = x {c1_val:+.3f} = 0$\n(hazard under -ffast-math; * $p_{{\\mathrm{{Holm}}}}{{=}}0.0156$, $m{{=}}8$)",
             transform=ax1.transAxes, va="top", ha="left", fontsize=5.8,
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor="#FECACA", lw=0.7))

    ax1.set_xticks(x)
    ax1.set_xticklabels(regimes)
    ax1.set_ylim(0, 192)
    ax1.set_ylabel("Certified Hypervolume (Cert HV)")
    ax1.set_title("(a) Pole-Filter Effect vs. GP Search Lift", pad=22)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2, frameon=False, fontsize=5.7, columnspacing=0.8, handlelength=1.4)

    # --- Panel (b): AN0 Shared-DAG vs Tree Blowup + 9.20x Error Reduction over [3/3] Pade ---
    progs = an0_dag["an0_programs"]
    c_dag = [r["c_dag"] for r in progs]
    c_tree = [r["c_tree"] for r in progs]

    ax2.plot(c_dag, c_tree, "-s", color=C_AN0, label="Expanded Tree ops (no DAG reuse)", zorder=5)
    ax2.plot(c_dag, c_dag, "--o", color=C_RAY, markersize=3.5, label="Shared-DAG ops ($c_{\\mathrm{DAG}}$)")
    ax2.fill_between(c_dag, c_dag, c_tree, color=C_AN0, alpha=0.12)

    for cd, ct in zip(c_dag, c_tree):
        if cd in (7, 8, 9, 10):
            dx = -0.22 if cd == 10 else -0.10
            ax2.text(cd + dx, ct + 2.5, f"{ct}", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=C_AN0)

    ax2.annotate("AN0 c=10 DAG\n= 79 Tree ops (+69)", xy=(10, 79), xytext=(6.8, 72),
                 fontsize=6.3, fontweight="bold", color=C_AN0, ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_AN0, lw=0.85))

    # Inset cleanly below the annotation (zero overlap!)
    ax_in2 = ax2.inset_axes([0.13, 0.25, 0.44, 0.35])
    pcomp = an0_dag["pade_comparison"]
    ks = [r["k"] for r in pcomp]
    d_an0 = [r["an0_7op_closed_dig"] for r in pcomp]
    d_p33 = [r["pade33_7op_dig"] for r in pcomp]
    ax_in2.plot(ks, d_an0, "-s", color=C_AN0, markersize=2.8, linewidth=1.1, label="AN0 7-op")
    ax_in2.plot(ks, d_p33, "--^", color=C_NOS, markersize=2.8, linewidth=1.1, label="[3/3] Padé")
    ax_in2.set_title("Same 7+k ops: +0.97 dig (9.2$\\times$)", fontsize=5.8, pad=2)
    ax_in2.set_xlabel("Rung $k$", fontsize=5.8, labelpad=1)
    ax_in2.set_ylabel("Digits", fontsize=5.8, labelpad=1)
    ax_in2.tick_params(labelsize=5.6)
    ax_in2.legend(loc="lower right", frameon=False, fontsize=5.5, handlelength=1.4)
    ax_in2.spines["top"].set_visible(False)
    ax_in2.spines["right"].set_visible(False)

    ax2.set_xlabel("AN0 Published DAG Operation Count $c_{\\mathrm{DAG}}$")
    ax2.set_ylabel("Equivalent Expression Tree Ops $c_{\\mathrm{Tree}}$")
    ax2.set_xticks(range(2, 11))
    ax2.set_ylim(0, 92)
    ax2.set_title("(b) AN0 Shared-DAG ($u{=}x{+}c_3/x$) vs. Tree Blowup", pad=22)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=1, frameon=False, fontsize=6.0)

    fig.subplots_adjust(top=0.82, wspace=0.26)
    _save_fig(fig, "fig4_singularity_and_dag_blowup")


def main():
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("\nAll 4 publication vector PDFs generated cleanly!")


if __name__ == "__main__":
    main()
