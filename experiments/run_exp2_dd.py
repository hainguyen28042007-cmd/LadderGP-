"""Run extended-precision (106-bit double-double) exp2 comparison testing H3 beyond 10 ops.

Compares LadderGP-evolved (K=6) vs FlatGP (no-amp) on exp2 (0, 1] under identical fast-LM settings
(`--no-lawson` float64 screening + 106-bit `dd_polish` below 1e-10, `--precision dd`), evaluating
unseen 100,001-point accuracy in double-double alongside Paper (2..10 ops) and Table 1 ladder refits (7..14 ops).
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from laddergp.benchmarks import discrete_hv_from_points, exp2_refit, paper_front
from experiments.analyze_10seeds import _cliffs_delta, _cliffs_delta_ci, _fmt_p

PYTHON = sys.executable
RESULTS_DIR = REPO_ROOT / "results"


def _compute_refit_curve(k_max: int = 7):
    pts = []
    for k in range(k_max + 1):
        res = exp2_refit(k, verbose=False)
        pts.append((7 + k, float(res["refit"])))
    return pts


def summarize_dd(seeds: int = 5, budget: int = 300, cmax: int = 16):
    zk_dir = RESULTS_DIR / f"exp2_zk_dd_{budget}s_{seeds}s"
    na_dir = RESULTS_DIR / f"exp2_noamp_dd_{budget}s_{seeds}s"
    zk_comb = zk_dir / "combined" / f"exp2_{seeds}seeds_front.json"
    na_comb = na_dir / "combined" / f"exp2_{seeds}seeds_front.json"

    zk_data = json.loads(zk_comb.read_text(encoding="utf-8")) if zk_comb.exists() else None
    na_data = json.loads(na_comb.read_text(encoding="utf-8")) if na_comb.exists() else None

    # Also compute HV(11..cmax) specifically targeting post-10-op region (H3)!
    def _post10_hvs(dir_path: Path):
        vals = []
        for s in range(seeds):
            sf = dir_path / "seed_fronts" / f"exp2_seed_{s:03d}_front.json"
            if not sf.exists():
                continue
            d = json.loads(sf.read_text(encoding="utf-8"))
            pts = [(int(c), float(e)) for c, e in d["archive"]]
            vals.append(discrete_hv_from_points(pts, cmax, cmin=11))
        return vals

    zk_7_16 = zk_data["hypervolumes_high"] if zk_data else []
    na_7_16 = na_data["hypervolumes_high"] if na_data else []
    zk_11_16 = _post10_hvs(zk_dir) if zk_data else []
    na_11_16 = _post10_hvs(na_dir) if na_data else []

    ref_paper = paper_front("exp2", n_test=100_001, unseen=True)
    # Reference Table 1 mpmath ladder refits (7..14 ops, k=0..7)
    refit_pts = _compute_refit_curve(7)

    def _row_stats(name, x, y):
        if not x or not y:
            return f"| {name} | - | - | - | - | - |"
        p = float(mannwhitneyu(x, y, alternative="two-sided").pvalue)
        delta = _cliffs_delta(x, y)
        lo, hi = _cliffs_delta_ci(x, y)
        xm = f"**{np.median(x):.2f}** ({np.percentile(x,25):.2f}–{np.percentile(x,75):.2f})"
        ym = f"**{np.median(y):.2f}** ({np.percentile(y,25):.2f}–{np.percentile(y,75):.2f})"
        return f"| {name} | {xm} | {ym} | {_fmt_p(p)} | {delta:+.3f} [{lo:+.2f}, {hi:+.2f}] | {np.median(x)-np.median(y):+.2f} |"

    lines = [
        f"# Thực nghiệm Ưu tiên 1 (H3): `exp2` Độ chính xác mở rộng `106-bit double-double` ({seeds} seeds, {budget}s, K=6, cmax={cmax})",
        "",
        "> **Thiết kế:** Cả `LadderGP-evolved` (`K=6, LA=3`) và `FlatGP (no-amp)` (`K=0`) chạy cùng chế độ `--no-lawson --precision dd`: "
        "tìm cấu trúc nhanh bằng Jacobian giải tích + LM, và mọi ứng viên đạt `< 1e-10` được tinh chỉnh bằng **`dd_polish` (`double-double` 106-bit, tối đa ~31 digits)** "
        "cũng như đánh giá trên `unseen_test(100_001)` trong `double-double` (không bị trần `float64 ~1e-16`).",
        "",
        "## 1. So sánh Hypervolume trên cả cửa sổ `7..16` & vùng sau 10 phép toán `11..16`",
        "",
        "| Cửa sổ đánh giá | `LadderGP-evolved` (dd) | `FlatGP (no-amp)` (dd) | Mann-Whitney `p` | Cliff's $\\delta$ [95% CI] | Chênh lệch (`evolved - FlatGP`) |",
        "|---|---:|---:|---:|---:|---:|",
        _row_stats("`HV(7..16)`", zk_7_16, na_7_16),
        _row_stats("`HV(11..16)` *(vùng H3 > 10 ops)*", zk_11_16, na_11_16),
        "",
        "## 2. Combined Pareto Front (`digits = -log10(E_U)` trong 106-bit `double-double`)",
        "",
        "| Ops | `LadderGP-evolved` (dd) | `FlatGP (no-amp)` (dd) | `evolved - FlatGP` (dig) | `exp2_refit` (mp60) | Paper `f` (f64 ref) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]

    zf = dict(zk_data["front"]) if zk_data else {}
    nf = dict(na_data["front"]) if na_data else {}
    rf = dict(refit_pts)
    pf = dict(ref_paper)
    for c in range(1, cmax + 1):
        ze, ne, re, pe = zf.get(c), nf.get(c), rf.get(c), pf.get(c)
        if ze is None and ne is None and re is None and pe is None:
            continue
        zd = -math.log10(ze) if (ze and ze > 0) else None
        nd = -math.log10(ne) if (ne and ne > 0) else None
        rd = -math.log10(re) if (re and re > 0) else None
        pd = -math.log10(pe) if (pe and pe > 0) else None
        z_s = f"{ze:.2e} ({zd:.2f})" if zd is not None else "-"
        n_s = f"{ne:.2e} ({nd:.2f})" if nd is not None else "-"
        d_s = f"{zd - nd:+.2f}" if (zd is not None and nd is not None) else "-"
        r_s = f"{re:.2e} ({rd:.2f})" if rd is not None else "-"
        p_s = f"{pe:.2e} ({pd:.2f})" if pd is not None else "-"
        lines.append(f"| {c} | {z_s} | {n_s} | {d_s} | {r_s} | {p_s} |")

    # Diagnostic k>0 stats from seed JSONs
    for label, dpath in [("LadderGP-evolved (dd)", zk_dir), ("FlatGP (no-amp, dd)", na_dir)]:
        kpos, tot = 0, 0
        for s in range(seeds):
            sf = dpath / "seed_fronts" / f"exp2_seed_{s:03d}_front.json"
            if sf.exists():
                fs = json.loads(sf.read_text(encoding="utf-8")).get("front_structures", [])
                hi_fs = [r for r in fs if r["ops"] >= 11]
                tot += len(hi_fs)
                kpos += sum(1 for r in hi_fs if r.get("k", 0) > 0)
        lines.append("")
        lines.append(f"- **`{label}` (`ops >= 11`):** `{kpos}/{tot}` điểm front dùng `k > 0`.")

    out_md = RESULTS_DIR / "SUMMARY_EXP2_DD.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved extended-precision summary to {out_md}", flush=True)

    # Save comparison plot
    if zk_data and na_data:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(7.6, 4.8))
        zx = [c for c, _ in zk_data["front"]]
        zy = [-math.log10(e) for _, e in zk_data["front"] if e > 0]
        nx = [c for c, _ in na_data["front"]]
        ny = [-math.log10(e) for _, e in na_data["front"] if e > 0]
        rx = [c for c, _ in refit_pts]
        ry = [-math.log10(e) for _, e in refit_pts if e > 0]
        px = [c for c, _ in ref_paper]
        py = [-math.log10(e) for _, e in ref_paper if e > 0]
        plt.axhline(15.95, color="#94a3b8", linestyle=":", linewidth=1.2, label="float64 floor (~16 digits)")
        plt.plot(rx, ry, "g^--", linewidth=1.5, markersize=5, label="Table 1 g(x)^(2^k) refit (mp60)")
        plt.plot(px, py, "k^:", linewidth=1.4, markersize=5, label="AutoNumerics-Zero (published <=10 ops)")
        plt.plot(zx, zy, "ro-", linewidth=2.0, markersize=5, label="LadderGP-evolved (106-bit dd, 5s)")
        plt.plot(nx, ny, "bx--", linewidth=1.8, markersize=5, label="FlatGP no-amp (106-bit dd, 5s)")
        plt.title("exp2 on (0, 1]: Extended-Precision 106-bit double-double (Testing H3 > 10 ops)")
        plt.xlabel("number of operations")
        plt.ylabel("accuracy (-log10 max rel error)")
        plt.grid(True, linestyle="--", alpha=0.35)
        plt.legend(fontsize=7.5, loc="best")
        plt.tight_layout()
        plot_path = RESULTS_DIR / "exp2_dd_comparison.png"
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"Saved plot to {plot_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--budget", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cmax", type=int, default=16)
    a = ap.parse_args()

    runs = [
        ("zk", ["--mode", "zero-knowledge", "--K", "6"]),
        ("noamp", ["--no-amp", "--K", "0"]),
    ]
    for tag, mode_flags in runs:
        outdir = RESULTS_DIR / f"exp2_{tag}_dd_{a.budget}s_{a.seeds}s"
        marker = outdir / "combined" / f"exp2_{a.seeds}seeds_front.json"
        if marker.exists():
            print(f"[SKIP] {outdir.name}", flush=True)
            continue
        cmd = [
            PYTHON, "-m", "laddergp", "search",
            "--target", "exp2",
            *mode_flags,
            "--no-lawson",
            "--precision", "dd",
            "--workers", str(a.workers),
            "--budget", str(a.budget),
            "--seeds", str(a.seeds),
            "--seed", "0",
            "--LA", "3",
            "--cmax", str(a.cmax),
            "--outdir", str(outdir),
            "--plot-seeds",
            "--resume",
        ]
        print(f"[RUN] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)

    summarize_dd(seeds=a.seeds, budget=a.budget, cmax=a.cmax)


if __name__ == "__main__":
    main()
