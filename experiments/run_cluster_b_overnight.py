"""Sequential overnight runner for remaining Cluster B + quick diagnostics & cos double-double.

Phases (run sequentially on --workers 8 to preserve exact wall-clock budget fairness):
  1. `diag`: Aggregate k>0 front usage across all 9 main 10-seed 300s runs & certify main-run champions.
  2. `exp2_dd_curve`: exp2 106-bit dd (`--K 7 --no-lawson --precision dd`, 1200s x 5 seeds)
     recording unseen HV snapshots at [60, 150, 300, 600, 900, 1200]s for evolved vs FlatGP.
  3. `cos_dd`: cos 106-bit dd (`--K 6 --no-lawson --precision dd`, 300s x 5 seeds) testing
     whether amplifier breaks away beyond float64 on a second benchmark target.
"""
import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from laddergp.benchmarks import discrete_hv_from_points, exp2_refit, paper_front
from laddergp.targets import HIGH_ACC_CMIN
from experiments.analyze_10seeds import _cliffs_delta, _cliffs_delta_ci, _fmt_p
from experiments.certify_programs import _certify_front_json

PYTHON = sys.executable
RESULTS_DIR = REPO_ROOT / "results"
BACKUP_DIR = REPO_ROOT / "backups" / "cluster_b"


def _backup_dir(src: Path, name: str):
    if src.exists():
        dst = BACKUP_DIR / name
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst, dirs_exist_ok=True)


def _backup_file(src: Path):
    if src.exists():
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, BACKUP_DIR / src.name)


def run_diagnostics():
    """Summarize N=10 k>0 front usage (where front_structures is logged) & certify top champions."""
    diag_runs = [
        ("exp2_abl_nolawson_300s_10s", "exp2", "exp2 (no-lawson, N=10)"),
        ("exp2_abl_nofp_300s_10s", "exp2", "exp2 (no-fp, N=10)"),
        ("exp2_abl_norace_300s_10s", "exp2", "exp2 (no-race, N=10)"),
        ("exp2_abl_nopullback_300s_10s", "exp2", "exp2 (no-pb, N=10)"),
        ("cos_abl_nolawson_300s_10s", "cos", "cos (no-lawson, N=10)"),
        ("cos_abl_nofp_300s_10s", "cos", "cos (no-fp, N=10)"),
        ("cos_abl_norace_300s_10s", "cos", "cos (no-race, N=10)"),
        ("cos_abl_nopullback_300s_10s", "cos", "cos (no-pb, N=10)"),
        ("erf_abl_nolawson_300s_10s", "erf", "erf (no-lawson, N=10)"),
        ("erf_abl_nofp_300s_10s", "erf", "erf (no-fp, N=10)"),
        ("erf_abl_norace_300s_10s", "erf", "erf (no-race, N=10)"),
        ("exp2_wide_abl_nolawson_300s_10s", "exp2_wide", "exp2_wide (no-lawson, N=10)"),
        ("exp2_wide_abl_nofp_300s_10s", "exp2_wide", "exp2_wide (no-fp, N=10)"),
        ("exp2_wide_abl_norace_300s_10s", "exp2_wide", "exp2_wide (no-race, N=10)"),
        ("exp2_wide_abl_nopullback_300s_10s", "exp2_wide", "exp2_wide (no-pb, N=10)"),
        ("exp2_zk_dd_300s_5s", "exp2", "exp2 (106-bit dd, N=5)"),
    ]
    lines = [
        "# Chẩn đoán nhanh: Tỷ lệ `k > 0` trên `N=10` JSON có provenance & Chứng minh Interval các đỉnh",
        "",
        "## 1. Tỷ lệ sử dụng `k > 0` trên `10 seeds × 300s` (bộ ablation giữ nguyên K=4, LA=3 có lưu `front_structures`)",
        "",
        "| Run (`folder`) | Cửa sổ `cmin..` | Điểm front `c >= cmin` dùng `k > 0` | Toàn front dùng `k > 0` | `best_program` dùng `k > 0` |",
        "|---|---:|---:|---:|---:|",
    ]
    for folder_name, tgt, label in diag_runs:
        sdir = RESULTS_DIR / folder_name / "seed_fronts"
        cmin = HIGH_ACC_CMIN.get(tgt, 7)
        hi_tot = hi_kpos = all_tot = all_kpos = best_tot = best_kpos = 0
        for s in range(10):
            jf = sdir / f"{tgt}_seed_{s:03d}_front.json"
            if not jf.exists():
                continue
            d = json.loads(jf.read_text(encoding="utf-8"))
            for row in d.get("front_structures", []):
                all_tot += 1
                if int(row.get("k", 0)) > 0:
                    all_kpos += 1
                if int(row["ops"]) >= cmin:
                    hi_tot += 1
                    if int(row.get("k", 0)) > 0:
                        hi_kpos += 1
            bp = d.get("best_program")
            if bp is not None:
                best_tot += 1
                if int(bp.get("k", 0)) > 0:
                    best_kpos += 1
        hi_pct = f"{100 * hi_kpos / hi_tot:.1f}%" if hi_tot else "-"
        all_pct = f"{100 * all_kpos / all_tot:.1f}%" if all_tot else "-"
        best_pct = f"{100 * best_kpos / best_tot:.1f}%" if best_tot else "-"
        lines.append(
            f"| **`{label}`** | `{cmin}+` | `{hi_kpos}/{hi_tot}` (`{hi_pct}`) | `{all_kpos}/{all_tot}` (`{all_pct}`) | `{best_kpos}/{best_tot}` (`{best_pct}`) |"
        )

    lines.extend([
        "",
        "## 2. Chứng minh Taylor Model bậc 10 (`mpmath.iv`, `dps=60`) cho đỉnh tiêu biểu các run `N=10`",
        "",
        "| Chương trình (`folder / seed`) | Lỗi thực mẫu (`dig`) | Lỗi `float64` (`dig`) | Max ULP (`f64`) | Không cực điểm (`IV`) | Cận Proof IV (`digits`, số ô) |",
        "|---|---:|---:|---:|:---:|---:|",
    ])

    def _pick_best_seed(folder: Path, tgt: str):
        best_jf, best_hv = None, -1.0
        for s in range(10):
            jf = folder / "seed_fronts" / f"{tgt}_seed_{s:03d}_front.json"
            if jf.exists():
                d = json.loads(jf.read_text(encoding="utf-8"))
                hv = float(d.get("hypervolume_high", d.get("hypervolume", 0.0)))
                if d.get("best_program") and hv > best_hv:
                    best_hv = hv
                    best_jf = jf
        return best_jf

    cert_specs = [
        ("exp2_abl_nolawson_300s_10s", "exp2", "exp2 nolawson"),
        ("cos_abl_nolawson_300s_10s", "cos", "cos nolawson"),
        ("erf_abl_nolawson_300s_10s", "erf", "erf nolawson"),
        ("erf_abl_nofp_300s_10s", "erf", "erf nofp"),
        ("exp2_wide_abl_nolawson_300s_10s", "exp2_wide", "exp2_wide nolawson"),
    ]
    for folder_name, tgt, tag in cert_specs:
        jf = _pick_best_seed(RESULTS_DIR / folder_name, tgt)
        if jf is None:
            continue
        r = _certify_front_json(jf, f"{tag} ({jf.stem.split('_')[-2]})")
        iv_s = (
            f"**{r['iv_bound_err']:.3e}** (`{r['iv_bound_digits']:.2f}`, `{r['iv_boxes']}`)"
            if r["iv_pole_free"]
            else ("**POLE/FAIL**" if r["iv_pole_free"] is False else "-")
        )
        pf_s = "Có" if r["iv_pole_free"] else ("**Không (`POLE/FAIL`)**" if r["iv_pole_free"] is False else "-")
        lines.append(
            f"| {r['label']} | `{r['real_sampled_err']:.3e}` (`{r['real_sampled_digits']:.2f}`) "
            f"| `{r['f64_unseen_err']:.2e}` (`{r['f64_digits']:.2f}`) "
            f"| `{r['f64_max_ulp']:.2e} {r['ulp_unit']}` | {pf_s} | {iv_s} |"
        )
        print(f"[CERT] {r['label']} | f64={r['f64_digits']:.2f} | IV={iv_s}", flush=True)

    out_md = RESULTS_DIR / "DIAGNOSTICS_KPOS_CERTIFY.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _backup_file(out_md)
    print(f"Saved diagnostics report to {out_md}", flush=True)


def _run_search_cmd(target: str, mode_flags, budget: int, seeds: int,
                    workers: int, cmax: int, outdir: Path, snapshots=None):
    marker = outdir / "combined" / f"{target}_{seeds}seeds_front.json"
    if marker.exists():
        print(f"[SKIP] {outdir.name}", flush=True)
        return
    cmd = [
        PYTHON, "-m", "laddergp", "search",
        "--target", target,
        *mode_flags,
        "--no-lawson",
        "--precision", "dd",
        "--workers", str(workers),
        "--budget", str(budget),
        "--seeds", str(seeds),
        "--seed", "0",
        "--LA", "3",
        "--cmax", str(cmax),
        "--outdir", str(outdir),
        "--plot-seeds",
        "--resume",
    ]
    if snapshots:
        cmd.extend(["--snapshots", snapshots])
    print(f"[RUN] {' '.join(cmd)}", flush=True)
    t_s = time.time()
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
    print(f"[DONE] {outdir.name} in {(time.time() - t_s) / 60:.1f} min", flush=True)
    _backup_dir(outdir, outdir.name)


def summarize_exp2_dd_curve(seeds: int, budget: int, snap_list, cmax: int):
    zk_dir = RESULTS_DIR / f"exp2_zk_dd_{budget}s_{seeds}s"
    na_dir = RESULTS_DIR / f"exp2_noamp_dd_{budget}s_{seeds}s"

    lines = [
        f"# Thực nghiệm Cụm B: Đường cong HV theo thời gian `exp2` `106-bit dd` (`60s–{budget}s`, `K=7`, `{seeds}` seeds)",
        "",
        "> **Thiết kế:** Chạy 1 quỹ đạo liên tiếp `{budget}s × 8 workers` cho `LadderGP-evolved (dd, K=7)` và `FlatGP (no-amp, dd, K=0)` với `--no-lawson --precision dd`, snapshot bất biến tại `60, 150, 300, 600, 900, 1200` giây và đánh giá trên cùng lưới `unseen_test(100_001)` (`dd`).",
        "",
        "## 1. Đường cong `HV(7..16)` & `HV(11..16)` theo ngân sách thời gian",
        "",
        "| Thời gian | `evolved` `HV(7..16)` Med (IQR) | `FlatGP` `HV(7..16)` Med (IQR) | `p_raw` (`7..16`) | Cliff's $\\delta$ (`7..16`) | `evolved` `HV(11..16)` | `FlatGP` `HV(11..16)` | Chênh (`7..16`) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    plot_t, plot_z_med, plot_z_q25, plot_z_q75 = [], [], [], []
    plot_n_med, plot_n_q25, plot_n_q75 = [], [], []
    plot_zh_med, plot_nh_med = [], []

    for ts in snap_list:
        t_key = str(ts)
        z_full, z_hi, n_full, n_hi = [], [], [], []
        for s in range(seeds):
            zf = zk_dir / "seed_fronts" / f"exp2_seed_{s:03d}_front.json"
            nf = na_dir / "seed_fronts" / f"exp2_seed_{s:03d}_front.json"
            if zf.exists():
                zd = json.loads(zf.read_text(encoding="utf-8"))
                sn = (zd.get("hv_snapshots") or {}).get(t_key)
                if sn is not None:
                    z_full.append(float(sn["hypervolume_high"]))
                    z_hi.append(discrete_hv_from_points([(c, e) for c, e in sn["front"]], cmax, cmin=11))
            if nf.exists():
                nd = json.loads(nf.read_text(encoding="utf-8"))
                sn = (nd.get("hv_snapshots") or {}).get(t_key)
                if sn is not None:
                    n_full.append(float(sn["hypervolume_high"]))
                    n_hi.append(discrete_hv_from_points([(c, e) for c, e in sn["front"]], cmax, cmin=11))
        if not (z_full and n_full):
            continue
        p = float(mannwhitneyu(z_full, n_full, alternative="two-sided").pvalue)
        d = _cliffs_delta(z_full, n_full)
        lo, hi = _cliffs_delta_ci(z_full, n_full)
        zm, z25, z75 = float(np.median(z_full)), float(np.percentile(z_full, 25)), float(np.percentile(z_full, 75))
        nm, n25, n75 = float(np.median(n_full)), float(np.percentile(n_full, 25)), float(np.percentile(n_full, 75))
        zhm, nhm = float(np.median(z_hi)), float(np.median(n_hi))
        lines.append(
            f"| `{ts}s` | **{zm:.2f}** ({z25:.2f}–{z75:.2f}) | {nm:.2f} ({n25:.2f}–{n75:.2f}) | "
            f"{_fmt_p(p)} | `{d:+.3f}` [{lo:+.2f}, {hi:+.2f}] | **{zhm:.2f}** | {nhm:.2f} | **{zm - nm:+.2f}** |"
        )
        plot_t.append(ts)
        plot_z_med.append(zm); plot_z_q25.append(z25); plot_z_q75.append(z75)
        plot_n_med.append(nm); plot_n_q25.append(n25); plot_n_q75.append(n75)
        plot_zh_med.append(zhm); plot_nh_med.append(nhm)

    # Combined final front vs exp2_refit
    zk_comb = zk_dir / "combined" / f"exp2_{seeds}seeds_front.json"
    na_comb = na_dir / "combined" / f"exp2_{seeds}seeds_front.json"
    if zk_comb.exists() and na_comb.exists():
        zf_d = dict(json.loads(zk_comb.read_text(encoding="utf-8"))["front"])
        nf_d = dict(json.loads(na_comb.read_text(encoding="utf-8"))["front"])
        rf_d = {7 + k: float(exp2_refit(k, verbose=False)["refit"]) for k in range(8)}
        lines.extend([
            "",
            f"## 2. Combined Pareto Front tại `{budget}s` (`K=7`, `106-bit dd`)",
            "",
            "| Ops | `LadderGP-evolved (1200s)` | `FlatGP (1200s)` | Chênh (`dig`) | `exp2_refit (mp60)` |",
            "|---:|---:|---:|---:|---:|",
        ])
        for c in range(7, cmax + 1):
            ze, ne, re = zf_d.get(c), nf_d.get(c), rf_d.get(c)
            if ze is None and ne is None:
                continue
            zd = -math.log10(ze) if (ze and ze > 0) else None
            nd = -math.log10(ne) if (ne and ne > 0) else None
            rd = -math.log10(re) if (re and re > 0) else None
            zs = f"`{ze:.2e}` (**{zd:.2f}**)" if zd is not None else "-"
            ns = f"`{ne:.2e}` ({nd:.2f})" if nd is not None else "-"
            ds = f"`{zd - nd:+.2f}`" if (zd is not None and nd is not None) else "-"
            rs = f"`{re:.2e}` ({rd:.2f})" if rd is not None else "-"
            lines.append(f"| `{c}` | {zs} | {ns} | {ds} | {rs} |")

    out_md = RESULTS_DIR / "SUMMARY_EXP2_DD_CURVE.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _backup_file(out_md)
    print(f"Saved curve summary to {out_md}", flush=True)

    if plot_t:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
        ax1.plot(plot_t, plot_z_med, "ro-", linewidth=2.0, label="LadderGP-evolved (dd, K=7)")
        ax1.fill_between(plot_t, plot_z_q25, plot_z_q75, color="red", alpha=0.14)
        ax1.plot(plot_t, plot_n_med, "bx--", linewidth=1.8, label="FlatGP no-amp (dd)")
        ax1.fill_between(plot_t, plot_n_q25, plot_n_q75, color="blue", alpha=0.12)
        ax1.set_title("exp2 (106-bit dd): HV(7..16) vs Wall-Clock Time")
        ax1.set_xlabel("budget time (seconds)"); ax1.set_ylabel("HV(7..16)")
        ax1.grid(True, linestyle="--", alpha=0.35); ax1.legend(fontsize=8)

        ax2.plot(plot_t, plot_zh_med, "ro-", linewidth=2.0, label="LadderGP-evolved HV(11..16)")
        ax2.plot(plot_t, plot_nh_med, "bx--", linewidth=1.8, label="FlatGP no-amp HV(11..16)")
        ax2.set_title("Post-10-op Region H3: HV(11..16) vs Time")
        ax2.set_xlabel("budget time (seconds)"); ax2.set_ylabel("HV(11..16)")
        ax2.grid(True, linestyle="--", alpha=0.35); ax2.legend(fontsize=8)
        plt.tight_layout()
        p_path = RESULTS_DIR / "exp2_dd_time_curve.png"
        plt.savefig(p_path, dpi=150)
        plt.close()
        _backup_file(p_path)
        print(f"Saved curve plot to {p_path}", flush=True)


def summarize_cos_dd(seeds: int, budget: int, cmax: int):
    zk_dir = RESULTS_DIR / f"cos_zk_dd_{budget}s_{seeds}s"
    na_dir = RESULTS_DIR / f"cos_noamp_dd_{budget}s_{seeds}s"
    zk_comb = zk_dir / "combined" / f"cos_{seeds}seeds_front.json"
    na_comb = na_dir / "combined" / f"cos_{seeds}seeds_front.json"
    if not (zk_comb.exists() and na_comb.exists()):
        return
    zk_d = json.loads(zk_comb.read_text(encoding="utf-8"))
    na_d = json.loads(na_comb.read_text(encoding="utf-8"))
    zk_7 = zk_d["hypervolumes_high"]
    na_7 = na_d["hypervolumes_high"]

    def _post10(dpath: Path):
        out = []
        for s in range(seeds):
            sf = dpath / "seed_fronts" / f"cos_seed_{s:03d}_front.json"
            if sf.exists():
                pts = [(int(c), float(e)) for c, e in json.loads(sf.read_text(encoding="utf-8"))["archive"]]
                out.append(discrete_hv_from_points(pts, cmax, cmin=11))
        return out

    zk_11, na_11 = _post10(zk_dir), _post10(na_dir)

    def _stats_row(lbl, x, y):
        p = float(mannwhitneyu(x, y, alternative="two-sided").pvalue)
        d = _cliffs_delta(x, y)
        lo, hi = _cliffs_delta_ci(x, y)
        return (
            f"| {lbl} | **{np.median(x):.2f}** ({np.percentile(x,25):.2f}–{np.percentile(x,75):.2f}) "
            f"| **{np.median(y):.2f}** ({np.percentile(y,25):.2f}–{np.percentile(y,75):.2f}) "
            f"| {_fmt_p(p)} | `{d:+.3f}` [{lo:+.2f}, {hi:+.2f}] | `{np.median(x) - np.median(y):+.2f}` |"
        )

    lines = [
        f"# Thực nghiệm Tùy chọn (H3 hàm thứ 2): `cos` `106-bit double-double` ({seeds} seeds, {budget}s, K=6, cmax={cmax})",
        "",
        "| Cửa sổ | `LadderGP-evolved (dd)` | `FlatGP (no-amp, dd)` | Mann-Whitney `p` | Cliff's $\\delta$ [95% CI] | Chênh |",
        "|---|---:|---:|---:|---:|---:|",
        _stats_row("`HV(7..16)`", zk_7, na_7),
        _stats_row("`HV(11..16)`", zk_11, na_11),
        "",
        "| Ops | `LadderGP-evolved (dd)` | `FlatGP (dd)` | Chênh (`dig`) | Paper `cos` (`f64`) |",
        "|---:|---:|---:|---:|---:|",
    ]
    zf = dict(zk_d["front"])
    nf = dict(na_d["front"])
    pf = dict(paper_front("cos", n_test=100_001, unseen=True))
    for c in range(7, cmax + 1):
        ze, ne, pe = zf.get(c), nf.get(c), pf.get(c)
        if ze is None and ne is None and pe is None:
            continue
        zd = -math.log10(ze) if (ze and ze > 0) else None
        nd = -math.log10(ne) if (ne and ne > 0) else None
        pd = -math.log10(pe) if (pe and pe > 0) else None
        zs = f"`{ze:.2e}` ({zd:.2f})" if zd is not None else "-"
        ns = f"`{ne:.2e}` ({nd:.2f})" if nd is not None else "-"
        ds = f"`{zd - nd:+.2f}`" if (zd is not None and nd is not None) else "-"
        ps = f"`{pe:.2e}` ({pd:.2f})" if pd is not None else "-"
        lines.append(f"| `{c}` | {zs} | {ns} | {ds} | {ps} |")

    out_md = RESULTS_DIR / "SUMMARY_COS_DD.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _backup_file(out_md)
    print(f"Saved cos dd summary to {out_md}", flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(7.6, 4.8))
    zx, zy = zip(*[(c, -math.log10(e)) for c, e in zk_d["front"] if e > 0])
    nx, ny = zip(*[(c, -math.log10(e)) for c, e in na_d["front"] if e > 0])
    px, py = zip(*[(c, -math.log10(e)) for c, e in sorted(pf.items()) if e > 0])
    plt.axhline(15.95, color="#94a3b8", linestyle=":", linewidth=1.2, label="float64 floor (~16 digits)")
    plt.plot(px, py, "k^:", linewidth=1.4, markersize=5, label="AutoNumerics-Zero (published)")
    plt.plot(zx, zy, "ro-", linewidth=2.0, markersize=5, label="LadderGP-evolved (106-bit dd, 5s)")
    plt.plot(nx, ny, "bx--", linewidth=1.8, markersize=5, label="FlatGP no-amp (106-bit dd, 5s)")
    plt.title("cos on [0, pi/2]: Extended-Precision 106-bit double-double (300s)")
    plt.xlabel("number of operations"); plt.ylabel("accuracy (-log10 max abs error)")
    plt.grid(True, linestyle="--", alpha=0.35); plt.legend(fontsize=8)
    plt.tight_layout()
    p_path = RESULTS_DIR / "cos_dd_comparison.png"
    plt.savefig(p_path, dpi=150)
    plt.close()
    _backup_file(p_path)
    print(f"Saved cos dd plot to {p_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["diag", "exp2_dd_curve", "cos_dd", "all"], default="all")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--budget-curve", type=int, default=1200)
    ap.add_argument("--budget-cos", type=int, default=300)
    ap.add_argument("--cmax", type=int, default=16)
    ap.add_argument("--snapshots", default="60,150,300,600,900,1200")
    a = ap.parse_args()

    snap_list = [int(v.strip()) for v in a.snapshots.split(",") if v.strip()]

    if a.phase in ("diag", "all"):
        run_diagnostics()

    if a.phase in ("exp2_dd_curve", "all"):
        _run_search_cmd(
            "exp2", ["--mode", "zero-knowledge", "--K", "7"],
            a.budget_curve, a.seeds, a.workers, a.cmax,
            RESULTS_DIR / f"exp2_zk_dd_{a.budget_curve}s_{a.seeds}s",
            snapshots=a.snapshots,
        )
        _run_search_cmd(
            "exp2", ["--no-amp", "--K", "0"],
            a.budget_curve, a.seeds, a.workers, a.cmax,
            RESULTS_DIR / f"exp2_noamp_dd_{a.budget_curve}s_{a.seeds}s",
            snapshots=a.snapshots,
        )
        summarize_exp2_dd_curve(a.seeds, a.budget_curve, snap_list, a.cmax)

    if a.phase in ("cos_dd", "all"):
        _run_search_cmd(
            "cos", ["--mode", "zero-knowledge", "--K", "6"],
            a.budget_cos, a.seeds, a.workers, a.cmax,
            RESULTS_DIR / f"cos_zk_dd_{a.budget_cos}s_{a.seeds}s",
        )
        _run_search_cmd(
            "cos", ["--no-amp", "--K", "0"],
            a.budget_cos, a.seeds, a.workers, a.cmax,
            RESULTS_DIR / f"cos_noamp_dd_{a.budget_cos}s_{a.seeds}s",
        )
        summarize_cos_dd(a.seeds, a.budget_cos, a.cmax)


if __name__ == "__main__":
    main()
