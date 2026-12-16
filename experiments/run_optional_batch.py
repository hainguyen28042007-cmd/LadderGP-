"""Resumable optional validation batch with incremental backups:

Phase 1 (`width`): exp2 domain-width sweep across (0, 2], (0, 4], (0, 16]
  (combined with existing N=10 results for (0, 1] and (0, 8]) to test
  Criterion #4 monotonic / sign-flip trend.
Phase 2 (`kpos`): diagnostics on `tanh`, `log1p`, `bessel`, `airy`, `cos_wide`
  into separate `*_zk_diag_300s_{seeds}s` folders (preserving original main runs)
  to extract `front_structures` (`k > 0` usage rate) and Taylor-Model pole audits
  for Criterion #6.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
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

from laddergp.targets import HIGH_ACC_CMIN
from experiments.analyze_10seeds import _cliffs_delta, _cliffs_delta_ci, _fmt_p, holm_bonferroni
from experiments.certify_programs import certify_program

PYTHON = sys.executable
RESULTS_DIR = REPO_ROOT / "results"
BACKUP_DIR = REPO_ROOT / "backups" / "optional_batch"

WIDTH_SWEEP = [
    ("exp2", "(0, 1]", "300s_10s"),
    ("exp2_w2", "(0, 2]", None),
    ("exp2_w4", "(0, 4]", None),
    ("exp2_wide", "(0, 8]", "300s_10s"),
    ("exp2_w16", "(0, 16]", None),
]
KPOS_TARGETS = ["tanh", "log1p", "bessel", "airy", "cos_wide"]


def _copy_if_exists(src: Path, dst: Path):
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copy2(src, dst)


def backup_pre_run():
    """Snapshot verified reports, PDF, and target config before launching batch."""
    snap = BACKUP_DIR / "pre_run_snapshot"
    files = [
        REPO_ROOT / "CHANGELOG.md",
        REPO_ROOT / "proposed" / "laddergp" / "targets.py",
        RESULTS_DIR / "MASTER_SUMMARY.md",
        RESULTS_DIR / "LadderGP_Master_Summary_GECCO2027.pdf",
        RESULTS_DIR / "AUDIT_POLES_AND_DD.md",
        RESULTS_DIR / "SUMMARY_EXP2_DD_CURVE.md",
        RESULTS_DIR / "exp2_dd_time_curve.png",
        RESULTS_DIR / "README.md",
    ]
    for src in files:
        rel = src.relative_to(REPO_ROOT)
        _copy_if_exists(src, snap / rel)
    print(f"[BACKUP] Pre-run snapshot synced to {snap}", flush=True)


def _backup_run_dir(folder_name: str):
    _copy_if_exists(RESULTS_DIR / folder_name, BACKUP_DIR / "results" / folder_name)


def _run_search(target: str, mode_flags, outdir: Path, seeds: int, budget: int, workers: int,
                K: int = 4, LA: int = 3, cmax: int = 16):
    marker = outdir / "combined" / f"{target}_{seeds}seeds_front.json"
    if marker.exists():
        print(f"[SKIP] {outdir.name} already completed.", flush=True)
        return
    cmd = [
        PYTHON, "-m", "laddergp", "search",
        "--target", target,
        *mode_flags,
        "--workers", str(workers),
        "--budget", str(budget),
        "--seeds", str(seeds),
        "--seed", "0",
        "--K", str(K),
        "--LA", str(LA),
        "--cmax", str(cmax),
        "--outdir", str(outdir),
        "--plot-seeds",
        "--resume",
    ]
    print(f"[RUN] {' '.join(cmd)}", flush=True)
    t0 = time.time()
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
    print(f"[DONE] {outdir.name} in {(time.time() - t0) / 60:.1f} min", flush=True)
    _backup_run_dir(outdir.name)


def _load_seed_hvs(folder: Path, target: str, limit: int = 10):
    hvs = []
    hi_tot = hi_kpos = 0
    cmin = HIGH_ACC_CMIN.get(target, 7)
    sdir = folder / "seed_fronts"
    if not sdir.exists():
        return hvs, 0, 0
    for jf in sorted(sdir.glob(f"{target}_seed_*_front.json"))[:limit]:
        d = json.loads(jf.read_text(encoding="utf-8"))
        hvs.append(float(d.get("hypervolume_high", d.get("hypervolume", 0.0))))
        for row in d.get("front_structures", []):
            if int(row["ops"]) >= cmin:
                hi_tot += 1
                if int(row.get("k", 0)) > 0:
                    hi_kpos += 1
    return hvs, hi_kpos, hi_tot


def summarize_width_sweep(seeds: int, budget: int):
    dyn_suffix = f"{budget}s_{seeds}s"
    rows = []
    p_vals = []
    for tgt, width_lbl, fixed_suffix in WIDTH_SWEEP:
        sfx = fixed_suffix or dyn_suffix
        zk_dir = RESULTS_DIR / f"{tgt}_zk_{sfx}"
        na_dir = RESULTS_DIR / f"{tgt}_noamp_{sfx}"
        z_hvs, kpos, ktot = _load_seed_hvs(zk_dir, tgt, limit=10 if fixed_suffix else seeds)
        n_hvs, _, _ = _load_seed_hvs(na_dir, tgt, limit=10 if fixed_suffix else seeds)
        if not (z_hvs and n_hvs):
            rows.append((tgt, width_lbl, None))
            p_vals.append(None)
            continue
        p_raw = float(mannwhitneyu(z_hvs, n_hvs, alternative="two-sided").pvalue)
        delta = _cliffs_delta(z_hvs, n_hvs)
        ci_lo, ci_hi = _cliffs_delta_ci(z_hvs, n_hvs)
        rows.append((tgt, width_lbl, {
            "n_z": len(z_hvs), "n_n": len(n_hvs),
            "z_med": float(np.median(z_hvs)),
            "z_q25": float(np.percentile(z_hvs, 25)),
            "z_q75": float(np.percentile(z_hvs, 75)),
            "n_med": float(np.median(n_hvs)),
            "n_q25": float(np.percentile(n_hvs, 25)),
            "n_q75": float(np.percentile(n_hvs, 75)),
            "p_raw": p_raw, "delta": delta, "ci_lo": ci_lo, "ci_hi": ci_hi,
            "kpos": kpos, "ktot": ktot,
        }))
        p_vals.append(p_raw)

    p_holm = holm_bonferroni(p_vals)
    lines = [
        "# Quét độ rộng miền `exp2`: `(0, 1] -> (0, 16]` (Tiêu chí #4)",
        "",
        "| Target | Miền | N (`zk/no`) | `evolved` `HV(7..16)` Med (IQR) | `FlatGP` `HV(7..16)` Med (IQR) | `ΔHV` | `p_raw` | `p_Holm` | Cliff's $\\delta$ [95% CI] | `k>0` (`c>=7`) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (tgt, width_lbl, st), ph in zip(rows, p_holm):
        if st is None:
            lines.append(f"| `{tgt}` | `{width_lbl}` | - | *Chưa chạy* | *Chưa chạy* | - | - | - | - | - |")
            continue
        k_str = f"`{st['kpos']}/{st['ktot']}` (`{100 * st['kpos'] / st['ktot']:.1f}%`)" if st["ktot"] else "-"
        lines.append(
            f"| `{tgt}` | `{width_lbl}` | `{st['n_z']}/{st['n_n']}` "
            f"| **{st['z_med']:.2f}** ({st['z_q25']:.2f}–{st['z_q75']:.2f}) "
            f"| {st['n_med']:.2f} ({st['n_q25']:.2f}–{st['n_q75']:.2f}) "
            f"| **{st['z_med'] - st['n_med']:+.2f}** | {_fmt_p(st['p_raw'])} | {_fmt_p(ph)} "
            f"| `{st['delta']:+.3f}` [{st['ci_lo']:+.2f}, {st['ci_hi']:+.2f}] | {k_str} |"
        )
    out_md = RESULTS_DIR / "SUMMARY_EXP2_WIDTH_SWEEP.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _copy_if_exists(out_md, BACKUP_DIR / "results" / out_md.name)
    print(f"[REPORT] Updated {out_md}", flush=True)


def _pole_worker(item):
    folder_name, jf_str, idx = item
    jf = Path(jf_str)
    d = json.loads(jf.read_text(encoding="utf-8"))
    bp = d["best_program"]
    res = certify_program(
        d["target"], bp["core_code"], bp.get("amp_code"), bp.get("betas"),
        theta=bp.get("theta"), theta_lo=bp.get("theta_lo"), betas_lo=bp.get("betas_lo"),
        dps=60, n_iv=48, max_boxes=160, n_ulp=201, rel_tol=0.05,
    )
    res["folder"] = folder_name
    res["target"] = d["target"]
    return idx, res


def summarize_kpos_diagnostics(seeds: int, budget: int, workers: int):
    lines = [
        f"# Chẩn đoán `k > 0` & kiểm tra cực điểm trên 5 hàm còn lại (`zk_diag_{budget}s_{seeds}s`)",
        "",
        "| Target | N | Điểm front `c>=cmin` dùng `k>0` | Toàn front `k>0` | `best_program` `k>0` | Không cực điểm (`IV`) | `POLE/FAIL` | Cận `IV` / mẫu (`digits`) |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    jobs = []
    by_tgt_k = {}
    for tgt in KPOS_TARGETS:
        folder = RESULTS_DIR / f"{tgt}_zk_diag_{budget}s_{seeds}s"
        sdir = folder / "seed_fronts"
        if not sdir.exists():
            continue
        cmin = HIGH_ACC_CMIN.get(tgt, 7)
        hi_tot = hi_k = all_tot = all_k = bp_tot = bp_k = 0
        files = sorted(sdir.glob(f"{tgt}_seed_*_front.json"))[:seeds]
        for jf in files:
            d = json.loads(jf.read_text(encoding="utf-8"))
            for row in d.get("front_structures", []):
                all_tot += 1
                if int(row.get("k", 0)) > 0:
                    all_k += 1
                if int(row["ops"]) >= cmin:
                    hi_tot += 1
                    if int(row.get("k", 0)) > 0:
                        hi_k += 1
            bp = d.get("best_program")
            if bp is not None:
                bp_tot += 1
                if int(bp.get("k", 0)) > 0:
                    bp_k += 1
                jobs.append((folder.name, str(jf), len(jobs)))
        by_tgt_k[tgt] = (len(files), hi_k, hi_tot, all_k, all_tot, bp_k, bp_tot)

    res_list = [None] * len(jobs)
    if jobs:
        with ProcessPoolExecutor(max_workers=min(workers, 2)) as ex:
            for idx, r in ex.map(_pole_worker, jobs):
                res_list[idx] = r
    by_tgt_iv = {}
    for r in res_list:
        by_tgt_iv.setdefault(r["target"], []).append(r)

    for tgt in KPOS_TARGETS:
        if tgt not in by_tgt_k:
            lines.append(f"| `{tgt}` | 0 | - | - | - | - | - | *Chưa chạy* |")
            continue
        n_files, hi_k, hi_tot, all_k, all_tot, bp_k, bp_tot = by_tgt_k[tgt]
        ivs = by_tgt_iv.get(tgt, [])
        checked_iv = [r for r in ivs if r["iv_pole_free"] is not None]
        ok_iv = sum(1 for r in checked_iv if r["iv_pole_free"])
        fail_iv = sum(1 for r in checked_iv if not r["iv_pole_free"])
        if checked_iv:
            pf_s = f"`{ok_iv}/{len(checked_iv)}`"
            fail_s = f"`{fail_iv}/{len(checked_iv)}`"
            ok_digs = [r["iv_bound_digits"] for r in checked_iv if r["iv_pole_free"] and r["iv_bound_digits"] is not None]
            dig_s = f"IV `{min(ok_digs):.2f}–{max(ok_digs):.2f}`" if ok_digs else "`POLE/FAIL`"
        else:
            pf_s = "N/A (`sqrt`/bậc cao)"
            fail_s = "-"
            samp_digs = [r["real_sampled_digits"] for r in ivs]
            dig_s = f"Mẫu `{min(samp_digs):.2f}–{max(samp_digs):.2f}`" if samp_digs else "-"
        lines.append(
            f"| `{tgt}` | `{n_files}` "
            f"| `{hi_k}/{hi_tot}` (`{100 * hi_k / max(1, hi_tot):.1f}%`) "
            f"| `{all_k}/{all_tot}` (`{100 * all_k / max(1, all_tot):.1f}%`) "
            f"| `{bp_k}/{bp_tot}` | {pf_s} | {fail_s} | {dig_s} |"
        )
    out_md = RESULTS_DIR / "SUMMARY_KPOS_DIAGNOSTICS.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _copy_if_exists(out_md, BACKUP_DIR / "results" / out_md.name)
    print(f"[REPORT] Updated {out_md}", flush=True)


def run_width_phase(seeds: int, budget: int, workers: int):
    for tgt in ("exp2_w2", "exp2_w4", "exp2_w16"):
        for tag, mode_flags in (("zk", ["--mode", "zero-knowledge"]), ("noamp", ["--no-amp"])):
            outdir = RESULTS_DIR / f"{tgt}_{tag}_{budget}s_{seeds}s"
            _run_search(tgt, mode_flags, outdir, seeds=seeds, budget=budget, workers=workers)
            summarize_width_sweep(seeds, budget)


def run_kpos_phase(seeds: int, budget: int, workers: int):
    for tgt in KPOS_TARGETS:
        outdir = RESULTS_DIR / f"{tgt}_zk_diag_{budget}s_{seeds}s"
        _run_search(tgt, ["--mode", "zero-knowledge"], outdir, seeds=seeds, budget=budget, workers=workers)
        summarize_kpos_diagnostics(seeds, budget, workers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["width", "kpos", "all", "report-only"], default="all")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--budget", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--backup-only", action="store_true", help="only create pre-run safety snapshot and exit")
    a = ap.parse_args()

    backup_pre_run()
    if a.backup_only:
        return
    if a.phase in ("width", "all"):
        run_width_phase(a.seeds, a.budget, a.workers)
    if a.phase in ("kpos", "all"):
        run_kpos_phase(a.seeds, a.budget, a.workers)
    if a.phase == "report-only":
        summarize_width_sweep(a.seeds, a.budget)
        summarize_kpos_diagnostics(a.seeds, a.budget, a.workers)
    print("[ALL DONE] Optional batch completed.", flush=True)


if __name__ == "__main__":
    main()
