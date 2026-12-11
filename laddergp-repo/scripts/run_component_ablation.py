"""Crash-safe, resumable Component Ablation runner with per-seed rolling backup.

Supports extending existing 5-seed (0..4) component ablations to N=10 (0..9)
without recomputing seeds 0..4:
  - Priority Phase 1 (8 runs, ~3h20m): (nolm, nolawson, norace, nopullback) on (exp2, exp2_wide)
  - Full Phase 2 (11 runs, ~4h35m): remaining (cos, erf) + nofp runs -> all 19 runs at N=10
  - Fault tolerance: runs 1 missing seed (~5 min) at a time with --resume,
    restores from or mirrors every finished seed + combined JSON immediately to
    `D:\\Prep GECCO 2027\\backup_ablation_10s\\`.

Usage:
  python scripts/run_component_ablation.py --seeds 10                 # Full priority-ordered 19 runs (~7h55m)
  python scripts/run_component_ablation.py --seeds 10 --priority-only # Focused m=8 core runs (~3h20m)
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analyze_10seeds import _cliffs_delta, _cliffs_delta_ci, _fmt_p, holm_bonferroni
from laddergp.targets import HIGH_ACC_CMIN

PYTHON = sys.executable
RESULTS_DIR = REPO_ROOT / "results"
BACKUP_DIR = WORKSPACE_ROOT / "backup_ablation_10s"

FLAGS_BY_TAG = {
    "nolm": ("Powell (no-LM)", ["--no-lm"]),
    "nolawson": ("No Lawson", ["--no-lawson"]),
    "norace": ("No Racing", ["--no-race"]),
    "nopullback": ("No Pull-back", ["--no-pullback"]),
    "nofp": ("No Fingerprint", ["--no-fp"]),
}

# Phase 1: focused core hypotheses on exp2 + exp2_wide (8 runs, tight Holm m=8)
PRIORITY_SPECS = [
    (tag, tgt)
    for tgt in ("exp2", "exp2_wide")
    for tag in ("nolm", "nolawson", "norace", "nopullback")
]

# Phase 2: remaining runs completing the full 19-run matrix
REMAINING_SPECS = [
    ("nolm", "cos"), ("nolm", "erf"),
    ("nolawson", "cos"), ("nolawson", "erf"),
    ("norace", "cos"), ("norace", "erf"),
    ("nopullback", "cos"),
    ("nofp", "exp2"), ("nofp", "exp2_wide"), ("nofp", "cos"), ("nofp", "erf"),
]


def _seed_file(base_dir: Path, tgt: str, seed: int) -> Path:
    return base_dir / "seed_fronts" / f"{tgt}_seed_{seed:03d}_front.json"


def _copy_if_valid_json(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    try:
        json.loads(src.read_text(encoding="utf-8"))
    except Exception:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    for suffix in ("_pareto_front.png", "_search_front.png"):
        png_src = src.parent / (src.name.replace("_front.json", "") + suffix)
        if png_src.exists():
            shutil.copy2(png_src, dst.parent / png_src.name)
    return True


def _sync_preexisting_and_backup(tgt: str, tag: str, budget: int, seeds: int, outdir: Path):
    """Hydrate missing seeds from backup or prior 5-seed runs, and mirror outdir -> BACKUP_DIR."""
    bak_run = BACKUP_DIR / outdir.name
    prior_5s = RESULTS_DIR / f"{tgt}_abl_{tag}_{budget}s_5s"
    for s in range(seeds):
        dst = _seed_file(outdir, tgt, s)
        bak_seed = _seed_file(bak_run, tgt, s)
        # Prefer existing valid destination -> mirror to backup; else restore from backup or prior 5s
        if _copy_if_valid_json(dst, bak_seed):
            continue
        if _copy_if_valid_json(bak_seed, dst):
            continue
        if s < 5 and prior_5s.exists():
            if _copy_if_valid_json(_seed_file(prior_5s, tgt, s), dst):
                _copy_if_valid_json(dst, bak_seed)

    # Mirror combined folder if present
    comb_src = outdir / "combined"
    if comb_src.exists():
        comb_bak = bak_run / "combined"
        comb_bak.mkdir(parents=True, exist_ok=True)
        for fp in comb_src.iterdir():
            if fp.is_file():
                shutil.copy2(fp, comb_bak / fp.name)


def _mirror_seed_to_backup(tgt: str, outdir: Path, seed: int):
    src = _seed_file(outdir, tgt, seed)
    bak = _seed_file(BACKUP_DIR / outdir.name, tgt, seed)
    _copy_if_valid_json(src, bak)


def _cleanup_1seed_combined(outdir: Path, tgt: str):
    comb = outdir / "combined"
    if not comb.exists():
        return
    for fp in comb.glob(f"{tgt}_1seeds_*"):
        try:
            fp.unlink()
        except OSError:
            pass


def _load_seed_hvs(outdir: Path, tgt: str, n_seeds: int):
    vals = []
    for s in range(n_seeds):
        sf = _seed_file(outdir, tgt, s)
        if not sf.exists():
            return None, s
        d = json.loads(sf.read_text(encoding="utf-8"))
        vals.append(float(d.get("hypervolume_high", d["hypervolume"])))
    return vals, n_seeds


def refresh_progress_report(specs, seeds: int, budget: int):
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    rows, raw_ps_all, raw_ps_p1 = [], [], []
    p1_set = set(PRIORITY_SPECS)

    for tag, tgt in specs:
        label, _ = FLAGS_BY_TAG[tag]
        cmin = HIGH_ACC_CMIN.get(tgt, 7)
        base_file = RESULTS_DIR / f"{tgt}_zk_300s_10s" / "combined" / f"{tgt}_10seeds_front.json"
        base_vals = (
            json.loads(base_file.read_text(encoding="utf-8"))["hypervolumes_high"][:seeds]
            if base_file.exists() else None
        )
        outdir = RESULTS_DIR / f"{tgt}_abl_{tag}_{budget}s_{seeds}s"
        abl_vals, ready_cnt = _load_seed_hvs(outdir, tgt, seeds)
        # Count partial seeds accurately
        if abl_vals is None:
            ready_cnt = sum(1 for s in range(seeds) if _seed_file(outdir, tgt, s).exists())

        p_val = delta = ci_lo = ci_hi = None
        if base_vals and abl_vals and len(base_vals) == len(abl_vals):
            p_val = float(mannwhitneyu(abl_vals, base_vals, alternative="two-sided").pvalue)
            delta = _cliffs_delta(abl_vals, base_vals)
            ci_lo, ci_hi = _cliffs_delta_ci(abl_vals, base_vals)

        raw_ps_all.append(p_val)
        if (tag, tgt) in p1_set:
            raw_ps_p1.append(p_val)
        rows.append({
            "phase": "P1" if (tag, tgt) in p1_set else "P2",
            "tag": tag, "label": label, "tgt": tgt, "cmin": cmin,
            "ready": ready_cnt, "base_vals": base_vals, "abl_vals": abl_vals,
            "p_val": p_val, "delta": delta, "ci_lo": ci_lo, "ci_hi": ci_hi,
        })

    ph_all = holm_bonferroni(raw_ps_all)
    ph_p1 = holm_bonferroni(raw_ps_p1)
    p1_iter = iter(ph_p1)

    lines = [
        f"# Tiến độ Component Ablation `N={seeds}` (`{budget}s × 8 workers`, Updated {time.strftime('%Y-%m-%d %H:%M:%S')})",
        "",
        f"> **Backup dir:** `{BACKUP_DIR}` | Chế độ tự phục hồi theo từng seed (`--resume`).",
        "",
        f"| Phase | Ablation | Target | Seeds | Full (`N={seeds}`) | Ablation Med (IQR) | Delta Med | `p_raw` | `p_Holm (P1 m={len(PRIORITY_SPECS)})` | `p_Holm (All m={len(specs)})` | Cliff's $\\delta$ [95% CI] |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r, pha in zip(rows, ph_all):
        php1 = next(p1_iter) if r["phase"] == "P1" else None
        bm = np.asarray(r["base_vals"], float) if r["base_vals"] else None
        av = np.asarray(r["abl_vals"], float) if r["abl_vals"] else None
        bm_cell = f"**{np.median(bm):.2f}** ({np.percentile(bm,25):.2f}–{np.percentile(bm,75):.2f})" if bm is not None else "-"
        if av is not None:
            av_cell = f"**{np.median(av):.2f}** ({np.percentile(av,25):.2f}–{np.percentile(av,75):.2f})"
            diff_cell = f"{np.median(av) - np.median(bm):+.2f}" if bm is not None else "-"
        else:
            av_cell, diff_cell = f"*Đang chạy ({r['ready']}/{seeds})*", "-"
        delta_cell = f"{r['delta']:+.3f} [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]" if r["delta"] is not None else "-"
        lines.append(
            f"| {r['phase']} | **{r['label']}** (`{r['tag']}`) | `{r['tgt']}` | `{r['ready']}/{seeds}` | "
            f"{bm_cell} | {av_cell} | {diff_cell} | {_fmt_p(r['p_val'])} | {_fmt_p(php1)} | {_fmt_p(pha)} | {delta_cell} |"
        )

    out_md = BACKUP_DIR / f"ABLATION_{seeds}S_PROGRESS.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[progress] updated {out_md}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--budget", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--priority-only", action="store_true", help="Run only Phase 1 (8 runs on exp2 + exp2_wide)")
    ap.add_argument("--phase2-only", action="store_true", help="Run only Phase 2 (11 remaining runs on cos, erf, nofp)")
    ap.add_argument("--only", nargs="+", default=None, help="Run only specific ablation tags")
    a = ap.parse_args()

    if a.priority_only:
        specs = list(PRIORITY_SPECS)
    elif a.phase2_only:
        specs = list(REMAINING_SPECS)
    else:
        specs = PRIORITY_SPECS + REMAINING_SPECS
    if a.only:
        allowed = set(a.only)
        specs = [sp for sp in specs if sp[0] in allowed]

    ALL_SPECS = PRIORITY_SPECS + REMAINING_SPECS
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    # Pre-hydrate all directories from backup / existing 5s folders before starting
    for tag, tgt in specs:
        outdir = RESULTS_DIR / f"{tgt}_abl_{tag}_{a.budget}s_{a.seeds}s"
        _sync_preexisting_and_backup(tgt, tag, a.budget, a.seeds, outdir)
    refresh_progress_report(ALL_SPECS, a.seeds, a.budget)

    total = len(specs)
    for idx, (tag, tgt) in enumerate(specs, 1):
        label, flags = FLAGS_BY_TAG[tag]
        outdir = RESULTS_DIR / f"{tgt}_abl_{tag}_{a.budget}s_{a.seeds}s"
        comb_marker = outdir / "combined" / f"{tgt}_{a.seeds}seeds_front.json"
        if comb_marker.exists() and all(_seed_file(outdir, tgt, s).exists() for s in range(a.seeds)):
            print(f"[{idx}/{total} SKIP] {outdir.name} (10/10 + combined present)", flush=True)
            _sync_preexisting_and_backup(tgt, tag, a.budget, a.seeds, outdir)
            continue

        # Run only missing seeds one at a time (~5 min each) for maximum crash/interrupt resilience
        for s in range(a.seeds):
            sf = _seed_file(outdir, tgt, s)
            if sf.exists():
                _mirror_seed_to_backup(tgt, outdir, s)
                continue
            cmd = [
                PYTHON, "-m", "laddergp", "search",
                "--target", tgt,
                "--mode", "zero-knowledge",
                *flags,
                "--workers", str(a.workers),
                "--budget", str(a.budget),
                "--seeds", "1",
                "--seed", str(s),
                "--K", "4",
                "--LA", "3",
                "--cmax", "16",
                "--outdir", str(outdir),
                "--plot-seeds",
                "--resume",
            ]
            print(f"[{idx}/{total} RUN seed {s}/{a.seeds - 1}] {label} on {tgt}", flush=True)
            subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
            _cleanup_1seed_combined(outdir, tgt)
            _mirror_seed_to_backup(tgt, outdir, s)
            refresh_progress_report(ALL_SPECS, a.seeds, a.budget)

        # Combine all N seeds in <1s via --resume
        comb_cmd = [
            PYTHON, "-m", "laddergp", "search",
            "--target", tgt,
            "--mode", "zero-knowledge",
            *flags,
            "--workers", str(a.workers),
            "--budget", str(a.budget),
            "--seeds", str(a.seeds),
            "--seed", "0",
            "--K", "4",
            "--LA", "3",
            "--cmax", "16",
            "--outdir", str(outdir),
            "--plot-seeds",
            "--resume",
        ]
        subprocess.run(comb_cmd, cwd=str(REPO_ROOT), check=True)
        _sync_preexisting_and_backup(tgt, tag, a.budget, a.seeds, outdir)
        refresh_progress_report(ALL_SPECS, a.seeds, a.budget)


if __name__ == "__main__":
    main()
