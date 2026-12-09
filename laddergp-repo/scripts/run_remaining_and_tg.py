"""Sequential resumable runner for Stage 1 (log1p, bessel, airy 10 seeds) and Stage 2 (theory-guided 5 seeds)."""
import json
from pathlib import Path
import subprocess
import numpy as np
from scipy.stats import mannwhitneyu

PYTHON = r"C:\Users\NGUYEN HAI\.conda\envs\lab_envi\python.exe"
REPO_ROOT = Path(r"d:\Prep GECCO 2027\laddergp-repo")
RESULTS_DIR = REPO_ROOT / "results"

ALL7_TARGETS = ["exp2", "cos", "erf", "tanh", "log1p", "bessel", "airy"]
STAGE1_SPECS = [
    ("log1p", 16),
    ("bessel", 16),
    ("airy", 20),  # Paper airy starts at 19 ops
]
STAGE1_MODES = [
    ("zk", ["--mode", "zero-knowledge"]),
    ("noamp", ["--no-amp"]),
]

# Stage 2: theory-guided ablation on targets with algebraic recurrences
STAGE2_SPECS = [
    ("exp2", 3, 16),
    ("cos", 3, 16),
    ("tanh", 4, 16),       # 2*y / (1 + y*y) requires 4 ops
    ("log1p", 3, 16),      # 2*y + y*y requires 3 ops
    ("exp2_wide", 3, 16),
]

BUDGET = 300
WORKERS = 8
K = 4


def refresh_all7_summary():
    cmd = [
        PYTHON,
        str(REPO_ROOT / "scripts" / "analyze_10seeds.py"),
        "--results-dir", str(RESULTS_DIR),
        "--out", str(RESULTS_DIR / "SUMMARY_ALL7_300S.md"),
        "--targets", *ALL7_TARGETS,
        "--seeds", "10",
        "--suffix", "300s_10s",
        "--cmax", "16",
    ]
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)


def _iqr_str(vals):
    arr = np.asarray(vals, dtype=float)
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return f"**{med:.2f}** ({q25:.2f}–{q75:.2f})"


def refresh_tg_summary():
    cmd = [
        PYTHON,
        str(REPO_ROOT / "scripts" / "analyze_10seeds.py"),
        "--results-dir", str(RESULTS_DIR),
        "--out", str(RESULTS_DIR / "SUMMARY_ALL7_300S.md"),
        "--targets", *ALL7_TARGETS,
        "--seeds", "10",
        "--suffix", "300s_10s",
        "--cmax", "16",
        "--tg-out", str(RESULTS_DIR / "SUMMARY_TG_ABLATION.md"),
    ]
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)


def main():
    # Stage 1: Remaining 3 standard targets (10 seeds each)
    for tgt, cmax in STAGE1_SPECS:
        for tag, mode_flags in STAGE1_MODES:
            outdir = RESULTS_DIR / f"{tgt}_{tag}_300s_10s"
            done_marker = outdir / "combined" / f"{tgt}_10seeds_front.json"
            if done_marker.exists():
                print(f"[SKIP] {outdir} already completed.", flush=True)
                continue
            cmd = [
                PYTHON, "-m", "laddergp", "search",
                "--target", tgt,
                *mode_flags,
                "--workers", str(WORKERS),
                "--budget", str(BUDGET),
                "--seeds", "10",
                "--seed", "0",
                "--K", str(K),
                "--LA", "3",
                "--cmax", str(cmax),
                "--outdir", str(outdir),
                "--plot-seeds",
                "--resume",
            ]
            print(f"[RUN Stage 1] {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
            refresh_all7_summary()

    refresh_all7_summary()

    # Stage 2: theory-guided ablation (5 seeds each)
    for tgt, la, cmax in STAGE2_SPECS:
        outdir = RESULTS_DIR / f"{tgt}_tg_300s_5s"
        done_marker = outdir / "combined" / f"{tgt}_5seeds_front.json"
        if done_marker.exists():
            print(f"[SKIP] {outdir} already completed.", flush=True)
            continue
        cmd = [
            PYTHON, "-m", "laddergp", "search",
            "--target", tgt,
            "--mode", "theory-guided",
            "--workers", str(WORKERS),
            "--budget", str(BUDGET),
            "--seeds", "5",
            "--seed", "0",
            "--K", str(K),
            "--LA", str(la),
            "--cmax", str(cmax),
            "--outdir", str(outdir),
            "--plot-seeds",
            "--resume",
        ]
        print(f"[RUN Stage 2] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
        refresh_tg_summary()

    refresh_tg_summary()
    print("[ALL DONE] Stage 1 & Stage 2 completed.", flush=True)


if __name__ == "__main__":
    main()
