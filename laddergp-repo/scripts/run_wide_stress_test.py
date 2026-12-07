"""Sequential resumable batch runner for Wide-Domain Stress Test (exp2_wide, cos_wide)."""
from pathlib import Path
import subprocess

PYTHON = r"C:\Users\NGUYEN HAI\.conda\envs\lab_envi\python.exe"
REPO_ROOT = Path(r"d:\Prep GECCO 2027\laddergp-repo")
RESULTS_DIR = REPO_ROOT / "results"
SUMMARY_OUT = RESULTS_DIR / "SUMMARY_WIDE_300S.md"

TARGETS = ["exp2_wide", "cos_wide"]
MODES = [
    ("zk", ["--mode", "zero-knowledge"]),
    ("noamp", ["--no-amp"]),
]
SEEDS = 10
BUDGET = 300
WORKERS = 8
K = 4
LA = 3
CMAX = 16


def refresh_summary():
    cmd = [
        PYTHON,
        str(REPO_ROOT / "scripts" / "analyze_10seeds.py"),
        "--results-dir", str(RESULTS_DIR),
        "--out", str(SUMMARY_OUT),
        "--targets", *TARGETS,
        "--seeds", str(SEEDS),
        "--suffix", "300s_10s",
        "--cmax", str(CMAX),
    ]
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)


def main():
    for tgt in TARGETS:
        for tag, mode_flags in MODES:
            outdir = RESULTS_DIR / f"{tgt}_{tag}_300s_10s"
            done_marker = outdir / "combined" / f"{tgt}_{SEEDS}seeds_front.json"
            if done_marker.exists():
                print(f"[SKIP] {outdir} already completed.", flush=True)
                continue
            cmd = [
                PYTHON, "-m", "laddergp", "search",
                "--target", tgt,
                *mode_flags,
                "--workers", str(WORKERS),
                "--budget", str(BUDGET),
                "--seeds", str(SEEDS),
                "--seed", "0",
                "--K", str(K),
                "--LA", str(LA),
                "--cmax", str(CMAX),
                "--outdir", str(outdir),
                "--plot-seeds",
            ]
            print(f"[RUN] {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
            refresh_summary()
    refresh_summary()
    print("[ALL DONE] Wide-domain stress test completed.", flush=True)


if __name__ == "__main__":
    main()
