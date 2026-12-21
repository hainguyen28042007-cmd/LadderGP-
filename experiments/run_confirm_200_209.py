"""Official resumable runner for the frozen GECCO 2027 confirmation suite (seeds 200..209).

Algorithm frozen at commit `7422ec0` (see docs/PREREGISTRATION_200_209.md).
Features:
  - Prevents Windows sleep via SetThreadExecutionState while running (restored in finally).
  - Pins BLAS threads to 1 (OMP/OPENBLAS/MKL/VECLIB/NUMEXPR).
  - Always passes --plot-seeds and --resume, and fails fast if a seed JSON is not written.
  - Saves cleanly into figs/confirm_200_209/<tag>/seed_fronts/ without touching results/.

Usage:
  python experiments/run_confirm_200_209.py --batch batch2
  python experiments/run_confirm_200_209.py --batch batch2b
  python experiments/run_confirm_200_209.py --batch batch3
  python experiments/run_confirm_200_209.py --batch all --dry-run
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_BASE = REPO_ROOT / "figs" / "confirm_200_209"
PYTHON = sys.executable

ARM_FLAGS: Dict[str, List[str]] = {
    "pulse_ray_cf": ["--mode", "pulse", "--K", "6", "--ray", "--seed-style", "cf"],
    "pulse_noscreen_cf": ["--mode", "pulse", "--K", "6", "--no-screen", "--seed-style", "cf"],
    "flat_post_ray_cf": ["--mode", "pulse", "--K", "6", "--ray", "--post-ray", "--seed-style", "cf"],
    "flat_clean": ["--mode", "pulse", "--K", "6", "--no-screen", "--no-seeds"],
    "legacy": ["--mode", "zero-knowledge", "--K", "6"],
}


def _cmax_for(tgt: str) -> int:
    return 20 if tgt == "airy" else 16


def build_jobs(batch: str) -> List[Tuple[str, str, str, List[str]]]:
    """Return list of (tag, target, precision, extra_cli_args)."""
    jobs: List[Tuple[str, str, str, List[str]]] = []

    def add(tgt: str, arm: str, prec: str = "f64", extra: List[str] | None = None):
        tag = f"{tgt}_{prec}_{arm}"
        args = list(ARM_FLAGS[arm]) + ["--precision", prec]
        if extra:
            args.extend(extra)
        jobs.append((tag, tgt, prec, args))

    if batch in ("batch1", "all"):
        for arm in ("pulse_ray_cf", "pulse_noscreen_cf", "flat_post_ray_cf", "flat_clean", "legacy"):
            add("exp2_wide", arm, "f64")
        for arm in ("pulse_ray_cf", "pulse_noscreen_cf", "flat_clean"):
            add("exp2", arm, "dd")
        add("exp2", "legacy", "dd", extra=["--no-lawson"])

    if batch in ("batch2", "all"):
        for tgt in ("exp2", "cos", "erf", "tanh"):
            for arm in ("pulse_ray_cf", "pulse_noscreen_cf"):
                add(tgt, arm, "f64")

    if batch in ("batch2b", "all"):
        for tgt in ("exp2", "cos", "erf", "tanh"):
            for arm in ("flat_clean", "legacy"):
                add(tgt, arm, "f64")

    if batch in ("batch3", "all"):
        for tgt in ("log1p", "bessel", "airy", "cos_wide"):
            for arm in ("pulse_ray_cf", "pulse_noscreen_cf", "flat_clean", "legacy"):
                add(tgt, arm, "f64")

    return jobs


def _set_keep_awake(enable: bool):
    if sys.platform != "win32":
        return
    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001
    flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enable else ES_CONTINUOUS
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser(description="Official resumable 200..209 confirmation runner")
    ap.add_argument("--batch", choices=["batch1", "batch2", "batch2b", "batch3", "all"], required=True)
    ap.add_argument("--seed0", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--budget", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    jobs = build_jobs(a.batch)
    total = len(jobs) * a.seeds
    print(f"Batch '{a.batch}': {len(jobs)} arms x {a.seeds} seeds = {total} runs (~{total * a.budget / 3600:.1f}h)")
    if a.dry_run:
        for tag, tgt, prec, args in jobs:
            print(f"  {tag:36s} target={tgt:10s} cmax={_cmax_for(tgt)} {' '.join(args)}")
        return

    OUT_BASE.mkdir(parents=True, exist_ok=True)
    log_path = OUT_BASE / f"{a.batch}.log"
    env = os.environ.copy()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[var] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = f"{REPO_ROOT / 'proposed'}{os.pathsep}{REPO_ROOT}"

    def log(msg: str):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    _set_keep_awake(True)
    try:
        log(f"=== START {a.batch} (seeds {a.seed0}..{a.seed0 + a.seeds - 1}, {a.budget}s x {a.workers}w) ===")
        done = 0
        for tag, tgt, prec, extra_args in jobs:
            outdir = OUT_BASE / tag
            cmax = _cmax_for(tgt)
            for i in range(a.seeds):
                s = a.seed0 + i
                done += 1
                seed_json = outdir / "seed_fronts" / f"{tgt}_seed_{s:03d}_front.json"
                if seed_json.exists() and seed_json.stat().st_size > 200:
                    log(f"[{done}/{total}] SKIP {tag} s{s}")
                    continue
                t0 = time.perf_counter()
                log(f"[{done}/{total}] RUN  {tag} s{s} ...")
                cmd = [
                    PYTHON, "-m", "laddergp", "search",
                    "--target", tgt,
                    "--budget", str(a.budget),
                    "--workers", str(a.workers),
                    "--cmax", str(cmax),
                    "--seed", str(s),
                    "--seeds", "1",
                    "--outdir", str(outdir),
                    "--plot-seeds",
                    "--resume",
                ] + extra_args
                res = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env)
                dt = time.perf_counter() - t0
                if res.returncode != 0:
                    log(f"[{done}/{total}] WARN {tag} s{s} rc={res.returncode} after {dt:.1f}s")
                elif not seed_json.exists():
                    log(f"[{done}/{total}] ERROR {tag} s{s} rc=0 but {seed_json} NOT written!")
                    sys.exit(2)
                else:
                    rec = json.loads(seed_json.read_text(encoding="utf-8"))
                    hv = float(rec.get("hypervolume_high", rec.get("hypervolume", 0.0)))
                    hv64 = rec.get("hypervolume_high_f64")
                    f64_s = f" HV_f64={hv64:.2f}" if hv64 is not None else ""
                    log(f"[{done}/{total}] DONE {tag} s{s} in {dt:.1f}s HV={hv:.2f}{f64_s}")
        log(f"=== FINISHED {a.batch} ===")
    finally:
        _set_keep_awake(False)
        log("Power state restored.")


if __name__ == "__main__":
    main()
