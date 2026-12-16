"""Resumable runner + report for the search-technique study (GECCO 2027).

Compares the new search techniques of LadderGP against the published
configuration and the flat baseline on the same targets, budget and seeds:

  legacy   LadderGP-evolved, fixed 60/40 proposal split (published runs)
  flat     FlatGP (no-amp)
  aos      + adaptive operator selection (Adaptive Pursuit)
  lazy     + lazy Lawson (Lawson polish only for archive candidates)
  stag     + stagnation-triggered random immigrants
  full     aos + lazy + stag  ("LadderGP-AOS")
  pulse    PULSE: pull-back ladder screening + evolution (proposed), and its
           ablations pulse_noscreen / pulse_nohalving / pulse_noseeds

Run one search at a time (--jobs 1): two concurrent 8-worker searches have been
observed to break the process pool on this machine and also distort wall-clock budgets.

Every (arm, target, seed) runs as its own subprocess with --resume, so the
study can be interrupted and restarted at any time. Default seeds are the
held-out set 100..109 because the techniques were piloted on seed 0.

Usage:
  python experiments/run_search_techniques.py --phase pulse_main    # PULSE/legacy/flat on 9 targets
  python experiments/run_search_techniques.py --phase pulse_ablation
  python experiments/run_search_techniques.py --phase main          # full/legacy/flat on 9 targets
  python experiments/run_search_techniques.py --phase ablation      # aos/lazy/stag alone on 4 targets
  python experiments/run_search_techniques.py --phase main --jobs 1 --workers 8
  python experiments/run_search_techniques.py --report-only
"""
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "proposed"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from experiments.analyze_10seeds import _cliffs_delta, _cliffs_delta_ci, _fmt_p, holm_bonferroni
from laddergp.targets import HIGH_ACC_CMIN

PYTHON = sys.executable
RESULTS_DIR = REPO_ROOT / "results"
STAG_SEC = 60  # 20% of the standard 300 s budget

ARMS = {
    "legacy": ("LadderGP-evolved (fixed split)", ["--mode", "zero-knowledge"]),
    "flat": ("FlatGP (no-amp)", ["--mode", "no-amp"]),
    "aos": ("+AOS", ["--mode", "zero-knowledge", "--aos"]),
    "lazy": ("+Lazy Lawson", ["--mode", "zero-knowledge", "--lazy-lawson"]),
    "stag": ("+Immigrants", ["--mode", "zero-knowledge", "--stagnation", str(STAG_SEC)]),
    "full": ("LadderGP-AOS (aos+lazy+stag)",
             ["--mode", "zero-knowledge", "--aos", "--lazy-lawson", "--stagnation", str(STAG_SEC)]),
    # PULSE: pull-back ladder screening + evolution (proposed/laddergp/pulse.py)
    "pulse": ("PULSE", ["--mode", "pulse", "--K", "6"]),
    "pulse_noscreen": ("PULSE w/o screening (flat ladder only)", ["--mode", "pulse", "--K", "6", "--no-screen"]),
    "pulse_nohalving": ("PULSE w/o successive halving", ["--mode", "pulse", "--K", "6", "--no-halving"]),
    "pulse_noseeds": ("PULSE w/o surrogate seeds", ["--mode", "pulse", "--K", "6", "--no-seeds"]),
}
MAIN_TARGETS = ("exp2", "cos", "erf", "tanh", "log1p", "bessel", "airy", "exp2_wide", "cos_wide")
ABLATION_TARGETS = ("exp2", "tanh", "erf", "exp2_wide")
PHASES = {
    "main": (("full", "legacy", "flat"), MAIN_TARGETS),
    "ablation": (("aos", "lazy", "stag"), ABLATION_TARGETS),
    "pulse_main": (("pulse", "legacy", "flat"), MAIN_TARGETS),
    "pulse_ablation": (("pulse_noscreen", "pulse_nohalving", "pulse_noseeds"), ABLATION_TARGETS),
}
# Comparisons reported (treatment, control); Holm is applied per comparison family.
COMPARISONS = (("pulse", "flat"), ("pulse", "legacy"), ("pulse", "pulse_noscreen"),
               ("pulse", "pulse_nohalving"), ("pulse", "pulse_noseeds"),
               ("full", "flat"), ("full", "legacy"), ("aos", "legacy"),
               ("lazy", "legacy"), ("stag", "legacy"))


def _outdir(arm, tgt, budget):
    return RESULTS_DIR / f"st_{arm}_{tgt}_{budget}s"


def _seed_file(arm, tgt, budget, seed):
    return _outdir(arm, tgt, budget) / "seed_fronts" / f"{tgt}_seed_{seed:03d}_front.json"


def _run_one(arm, tgt, seed, budget, workers):
    sf = _seed_file(arm, tgt, budget, seed)
    if sf.exists():
        return f"skip {arm}/{tgt}/s{seed}"
    # protocol defaults first; arm flags last so they can override (e.g. PULSE --K 6)
    cmd = [PYTHON, "-m", "laddergp", "search", "--target", tgt,
           "--workers", str(workers), "--budget", str(budget), "--seeds", "1",
           "--seed", str(seed), "--K", "4", "--LA", "3", "--cmax", "16",
           "--outdir", str(_outdir(arm, tgt, budget)), "--plot-seeds", "--resume",
           *ARMS[arm][1]]
    log = _outdir(arm, tgt, budget) / "logs" / f"seed_{seed:03d}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        subprocess.run(cmd, cwd=str(REPO_ROOT), check=True, stdout=fh, stderr=subprocess.STDOUT)
    return f"done {arm}/{tgt}/s{seed} in {time.time() - t0:.0f}s"


def _load(arm, tgt, budget, seeds):
    vals, stats = [], []
    for s in seeds:
        sf = _seed_file(arm, tgt, budget, s)
        if not sf.exists():
            return None, None
        d = json.loads(sf.read_text(encoding="utf-8"))
        vals.append(float(d.get("hypervolume_high", d["hypervolume"])))
        stats.append(d.get("stats") or {})
    return vals, stats


def _cell(v):
    a = np.asarray(v, float)
    return f"{np.median(a):.2f} ({np.percentile(a, 25):.2f}–{np.percentile(a, 75):.2f})"


def build_report(budget, seeds, out_path, workers=8):
    targets = sorted(set(MAIN_TARGETS) | set(ABLATION_TARGETS), key=lambda t: (
        MAIN_TARGETS.index(t) if t in MAIN_TARGETS else 99))
    data = {(arm, t): _load(arm, t, budget, seeds) for arm in ARMS for t in targets}
    lines = [
        f"# Search-technique study (`{budget}s × {workers} workers`, seeds `{seeds[0]}..{seeds[-1]}`)",
        "",
        f"Updated {time.strftime('%Y-%m-%d %H:%M:%S')}. Metric: unseen-test `HV(cmin..16)`; "
        "two-sided Mann–Whitney U, Holm–Bonferroni within each comparison family "
        "(over targets), Cliff's δ with bootstrap 95% CI. Missing cells are still running.",
        "",
        "## Medians (IQR)",
        "",
        "| Target | cmin | " + " | ".join(f"`{a}`" for a in ARMS) + " |",
        "|---|---:|" + "---:|" * len(ARMS),
    ]
    for t in targets:
        cells = [(_cell(data[(a, t)][0]) if data[(a, t)][0] else "-") for a in ARMS]
        lines.append(f"| `{t}` | {HIGH_ACC_CMIN.get(t, 7)} | " + " | ".join(cells) + " |")

    for treat, ctrl in COMPARISONS:
        rows, ps = [], []
        for t in targets:
            x, y = data[(treat, t)][0], data[(ctrl, t)][0]
            if not x or not y:
                continue
            p = float(mannwhitneyu(x, y, alternative="two-sided").pvalue)
            d = _cliffs_delta(x, y); lo, hi = _cliffs_delta_ci(x, y)
            rows.append((t, np.median(x) - np.median(y), p, d, lo, hi)); ps.append(p)
        if not rows:
            continue
        lines += ["", f"## `{treat}` vs `{ctrl}` (Holm m={len(rows)})", "",
                  "| Target | ΔMed | p_raw | p_Holm | Cliff's δ [95% CI] |",
                  "|---|---:|---:|---:|---|"]
        for (t, dm, p, d, lo, hi), ph in zip(rows, holm_bonferroni(ps)):
            star = " **" if ph is not None and ph < 0.05 else ""
            lines.append(f"| `{t}` | {dm:+.2f} | {_fmt_p(p)} | {_fmt_p(ph)}{star} | "
                         f"{d:+.3f} [{lo:+.2f}, {hi:+.2f}] |")

    # AOS allocation diagnostics: final selection probabilities per target.
    arms_aos = ("core_k0", "crossover", "core_mut", "amp_mut", "fold_unfold")
    diag = []
    for t in targets:
        st = data[("full", t)][1]
        if not st:
            continue
        pm = [np.median([s.get(f"aos_p_{a}", np.nan) for s in st]) for a in arms_aos]
        imm = np.median([s.get("stagnation_restarts", 0) for s in st])
        ll = [s.get("lazy_lawson_improved", 0) / max(1, s.get("lazy_lawson_polish", 0)) for s in st]
        diag.append(f"| `{t}` | " + " | ".join(f"{v:.2f}" for v in pm) +
                    f" | {imm:.0f} | {np.median(ll):.2f} |")
    if diag:
        lines += ["", "## `full`: median final AOS allocation, restarts, lazy-Lawson hit rate", "",
                  "| Target | " + " | ".join(f"`p_{a}`" for a in arms_aos) + " | restarts | polish improved |",
                  "|---|" + "---:|" * (len(arms_aos) + 2)] + diag
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[report] {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=sorted(PHASES) + ["all"], default="main")
    ap.add_argument("--arms", nargs="+", choices=sorted(ARMS), default=None)
    ap.add_argument("--targets", nargs="+", default=None)
    ap.add_argument("--seed0", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--budget", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=1, help="concurrent searches; keep 1 for clean wall-clock budgets")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    out_md = RESULTS_DIR / f"SUMMARY_SEARCH_TECHNIQUES_{a.budget}s.md"
    if not a.report_only:
        phases = list(PHASES) if a.phase == "all" else [a.phase]
        tasks = []
        for ph in phases:
            arms, tgts = PHASES[ph]
            arms = a.arms or arms
            tgts = a.targets or tgts
            # seed-major order: every arm/target gets its first seeds early
            tasks += [(arm, t, s) for s in seeds for t in tgts for arm in arms]
        print(f"{len(tasks)} runs scheduled", flush=True)
        with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
            futs = [ex.submit(_run_one, arm, t, s, a.budget, a.workers) for arm, t, s in tasks]
            for i, f in enumerate(futs, 1):
                print(f"[{i}/{len(futs)}] {f.result()}", flush=True)
                if i % 10 == 0:
                    build_report(a.budget, seeds, out_md, a.workers)
    build_report(a.budget, seeds, out_md, a.workers)


if __name__ == "__main__":
    main()
