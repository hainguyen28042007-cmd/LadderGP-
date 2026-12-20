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
  screen_only  deterministic surrogate Horner seeds without GP evolution

Run one search at a time (--jobs 1): two concurrent 8-worker searches have been
observed to break the process pool on this machine and also distort wall-clock budgets.

Every (arm, target, seed) runs as its own subprocess with --resume, so the
study can be interrupted and restarted at any time. Default seeds are the
held-out set 100..109 because the techniques were piloted on seed 0.
Note: airy uses cmax=20 (window 10..20, matching MASTER_SUMMARY); all other targets use cmax=16.

Usage:
  python experiments/run_search_techniques.py --phase pulse_main    # PULSE/legacy/flat on 9 targets
  python experiments/run_search_techniques.py --phase pulse_ablation
  python experiments/run_search_techniques.py --phase screen_only   # pure surrogate seeds w/o GP
  python experiments/run_search_techniques.py --phase main          # full/legacy/flat on 9 targets
  python experiments/run_search_techniques.py --phase ablation      # aos/lazy/stag alone on 4 targets
  python experiments/run_search_techniques.py --phase main --jobs 1 --workers 8
  python experiments/run_search_techniques.py --report-only
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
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
    "flat_lazy": ("FlatGP + Lazy Lawson", ["--mode", "no-amp", "--lazy-lawson"]),
    "flat_clean": ("FlatGP clean (PULSE engine, no-screen + no-seeds)",
                   ["--mode", "pulse", "--K", "6", "--no-screen", "--no-seeds"]),
    "aos": ("+AOS", ["--mode", "zero-knowledge", "--aos"]),
    "lazy": ("+Lazy Lawson", ["--mode", "zero-knowledge", "--lazy-lawson"]),
    "stag": ("+Immigrants", ["--mode", "zero-knowledge", "--stagnation", str(STAG_SEC)]),
    "full": ("LadderGP-AOS (aos+lazy+stag)",
             ["--mode", "zero-knowledge", "--aos", "--lazy-lawson", "--stagnation", str(STAG_SEC)]),
    # PULSE & PULSE-Ray: pull-back ladder screening + evolution (proposed/laddergp/pulse.py)
    "pulse": ("PULSE", ["--mode", "pulse", "--K", "6"]),
    "pulse_ray": ("PULSE-Ray (free k along screened A)", ["--mode", "pulse", "--K", "6", "--ray"]),
    "pulse_ray_cf": ("PULSE-Ray + CF seeds", ["--mode", "pulse", "--K", "6", "--ray", "--seed-style", "cf"]),
    "pulse_ray_noseeds": ("PULSE-Ray w/o seeds", ["--mode", "pulse", "--K", "6", "--ray", "--no-seeds"]),
    "flat_post_ray": ("Flat GP + post-hoc screened ray sweep", ["--mode", "pulse", "--K", "6", "--ray", "--post-ray"]),
    "oracle_ray": ("Oracle y^2 ray (no screening)", ["--mode", "pulse", "--K", "6", "--ray", "--oracle-amp", "y2"]),
    "pulse_cf": ("PULSE (fixed-k) + CF seeds", ["--mode", "pulse", "--K", "6", "--seed-style", "cf"]),
    "pulse_noscreen": ("PULSE w/o screening (flat ladder + Horner seeds)", ["--mode", "pulse", "--K", "6", "--no-screen"]),
    "pulse_noscreen_cf": ("Flat + CF seeds", ["--mode", "pulse", "--K", "6", "--no-screen", "--seed-style", "cf"]),
    "pulse_nohalving": ("PULSE w/o successive halving", ["--mode", "pulse", "--K", "6", "--no-halving"]),
    "pulse_noseeds": ("PULSE w/o surrogate seeds", ["--mode", "pulse", "--K", "6", "--no-seeds"]),
}
MAIN_TARGETS = ("exp2", "cos", "erf", "tanh", "log1p", "bessel", "airy", "exp2_wide", "cos_wide")
ABLATION_TARGETS = ("exp2", "tanh", "erf", "exp2_wide")
PHASES = {
    "main": (("full", "legacy", "flat"), MAIN_TARGETS),
    "ablation": (("aos", "lazy", "stag"), ABLATION_TARGETS),
    "pulse_main": (("pulse", "legacy", "flat"), MAIN_TARGETS),
    "pulse_fair": (("pulse_ray", "pulse", "flat_post_ray", "pulse_noscreen", "flat_clean", "legacy"), MAIN_TARGETS),
    "pulse_ablation": (("pulse_noscreen", "pulse_nohalving", "pulse_noseeds"), ABLATION_TARGETS),
}
# Comparisons reported (treatment, control); Holm is applied per comparison family.
COMPARISONS = (("pulse_ray", "pulse"), ("pulse_ray", "flat_post_ray"), ("pulse_ray", "oracle_ray"),
               ("pulse_ray", "pulse_ray_cf"), ("pulse_ray", "pulse_noscreen"), ("pulse_ray", "flat_clean"),
               ("pulse_ray", "legacy"), ("pulse_ray_cf", "pulse_noscreen_cf"),
               ("pulse", "pulse_noscreen"), ("pulse", "flat_clean"), ("pulse", "flat_lazy"),
               ("pulse", "flat"), ("pulse", "legacy"), ("pulse", "full"),
               ("pulse", "pulse_nohalving"), ("pulse", "pulse_noseeds"),
               ("pulse_noseeds", "flat_clean"), ("pulse_noseeds", "flat"), ("pulse_noseeds", "legacy"),
               ("full", "flat"), ("full", "legacy"), ("aos", "legacy"),
               ("lazy", "legacy"), ("stag", "legacy"))


def _target_cmax(tgt, default_cmax=16):
    # Paper airy starts at 19 ops (window 10..20 in MASTER_SUMMARY); all others use 16.
    return 20 if tgt == "airy" else default_cmax


def _outdir(arm, tgt, budget):
    return RESULTS_DIR / f"st_{arm}_{tgt}_{budget}s"


def _seed_file(arm, tgt, budget, seed):
    return _outdir(arm, tgt, budget) / "seed_fronts" / f"{tgt}_seed_{seed:03d}_front.json"


def _is_valid_json(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(data, dict) and "hypervolume" in data and "front" in data
    except Exception:
        return False


def _safe_replace(src: Path, dst: Path, retries: int = 8):
    for attempt in range(retries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


def _terminate_proc_tree(proc):
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def _run_one(arm, tgt, seed, budget, workers):
    sf = _seed_file(arm, tgt, budget, seed)
    slog = _outdir(arm, tgt, budget) / "logs" / f"seed_{seed:03d}.log"
    if _is_valid_json(sf):
        return f"skip {arm}/{tgt}/s{seed}"
    if sf.exists():
        sf.unlink(missing_ok=True)
    cmax = _target_cmax(tgt)
    # protocol defaults first; arm flags last so they can override (e.g. PULSE --K 6)
    cmd = [PYTHON, "-m", "laddergp", "search", "--target", tgt,
           "--workers", str(workers), "--budget", str(budget), "--seeds", "1",
           "--seed", str(seed), "--K", "4", "--LA", "3", "--cmax", str(cmax),
           "--outdir", str(_outdir(arm, tgt, budget)), "--plot-seeds", "--resume",
           *ARMS[arm][1]]
    slog.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env.setdefault(var, "1")
    t0 = time.time()
    with open(slog, "w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT)
        try:
            while True:
                try:
                    rc = proc.wait(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    continue
        except KeyboardInterrupt:
            _terminate_proc_tree(proc)
            raise
    if rc in (-2, 130, 3221225786):  # SIGINT / Windows STATUS_CONTROL_C_EXIT
        raise KeyboardInterrupt
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    return f"done {arm}/{tgt}/s{seed} in {time.time() - t0:.0f}s"


def _run_screen_only(tgt, budget, workers, K=6, LA=3, portfolio_size=4,
                     precision="f64", use_ray=False, seed_style="horner"):
    """Evaluate pure surrogate seeds (Horner or CF, f64 or dd, no GP evolution) on unseen_test(100_001)."""
    arm_tag = "screen_only"
    if use_ray:
        arm_tag += "_ray"
    if seed_style != "horner":
        arm_tag += f"_{seed_style}"
    if precision != "f64":
        arm_tag += f"_{precision}"
    if _is_valid_json(_seed_file(arm_tag, tgt, budget, 0)):
        return f"skip {arm_tag}/{tgt}"
    from laddergp.benchmarks import discrete_hv_from_points
    from laddergp.fitting import fit_minimax, max_err
    from laddergp.plots import save_seed_front
    from laddergp.screen import (enumerate_amplifiers, screen, seed_cores_for_entry,
                                 select_portfolio, select_ray_portfolio)
    from laddergp.search import Archive, Individual, RayPoint, _init_worker_env
    from laddergp.targets import TARGETS

    t0 = time.perf_counter()
    tg = TARGETS[tgt]
    cmin = HIGH_ACC_CMIN.get(tgt, 7)
    cmax = max(_target_cmax(tgt), cmin)
    workers = max(1, int(workers))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker_env) as ex:
        mapper = lambda f, it: ex.map(f, it, chunksize=4)  # noqa: E731
        rows = screen(tg, enumerate_amplifiers(LA), K=K, cmax=cmax, cmin=cmin,
                      mapper=mapper, precision=precision, ray_cap=bool(use_ray),
                      seed_style=seed_style)
    if use_ray:
        port, pred_union = select_ray_portfolio(rows, cmax=cmax, cmin=cmin,
                                                size=portfolio_size, min_gain=1.0, precision=precision)
    else:
        port, pred_union = select_portfolio(rows, cmax=cmax, cmin=cmin, size=portfolio_size, min_gain=1.0)
    screen_s = time.perf_counter() - t0

    dd_u_grid = None
    if precision == "dd":
        from laddergp.dd import dd_polish, get_dd_grid, get_dd_unseen, max_err_dd
        dd_u_grid = get_dd_unseen(tg, 100_001)
        x_dd, gf_h, gf_l = get_dd_grid(tg, 300, is_nodes=True)
        xt_dd, gth, gtl = get_dd_grid(tg, 4001, is_nodes=False)

    arch = Archive()
    xt = tg.test(4001)
    gt = tg.g(xt)
    seeds_evaluated = 0
    for r in port:
        amp = r["amp"]
        is_r = bool(r.get("is_ray", False))
        nA = amp.n_consts()
        for ops_key, entry in sorted(r["front"].items()):
            k = int(r["front_k_src"][ops_key]) if is_r else int(r["k"])
            b_vec = r["betas_by_k"][k] if is_r and k > 0 else np.asarray(r["beta"], float)
            betas = np.tile(np.asarray(b_vec, float)[:nA], (k, 1)) if k else np.zeros((0, nA))
            for core in seed_cores_for_entry(entry, seed_style):
                cost = core.cost() + k * amp.cost()
                if cost > cmax:
                    continue
                th = core.consts()
                th_lo, b_lo = None, None
                if precision == "dd":
                    free = np.ones(core.n_consts(), bool)
                    free[np.asarray(core.fixed_const_indices(), dtype=int)] = False
                    th, betas_f, _ = fit_minimax(core, amp, k, tg, th, betas, free, 300, 30, 0)
                    th_h2, th_l2, bs_h2, bs_l2, _ = dd_polish(
                        core, amp, k, x_dd, gf_h, gf_l, tg.kind,
                        th, np.zeros_like(th), np.asarray(betas_f, float),
                        np.zeros_like(np.asarray(betas_f, float)), free,
                        steps=25, lawson_steps=2,
                    )
                    err = max_err_dd(core, amp, th_h2, th_l2, bs_h2, bs_l2, xt_dd, gth, gtl, tg.kind)
                    th, betas, th_lo, b_lo = th_h2, bs_h2, th_l2, bs_l2
                else:
                    err = max_err(core, amp, th, betas, xt, gt, tg.kind)
                seeds_evaluated += 1
                if np.isfinite(err):
                    rp = RayPoint(k, cost, err, th.copy(), np.array(betas), err, th_lo, b_lo)
                    arch.add(Individual(core.copy(), amp.copy(), [rp]))

    unseen_best, unseen_front = arch.evaluate_unseen(
        tg, n_test=100_001, precision=precision, dd_unseen_grid=dd_u_grid
    )
    front_f64, hv_high_f64 = None, None
    if precision == "dd":
        ub64, front_f64 = arch.evaluate_unseen(tg, n_test=100_001, precision="f64")
        hv_high_f64 = discrete_hv_from_points([(c, v[0]) for c, v in ub64.items()], cmax, cmin=cmin)
    unseen_archive = [(c, entry[0]) for c, entry in unseen_best.items()]
    hv_full = discrete_hv_from_points(unseen_archive, cmax, cmin=1)
    hv_high = discrete_hv_from_points(unseen_archive, cmax, cmin=cmin)
    front_structures = [
        {
            "ops": int(c),
            "error": float(e),
            "core_ops": int(unseen_best[c][1].core.cost()),
            "amp_ops": int(unseen_best[c][1].amp.cost()),
            "k": int(unseen_best[c][2]),
        }
        for c, e in unseen_front
    ]
    best_prog = None
    if unseen_front:
        c_best, e_best = unseen_front[-1]
        _, ind, k = unseen_best[c_best]
        rp = next(q for q in ind.ray if q.k == k)
        ind.core.set_consts(rp.theta)
        if k > 0 and len(rp.betas):
            ind.amp.set_consts(rp.betas[-1])
        best_prog = {
            "ops": int(c_best),
            "error": float(e_best),
            "core_ops": int(ind.core.cost()),
            "amp_ops": int(ind.amp.cost()),
            "k": int(k),
            "precision": precision,
            "theta": [float(v) for v in rp.theta],
            "theta_lo": [float(v) for v in rp.theta_lo] if rp.theta_lo is not None else None,
            "betas": [[float(b) for b in rung] for rung in rp.betas],
            "betas_lo": [[float(b) for b in rung] for rung in rp.betas_lo] if rp.betas_lo is not None else None,
            "core_code": ind.core.to_code("core"),
            "amp_code": ind.amp.to_code("amp", "y"),
        }
    stats_summary = {
        "workers": workers,
        "seeds_evaluated": seeds_evaluated,
        "screen_seconds": screen_s,
        "portfolio_size": len(port),
        "predicted_union_hv": float(pred_union),
        "predicted_flat_hv": float(next(r["hv"] for r in rows if r["k"] == 0)),
        "wall_seconds": time.perf_counter() - t0,
    }
    save_seed_front(
        str(_outdir(arm_tag, tgt, budget)), tgt, 0, unseen_front, hv_full, unseen_archive,
        mode=arm_tag, budget_s=0.0, hv_high=hv_high, cmin_high=cmin, cmax=cmax,
        front_structures=front_structures, stats=stats_summary, best_program=best_prog,
        front_f64=front_f64, hv_high_f64=hv_high_f64,
    )
    return f"done {arm_tag}/{tgt} HV({cmin}..{cmax})={hv_high:.2f} in {time.perf_counter() - t0:.1f}s"


def _load(arm, tgt, budget, seeds):
    vals, stats = [], []
    for s in seeds:
        sf = _seed_file(arm, tgt, budget, s)
        if not _is_valid_json(sf):
            return None, None
        d = json.loads(sf.read_text(encoding="utf-8"))
        vals.append(float(d.get("hypervolume_high", d["hypervolume"])))
        stats.append(d.get("stats") or {})
    return vals, stats


def _load_screen_only(tgt, budget):
    sf = _seed_file("screen_only", tgt, budget, 0)
    if not _is_valid_json(sf):
        return None
    d = json.loads(sf.read_text(encoding="utf-8"))
    return float(d.get("hypervolume_high", d["hypervolume"]))


def _cell(v):
    a = np.asarray(v, float)
    return f"{np.median(a):.2f} ({np.percentile(a, 25):.2f}–{np.percentile(a, 75):.2f})"


def build_report(budget, seeds, out_path, workers=8):
    targets = sorted(set(MAIN_TARGETS) | set(ABLATION_TARGETS), key=lambda t: (
        MAIN_TARGETS.index(t) if t in MAIN_TARGETS else 99))
    data = {(arm, t): _load(arm, t, budget, seeds) for arm in ARMS for t in targets}
    scr_data = {t: _load_screen_only(t, budget) for t in targets}
    lines = [
        f"# Search-technique study (`{budget}s × {workers} workers`, seeds `{seeds[0]}..{seeds[-1]}`)",
        "",
        f"Updated {time.strftime('%Y-%m-%d %H:%M:%S')}. Metric: unseen-test `HV(cmin..cmax)` "
        "(`cmax=16`, `airy=20`); two-sided Mann–Whitney U, Holm–Bonferroni within each comparison family "
        "(over targets), Cliff's δ with bootstrap 95% CI. Missing cells are still running.",
        "",
        "## Medians (IQR)",
        "",
        "| Target | window | " + " | ".join(f"`{a}`" for a in ARMS) + " | `screen_only` |",
        "|---|---:|" + "---:|" * (len(ARMS) + 1),
    ]
    for t in targets:
        win = f"{HIGH_ACC_CMIN.get(t, 7)}..{_target_cmax(t)}"
        cells = [(_cell(data[(a, t)][0]) if data[(a, t)][0] else "-") for a in ARMS]
        sc_cell = f"{scr_data[t]:.2f}" if scr_data[t] is not None else "-"
        lines.append(f"| `{t}` | {win} | " + " | ".join(cells) + f" | {sc_cell} |")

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

    # GP evolution gain over pure surrogate Horner seeds (deterministic screen_only).
    scr_rows = []
    for t in targets:
        pv, _ = data[("pulse", t)]
        sv = scr_data.get(t)
        if pv and sv is not None:
            med = float(np.median(pv))
            wins = sum(1 for x in pv if x > sv)
            scr_rows.append(f"| `{t}` | {sv:.2f} | {med:.2f} | {med - sv:+.2f} | {wins}/{len(pv)} |")
    if scr_rows:
        lines += ["", "## `pulse` vs `screen_only` (GP evolution gain over Horner seeds)", "",
                  "| Target | `screen_only` | `pulse` Med | ΔMed | `pulse > screen_only` |",
                  "|---|---:|---:|---:|---:|"] + scr_rows

    # PULSE screening & halving diagnostics across seeds.
    pdiag = []
    for t in targets:
        pv, st = data[("pulse", t)]
        if not pv or not st:
            continue
        win = f"{HIGH_ACC_CMIN.get(t, 7)}..{_target_cmax(t)}"
        sc_t = float(np.median([s.get("screen_seconds", np.nan) for s in st]))
        port_m = float(np.median([s.get("portfolio_size", np.nan) for s in st]))
        pf_m = float(np.median([s.get("predicted_flat_hv", np.nan) for s in st]))
        pu_m = float(np.median([s.get("predicted_union_hv", np.nan) for s in st]))
        kpos = sum(1 for s in st if s.get("final_survivor_k", 0) > 0)
        seeded = sum(1 for s in st if s.get("final_survivor_seeded", 0) > 0)
        pdiag.append(
            f"| `{t}` | {win} | {sc_t:.1f}s | {port_m:.1f} | {pf_m:.2f} | {pu_m:.2f} "
            f"| {kpos}/{len(st)} | {seeded}/{len(st)} | {float(np.median(pv)):.2f} |"
        )
    if pdiag:
        lines += ["", "## `pulse`: median screening stats, final survivor k>0 rate, realized HV", "",
                  "| Target | window | screen | portfolio | pred_flat | pred_union | final k>0 | seeded | realized Med |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"] + pdiag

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
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".md.tmp")
    tmp_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _safe_replace(tmp_out, out_path)
    print(f"[report] {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=sorted(PHASES) + ["screen_only", "all"], default="main")
    ap.add_argument("--arms", nargs="+", choices=sorted(ARMS), default=None)
    ap.add_argument("--targets", nargs="+", default=None)
    ap.add_argument("--seed0", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--budget", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=1, help="concurrent searches; keep 1 for clean wall-clock budgets")
    ap.add_argument("--out", default=None, help="custom report markdown path")
    ap.add_argument("--no-report", action="store_true", help="skip rewriting summary markdown (useful for quick diagnostic slices)")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    out_md = Path(a.out) if a.out else (RESULTS_DIR / f"SUMMARY_SEARCH_TECHNIQUES_{a.budget}s.md")
    if not a.report_only:
        phases = list(PHASES) if a.phase == "all" else ([] if a.phase == "screen_only" else [a.phase])
        try:
            if a.phase in ("screen_only", "all"):
                scr_targets = a.targets or MAIN_TARGETS
                for i, tgt in enumerate(scr_targets, 1):
                    print(f"[screen_only {i}/{len(scr_targets)}] {_run_screen_only(tgt, a.budget, a.workers)}", flush=True)
            if phases:
                tasks = []
                for ph in phases:
                    arms, tgts = PHASES[ph]
                    arms = a.arms or arms
                    tgts = a.targets or tgts
                    # seed-major order: every arm/target gets its first seeds early
                    tasks += [(arm, t, s) for s in seeds for t in tgts for arm in arms]
                print(f"{len(tasks)} runs scheduled", flush=True)
                if a.jobs <= 1:
                    for i, (arm, t, s) in enumerate(tasks, 1):
                        try:
                            print(f"[{i}/{len(tasks)}] {_run_one(arm, t, s, a.budget, a.workers)}", flush=True)
                        except KeyboardInterrupt:
                            raise
                        except Exception as exc:
                            print(f"[{i}/{len(tasks)}] ERROR: {exc}", flush=True)
                        if not a.no_report and i % 10 == 0:
                            try:
                                build_report(a.budget, seeds, out_md, a.workers)
                            except Exception as exc:
                                print(f"[report-warn] {exc}", flush=True)
                else:
                    from concurrent.futures import TimeoutError as FuturesTimeout
                    ex = ThreadPoolExecutor(max_workers=a.jobs)
                    futs = [ex.submit(_run_one, arm, t, s, a.budget, a.workers) for arm, t, s in tasks]
                    try:
                        for i, f in enumerate(futs, 1):
                            while True:
                                try:
                                    res = f.result(timeout=0.5)
                                    print(f"[{i}/{len(futs)}] {res}", flush=True)
                                    break
                                except FuturesTimeout:
                                    continue
                                except KeyboardInterrupt:
                                    raise
                                except Exception as exc:
                                    print(f"[{i}/{len(futs)}] ERROR: {exc}", flush=True)
                                    break
                            if not a.no_report and i % 10 == 0:
                                build_report(a.budget, seeds, out_md, a.workers)
                        ex.shutdown(wait=True)
                    except KeyboardInterrupt:
                        print("\n[interrupted] cancelling queued runs and saving partial report...", flush=True)
                        ex.shutdown(wait=False, cancel_futures=True)
                        raise
        except KeyboardInterrupt:
            print("\n[interrupted] saving partial report...", flush=True)
    if not a.no_report:
        build_report(a.budget, seeds, out_md, a.workers)


if __name__ == "__main__":
    main()
