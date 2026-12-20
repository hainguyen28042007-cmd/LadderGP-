"""Command-line interface for LadderGP."""
import argparse
import json
import math
import os
import sys
import numpy as np
from .targets import HIGH_ACC_CMIN, TARGETS
from .benchmarks import discrete_hv_from_points, paper_front, paper_table, table1, table2
from .search import SEARCH_MODES, search
from .plots import make_plots, plot_pareto, save_combined_fronts, save_seed_front
from .selftest import run_tests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tests", "paper", "table1", "table2", "search", "plot", "pareto"])
    ap.add_argument("--target", default="exp2", help="target name (or 'all' for 'paper' command)")
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--LA", type=int, default=3, help="max integer operation cost for Amplifier DAG")
    ap.add_argument("--budget", type=float, default=60); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default="figs"); ap.add_argument("--recompute", action="store_true", help="plot: recompute Table 1 (slow)")
    ap.add_argument("--front-file", default=None, help="plot/pareto: use a recorded front JSON instead of running search")
    ap.add_argument("--plot-seeds", action="store_true", help="search: save a PNG and JSON front after each seed")
    ap.add_argument("--seeds", type=int, default=1, help="independent search runs; report per-seed and median HV")
    ap.add_argument("--kmax", type=int, default=5)
    ap.add_argument("--cmax", type=int, default=16, help="max integer operation cost for search & discrete hypervolume")
    ap.add_argument("--cmin", type=int, default=None, help="min operation cost for high-accuracy window HV (default: Paper range)")
    ap.add_argument("--workers", type=int, default=1, help="parallel worker processes for search (0 = all CPU cores)")
    ap.add_argument("--no-mp", action="store_true", help="paper: skip 60-digit mpmath evaluation")
    ap.add_argument("--mode", choices=SEARCH_MODES + ("pulse",), default="zero-knowledge",
                    help="search mode: zero-knowledge (default), theory-guided, or no-amp (K=0 baseline)")
    ap.add_argument("--no-amp", action="store_true", help="shorthand for --mode no-amp (K=0 AutoNumerics-Zero space)")
    ap.add_argument("--resume", action="store_true", help="search: skip seeds whose saved front JSON already exists in outdir/seed_fronts")
    ap.add_argument("--no-race", action="store_true"); ap.add_argument("--no-fp", action="store_true")
    ap.add_argument("--no-pullback", action="store_true", help="ablation: disable pull-back warm starts A^{-k}(g)")
    ap.add_argument("--no-lawson", action="store_true", help="ablation: disable Lawson minimax reweighting (LM least-squares only)")
    ap.add_argument("--no-lm", action="store_true", help="ablation: replace analytical-Jacobian LM with derivative-free Powell")
    ap.add_argument("--opt", choices=["lm", "powell", "cmaes"], default="lm",
                    help="inner constant optimizer: lm (default), powell, or cmaes (AN0-style baseline)")
    ap.add_argument("--precision", choices=["f64", "dd"], default="f64",
                    help="arithmetic precision: f64 (standard float64) or dd (106-bit double-double polish & unseen eval)")
    ap.add_argument("--aos", action="store_true",
                    help="search: adaptive operator selection (Adaptive Pursuit) over variation streams, rewarded by HV gain per eval-second")
    ap.add_argument("--lazy-lawson", action="store_true",
                    help="search: plain LM during search, Lawson minimax polish only on rungs that can enter the archive")
    ap.add_argument("--stagnation", type=float, default=None, metavar="SEC",
                    help="search: inject random immigrants and reset AOS after SEC seconds without archive-HV gain")
    ap.add_argument("--portfolio", type=int, default=4, help="pulse: number of ladders in the portfolio (incl. flat)")
    ap.add_argument("--no-screen", action="store_true", help="pulse ablation: flat ladder only (no pull-back screening)")
    ap.add_argument("--no-halving", action="store_true", help="pulse ablation: equal budget split instead of successive halving")
    ap.add_argument("--no-seeds", action="store_true", help="pulse ablation: start every ladder from the empty program")
    ap.add_argument("--ray", action="store_true", help="pulse-ray: keep screened amplifier A fixed and evaluate/evolve across free rung rays k=1..K_max")
    ap.add_argument("--post-ray", action="store_true", help="control: run flat GP then apply screened amplifier ray post-hoc")
    ap.add_argument("--oracle-amp", choices=["y2"], default=None, help="control: bypass screening and provide oracle amplifier y^2")
    ap.add_argument("--seed-style", choices=["horner", "cf", "both"], default="horner",
                    help="pulse surrogate seed core realization: horner (default), cf (Euclidean continued fraction), or both")
    ap.add_argument("--max-evals", type=int, default=None, help="pulse: deterministic evaluation-count budget")
    ap.add_argument("--snapshots", default=None,
                    help="comma-separated elapsed-second checkpoints to snapshot archive HV on unseen test (e.g. 60,150,300,600,900,1200)")
    a = ap.parse_args()
    if a.no_lm and a.opt == "lm":
        a.opt = "powell"
    if a.no_amp:
        if a.mode not in ("zero-knowledge", "no-amp"):
            ap.error(f"cannot combine --no-amp with --mode {a.mode}")
        a.mode = "no-amp"
    if a.cmd == "tests":
        run_tests()
    elif a.cmd == "paper":
        tgt = "all" if "--target" not in sys.argv else a.target
        if tgt != "all" and tgt not in TARGETS:
            ap.error(f"unknown target {tgt!r}; choose 'all' or one of {list(TARGETS)}")
        paper_table(tgt, cmax=a.cmax, use_mp=not a.no_mp)
    elif a.cmd == "table1":
        table1(a.kmax)
    elif a.cmd == "table2":
        table2()
    elif a.cmd == "pareto":
        print("saved", plot_pareto(a.outdir, a.budget if a.budget != 60 else 40, a.seed or 1, a.front_file, mode=a.mode))
    elif a.cmd == "plot":
        for f in make_plots(a.outdir, a.recompute, a.budget if a.budget != 60 else 40, a.seed or 1, a.front_file, mode=a.mode):
            print("saved", f)
    else:
        if a.target not in TARGETS:
            ap.error(f"unknown target {a.target!r}; choose one of {list(TARGETS)}")
        if a.seeds < 1:
            ap.error("--seeds must be at least 1")
        tg = TARGETS[a.target]
        cmin_hi = a.cmin if a.cmin is not None else HIGH_ACC_CMIN.get(a.target, 7)
        cmax_hi = max(a.cmax, cmin_hi)
        # Evaluate published Paper reference front on the exact same 100k unseen test set U!
        ref_pts = paper_front(a.target, n_test=100_001, unseen=True)
        ref_by_cost = dict(ref_pts)
        ref_hv_full = discrete_hv_from_points(ref_pts, a.cmax, cmin=1) if ref_pts else None
        ref_hv_high = discrete_hv_from_points(ref_pts, cmax_hi, cmin=cmin_hi) if ref_pts else None

        n_workers = (os.cpu_count() or 1) if a.workers == 0 else max(1, a.workers)
        snap_times = ([float(v.strip()) for v in a.snapshots.split(",") if v.strip()]
                      if a.snapshots else None)
        dd_u_grid = None
        if a.precision == "dd":
            from .dd import get_dd_unseen
            dd_u_grid = get_dd_unseen(tg, 100_001)
        hvs_full, hvs_high = [], []
        seed_runs = []
        for run in range(a.seeds):
            run_seed = a.seed + run
            seed_json = os.path.join(a.outdir, "seed_fronts", f"{a.target}_seed_{run_seed:03d}_front.json")
            if a.resume and os.path.exists(seed_json):
                with open(seed_json, "r", encoding="utf-8") as fh:
                    rec = json.load(fh)
                hv_full = float(rec["hypervolume"])
                hv_high = float(rec.get("hypervolume_high", hv_full))
                hvs_full.append(hv_full)
                hvs_high.append(hv_high)
                seed_runs.append({
                    "seed": int(rec.get("seed", run_seed)),
                    "hypervolume": hv_full,
                    "hypervolume_high": hv_high,
                    "front": [tuple(pt) for pt in rec["front"]],
                    "archive": [tuple(pt) for pt in rec.get("archive", rec["front"])],
                })
                print(f"\n=== seed {run_seed} (resumed from {seed_json}) === HV({cmin_hi}..{cmax_hi})={hv_high:.2f}")
                continue
            if a.mode == "pulse":
                from .pulse import pulse_search
                arch, st = pulse_search(tg, budget_s=a.budget, seed=run_seed, workers=n_workers,
                                        cmax=cmax_hi, cmin=cmin_hi, K=a.K, LA=a.LA,
                                        portfolio_size=a.portfolio, use_screen=not a.no_screen,
                                        use_halving=not a.no_halving, use_seeds=not a.no_seeds,
                                        lazy_lawson=not a.no_lawson, precision=a.precision,
                                        use_ray=a.ray, use_post_ray=a.post_ray,
                                        oracle_amp=a.oracle_amp, seed_style=a.seed_style,
                                        max_evals=a.max_evals, snapshot_times=snap_times)
            else:
                arch, st = search(tg, K=a.K, LA=a.LA, budget_s=a.budget, seed=run_seed,
                                  use_racing=not a.no_race, use_fingerprint=not a.no_fp,
                                  use_pullback=not a.no_pullback, use_lawson=not a.no_lawson,
                                  use_lm=not a.no_lm, opt=a.opt, precision=a.precision,
                                  mode=a.mode, workers=n_workers, max_total_ops=cmax_hi,
                                  snapshot_times=snap_times, aos=a.aos,
                                  lazy_lawson=a.lazy_lawson, stagnation_s=a.stagnation)
            # Final evaluation on dense 100,001-point unseen test set U (Paper Appendix A.10).
            unseen_best, unseen_front = arch.evaluate_unseen(
                tg, n_test=100_001, precision=a.precision, dd_unseen_grid=dd_u_grid
            )
            unseen_archive = [(c, entry[0]) for c, entry in unseen_best.items()]
            hv_full = discrete_hv_from_points(unseen_archive, a.cmax, cmin=1)
            hv_high = discrete_hv_from_points(unseen_archive, cmax_hi, cmin=cmin_hi)
            front_f64, hv_high_f64 = None, None
            if a.precision == "dd":
                ub64, front_f64 = arch.evaluate_unseen(tg, n_test=100_001, precision="f64")
                hv_high_f64 = discrete_hv_from_points([(c, v[0]) for c, v in ub64.items()],
                                                      cmax_hi, cmin=cmin_hi)
            hvs_full.append(hv_full)
            hvs_high.append(hv_high)
            seed_runs.append({
                "seed": run_seed,
                "hypervolume": hv_full,
                "hypervolume_high": hv_high,
                "front": unseen_front,
                "archive": unseen_archive,
            })

            print(f"\n=== seed {run_seed} (mode={a.mode}) ===")
            print("stats:", st)
            print("first threshold attainment (seconds, min cost):", st["milestone_seconds"])
            pb_calls = st["pullback_calls"]
            if pb_calls:
                print("pullback:",
                      f"{st['pullback_success']}/{pb_calls} success "
                      f"({100 * st['pullback_success'] / pb_calls:.1f}%), "
                      f"{st['pullback_failure']} failure")
            print("\nPareto front on unseen 100k test set U (Paper metric: accuracy = -log10 max error):")
            print(f"  {'ops':>3}  {'unseen_err':>10}  {'digits':>7}  {'paper_dig':>9}  {'delta':>7}  structure")
            front_structures = []
            for c, e in unseen_front:
                _, ind, k = unseen_best[c]
                rp_c = next((r for r in ind.ray if r.k == k), None)
                c_copy = ind.core.copy()
                a_copy = ind.amp.copy()
                if rp_c is not None and len(rp_c.theta) == c_copy.n_consts():
                    c_copy.set_consts(rp_c.theta)
                if rp_c is not None and k > 0 and len(rp_c.betas) and a_copy.n_consts():
                    a_copy.set_consts(rp_c.betas[-1])
                front_structures.append({
                    "ops": int(c),
                    "error": float(e),
                    "core_ops": int(ind.core.cost()),
                    "amp_ops": int(ind.amp.cost()),
                    "k": int(k),
                    "core_code": c_copy.to_code("core"),
                    "amp_code": a_copy.to_code("amp", "y"),
                })
                dig = -math.log10(e) if e > 0 and math.isfinite(e) else 0.0
                p_err = ref_by_cost.get(c)
                if p_err is not None and p_err > 0:
                    p_dig = -math.log10(p_err)
                    p_str, d_str = f"{p_dig:9.2f}", f"{dig - p_dig:+7.2f}"
                else:
                    p_str, d_str = f"{'-':>9}", f"{'-':>7}"
                print(f"  {c:>3}  {e:>10.2e}  {dig:>7.2f}  {p_str}  {d_str}  "
                      f"(|C|={ind.core.cost()}, |A|={ind.amp.cost()}, k={k})")

            hi_note = f" (Paper HV={ref_hv_high:.2f})" if ref_hv_high is not None else ""
            full_note = f" (Paper HV={ref_hv_full:.2f}*)" if ref_hv_full is not None else ""
            print(f"High-accuracy window HV({cmin_hi}..{cmax_hi}): {hv_high:.2f}{hi_note}")
            if hv_high_f64 is not None:
                print(f"Float64 evaluation   HV({cmin_hi}..{cmax_hi}): {hv_high_f64:.2f}")
            print(f"Full-range discrete  HV(1..{a.cmax}): {hv_full:.2f}{full_note}")
            if ref_pts and min(c for c, _ in ref_pts) > 1:
                print(f"  *Note: Paper only prints {a.target} programs from {min(c for c, _ in ref_pts)} ops upward; "
                      f"use HV({cmin_hi}..{cmax_hi}) for like-for-like window comparison.")

            best_prog = None
            if unseen_front:
                c_best, e_best = unseen_front[-1]
                _, ind, k = unseen_best[c_best]
                rp = next(r for r in ind.ray if r.k == k)
                ind.core.set_consts(rp.theta)
                if k > 0 and len(rp.betas):
                    ind.amp.set_consts(rp.betas[-1])
                core_code = ind.core.to_code("core")
                amp_code = ind.amp.to_code("amp", "y")
                best_prog = {
                    "ops": int(c_best),
                    "error": float(e_best),
                    "core_ops": int(ind.core.cost()),
                    "amp_ops": int(ind.amp.cost()),
                    "k": int(k),
                    "precision": a.precision,
                    "theta": [float(v) for v in rp.theta],
                    "theta_lo": [float(v) for v in rp.theta_lo] if rp.theta_lo is not None else None,
                    "betas": [[float(b) for b in rung] for rung in rp.betas],
                    "betas_lo": [[float(b) for b in rung] for rung in rp.betas_lo] if rp.betas_lo is not None else None,
                    "core_code": core_code,
                    "amp_code": amp_code,
                }
            hv_snapshots = None
            raw_snaps = st.get("snapshot_archives") or {}
            if raw_snaps:
                hv_snapshots = {}
                for ts, s_arch in sorted(raw_snaps.items()):
                    s_best, s_front = s_arch.evaluate_unseen(
                        tg, n_test=100_001, precision=a.precision, dd_unseen_grid=dd_u_grid
                    )
                    s_arch_pts = [(c, entry[0]) for c, entry in s_best.items()]
                    s_hv_full = discrete_hv_from_points(s_arch_pts, a.cmax, cmin=1)
                    s_hv_high = discrete_hv_from_points(s_arch_pts, cmax_hi, cmin=cmin_hi)
                    t_key = str(int(ts) if float(ts).is_integer() else ts)
                    hv_snapshots[t_key] = {
                        "seconds": float(ts),
                        "hypervolume": float(s_hv_full),
                        "hypervolume_high": float(s_hv_high),
                        "front": [[int(c), float(e)] for c, e in s_front],
                    }
                print("unseen HV snapshots:",
                      {k: round(v["hypervolume_high"], 2) for k, v in hv_snapshots.items()})
            if a.plot_seeds:
                stats_summary = {str(sk): sv for sk, sv in st.items() if isinstance(sv, (int, float))}
                json_path, pareto_path, search_path = save_seed_front(
                    a.outdir, a.target, run_seed, unseen_front, hv_full, unseen_archive,
                    mode=a.mode, budget_s=a.budget, hv_high=hv_high,
                    cmin_high=cmin_hi, cmax=a.cmax,
                    front_structures=front_structures,
                    milestone_seconds=st.get("milestone_seconds"),
                    stats=stats_summary,
                    best_program=best_prog,
                    hv_snapshots=hv_snapshots,
                    front_f64=front_f64,
                    hv_high_f64=hv_high_f64)
                print("saved seed front:", pareto_path, search_path)
            if not best_prog:
                continue
            print("\nbest core:\n" + best_prog["core_code"],
                  "\namplifier:\n" + best_prog["amp_code"],
                  f"\nk={best_prog['k']} per-rung betas (inner->outer)={best_prog['betas']}")
        if hvs_full:
            print(f"\nAcross seeds: median HV({cmin_hi}..{cmax_hi}) =", round(float(np.median(hvs_high)), 2),
                  "; IQR =", tuple(round(float(v), 2) for v in np.percentile(hvs_high, [25, 75])))
            print(f"Across seeds: median HV(1..{a.cmax}) =", round(float(np.median(hvs_full)), 2),
                  "; IQR =", tuple(round(float(v), 2) for v in np.percentile(hvs_full, [25, 75])))
        if a.plot_seeds and seed_runs:
            paths = save_combined_fronts(a.outdir, a.target, seed_runs,
                                         mode=a.mode, budget_s=a.budget,
                                         cmin_high=cmin_hi, cmax=a.cmax)
            print("saved combined fronts:", *paths)
