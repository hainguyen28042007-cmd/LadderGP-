"""Command-line interface for LadderGP."""
import argparse
import numpy as np
from .targets import TARGETS
from .benchmarks import discrete_hv_from_points, paper_front, paper_table, table1, table2
from .search import SEARCH_MODES, search
from .plots import make_plots, plot_pareto, save_combined_fronts, save_seed_front
from .selftest import run_tests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tests", "paper", "table1", "table2", "search", "plot", "pareto"])
    ap.add_argument("--target", default="exp2", help="target name (or 'all' for 'paper' command)")
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--budget", type=float, default=60); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default="figs"); ap.add_argument("--recompute", action="store_true", help="plot: recompute Table 1 (slow)")
    ap.add_argument("--front-file", default=None, help="plot/pareto: use a recorded front JSON instead of running search")
    ap.add_argument("--plot-seeds", action="store_true", help="search: save a PNG and JSON front after each seed")
    ap.add_argument("--seeds", type=int, default=1, help="independent search runs; report per-seed and median HV")
    ap.add_argument("--kmax", type=int, default=5)
    ap.add_argument("--cmax", type=int, default=12, help="max integer operation cost for discrete hypervolume")
    ap.add_argument("--workers", type=int, default=1, help="parallel worker processes for search (0 = all CPU cores)")
    ap.add_argument("--no-mp", action="store_true", help="paper: skip 60-digit mpmath evaluation")
    ap.add_argument("--mode", choices=SEARCH_MODES, default="zero-knowledge",
                    help="search mode: zero-knowledge (default), theory-guided, or no-amp (K=0 baseline)")
    ap.add_argument("--no-amp", action="store_true", help="shorthand for --mode no-amp (K=0 AutoNumerics-Zero space)")
    ap.add_argument("--no-race", action="store_true"); ap.add_argument("--no-fp", action="store_true")
    a = ap.parse_args()
    if a.no_amp:
        if a.mode not in ("zero-knowledge", "no-amp"):
            ap.error(f"cannot combine --no-amp with --mode {a.mode}")
        a.mode = "no-amp"
    if a.cmd == "tests": run_tests()
    elif a.cmd == "paper":
        tgt = "all" if "--target" not in __import__("sys").argv else a.target
        if tgt != "all" and tgt not in TARGETS:
            ap.error(f"unknown target {tgt!r}; choose 'all' or one of {list(TARGETS)}")
        paper_table(tgt, cmax=a.cmax, use_mp=not a.no_mp)
    elif a.cmd == "table1": table1(a.kmax)
    elif a.cmd == "table2": table2()
    elif a.cmd == "pareto":
        print("saved", plot_pareto(a.outdir, a.budget if a.budget != 60 else 40, a.seed or 1, a.front_file, mode=a.mode))
    elif a.cmd == "plot":
        for f in make_plots(a.outdir, a.recompute, a.budget if a.budget != 60 else 40, a.seed or 1, a.front_file, mode=a.mode): print("saved", f)
    else:
        if a.target not in TARGETS:
            ap.error(f"unknown target {a.target!r}; choose one of {list(TARGETS)}")
        if a.seeds < 1:
            ap.error("--seeds must be at least 1")
        ref_pts = paper_front(a.target)
        ref_hv = discrete_hv_from_points(ref_pts, a.cmax) if ref_pts else None
        n_workers = (__import__("os").cpu_count() or 1) if a.workers == 0 else max(1, a.workers)
        hvs = []
        seed_runs = []
        for run in range(a.seeds):
            run_seed = a.seed + run
            arch, st = search(TARGETS[a.target], K=a.K, budget_s=a.budget, seed=run_seed,
                              use_racing=not a.no_race, use_fingerprint=not a.no_fp,
                              mode=a.mode, workers=n_workers)
            hv = arch.hypervolume(a.cmax); hvs.append(hv)
            seed_front = arch.front()
            seed_archive = [(c, best[0]) for c, best in arch.best.items()]
            seed_runs.append({"seed": run_seed, "hypervolume": hv,
                              "front": seed_front, "archive": seed_archive})
            print(f"\n=== seed {run_seed} (mode={a.mode}) ===")
            print("stats:", st)
            print("first threshold attainment (seconds, min cost):",
                  st["milestone_seconds"])
            pb_calls = st["pullback_calls"]
            if pb_calls:
                print("pullback:",
                      f"{st['pullback_success']}/{pb_calls} success "
                      f"({100 * st['pullback_success'] / pb_calls:.1f}%), "
                      f"{st['pullback_failure']} failure")
            print("front (ops, sampled max err):")
            for c, e in arch.front():
                _, ind, k = arch.best[c]
                print(f"  {c:>3}  {e:.2e}   (|C|={ind.core.cost()}, |A|={ind.amp.cost()}, k={k})")
            ref_note = f" (published paper f64 reference HV={ref_hv:.2f})" if ref_hv is not None else ""
            print(f"discrete hypervolume (cmax={a.cmax}, quality reference a=0):", round(hv, 2), ref_note)
            if a.plot_seeds:
                json_path, pareto_path, search_path = save_seed_front(
                    a.outdir, a.target, run_seed, seed_front, hv, seed_archive,
                    mode=a.mode, budget_s=a.budget)
                print("saved seed front:", pareto_path, search_path)
            if not seed_front:
                continue
            c = seed_front[-1][0]; _, ind, k = arch.best[c]
            rp = next(r for r in ind.ray if r.k == k)
            ind.core.set_consts(rp.theta)
            if k > 0 and len(rp.betas): ind.amp.set_consts(rp.betas[0])
            print("\nbest core:\n" + ind.core.to_code("core"), "\namplifier:\n" + ind.amp.to_code("amp", "y"),
                  f"\nk={k} per-rung betas={rp.betas}")
        if hvs:
            print("\nAcross seeds: median discrete hypervolume =", float(np.median(hvs)),
                  "; IQR =", tuple(float(v) for v in np.percentile(hvs, [25, 75])))
        if a.plot_seeds and seed_runs:
            paths = save_combined_fronts(a.outdir, a.target, seed_runs,
                                         mode=a.mode, budget_s=a.budget)
            print("saved combined fronts:", *paths)
