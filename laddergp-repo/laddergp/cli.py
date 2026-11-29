"""Command-line interface for LadderGP."""
import argparse
import numpy as np
from .targets import TARGETS
from .benchmarks import table1, table2
from .search import search
from .fitting import max_ulp_error
from .plots import make_plots, plot_pareto, save_combined_fronts, save_seed_front
from .selftest import run_tests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tests", "table1", "table2", "search", "plot", "pareto"])
    ap.add_argument("--target", default="exp2"); ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--budget", type=float, default=60); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default="figs"); ap.add_argument("--recompute", action="store_true", help="plot: recompute Table 1 (slow)")
    ap.add_argument("--front-file", default=None, help="plot/pareto: use a recorded front JSON instead of running search")
    ap.add_argument("--plot-seeds", action="store_true", help="search: save a PNG and JSON front after each seed")
    ap.add_argument("--seeds", type=int, default=1, help="independent search runs; report per-seed and median HV")
    ap.add_argument("--kmax", type=int, default=5)
    ap.add_argument("--no-amp", action="store_true", help="ablation: K=0 (AutoNumerics-Zero space)")
    ap.add_argument("--no-race", action="store_true"); ap.add_argument("--no-fp", action="store_true")
    a = ap.parse_args()
    if a.cmd == "tests": run_tests()
    elif a.cmd == "table1": table1(a.kmax)
    elif a.cmd == "table2": table2()
    elif a.cmd == "pareto":
        print("saved", plot_pareto(a.outdir, a.budget if a.budget != 60 else 40, a.seed or 1, a.front_file))
    elif a.cmd == "plot":
        for f in make_plots(a.outdir, a.recompute, a.budget if a.budget != 60 else 40, a.seed or 1, a.front_file): print("saved", f)
    else:
        if a.seeds < 1:
            ap.error("--seeds must be at least 1")
        hvs = []
        seed_runs = []
        for run in range(a.seeds):
            run_seed = a.seed + run
            arch, st = search(TARGETS[a.target], K=0 if a.no_amp else a.K, budget_s=a.budget, seed=run_seed,
                              use_racing=not a.no_race, use_fingerprint=not a.no_fp,
                              fixed_identity_amp=a.no_amp)
            hv = arch.hypervolume(12); hvs.append(hv)
            seed_front = arch.front()
            seed_archive = [(c, best[0]) for c, best in arch.best.items()]
            seed_runs.append({"seed": run_seed, "hypervolume": hv,
                              "front": seed_front, "archive": seed_archive})
            print(f"\n=== seed {run_seed} ===")
            print("stats:", st)
            pb_calls = st["pullback_calls"]
            pb_square = st["pullback_square_calls"]
            if pb_calls:
                print("pullback:",
                      f"{st['pullback_success']}/{pb_calls} success "
                      f"({100 * st['pullback_success'] / pb_calls:.1f}%), "
                      f"{st['pullback_failure']} failure")
            if pb_square:
                print("pullback y*y:",
                      f"{st['pullback_square_success']}/{pb_square} success "
                      f"({100 * st['pullback_square_success'] / pb_square:.1f}%), "
                      f"{st['pullback_square_failure']} failure")
            print("front (ops, sampled max err):")
            for c, e in arch.front():
                _, ind, k = arch.best[c]
                print(f"  {c:>3}  {e:.2e}   (|C|={ind.core.cost()}, |A|={ind.amp.cost()}, k={k})")
            print("discrete hypervolume (cmax=12, quality reference a=0):", round(hv, 2))
            if a.plot_seeds:
                json_path, pareto_path, search_path = save_seed_front(
                    a.outdir, a.target, run_seed, seed_front, hv, seed_archive)
                print("saved seed front:", pareto_path, search_path)
            if not seed_front:
                continue
            c = seed_front[-1][0]; _, ind, k = arch.best[c]
            rp = next(r for r in ind.ray if r.k == k)
            sample_ulp = max_ulp_error(ind.core, ind.amp, rp.theta, rp.betas,
                                       TARGETS[a.target].test(), TARGETS[a.target])
            if sample_ulp is None:
                print("float32 ULP metric: not reported for an absolute-error target")
            else:
                print(f"sampled float32 max target-ULP error (not certified): {sample_ulp:.3g}")
            ind.core.set_consts(rp.theta)
            if k > 0 and len(rp.betas): ind.amp.set_consts(rp.betas[0])
            print("\nbest core:\n" + ind.core.to_code("core"), "\namplifier:\n" + ind.amp.to_code("amp", "y"),
                  f"\nk={k} per-rung betas={rp.betas}")
        if hvs:
            print("\nAcross seeds: median discrete hypervolume =", float(np.median(hvs)),
                  "; IQR =", tuple(float(v) for v in np.percentile(hvs, [25, 75])))
        if a.plot_seeds and seed_runs:
            paths = save_combined_fronts(a.outdir, a.target, seed_runs)
            print("saved combined fronts:", *paths)
