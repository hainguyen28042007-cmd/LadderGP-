"""Plotting helpers for the recorded tables and search fronts."""
import json
import math
from .benchmarks import T1_RECORDED, COS_PAPER, exp2_refit, cos_ladder, paper_front
from .search import search
from .targets import TARGETS


def _load_recorded_front(front_file):
    with open(front_file, encoding="utf-8") as fh:
        data = json.load(fh)
    return [(int(cost), float(error)) for cost, error in data["front"]]


def save_seed_front(outdir, target_name, seed, front, hypervolume=None, archive=None,
                    *, mode=None, budget_s=None, hv_high=None, cmin_high=None, cmax=15,
                    front_structures=None, milestone_seconds=None, stats=None,
                    best_program=None, hv_snapshots=None, front_f64=None, hv_high_f64=None):
    """Save one seed's archive/front as JSON plus Paper-style accuracy & error PNGs."""
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seed_dir = os.path.join(outdir, "seed_fronts")
    os.makedirs(seed_dir, exist_ok=True)
    points = [(int(cost), float(error)) for cost, error in front]
    archive_points = points if archive is None else [(int(cost), float(error)) for cost, error in archive]
    stem = f"{target_name}_seed_{seed:03d}_front"
    json_path = os.path.join(seed_dir, stem + ".json")
    pareto_path = os.path.join(seed_dir, stem.replace("_front", "_pareto_front") + ".png")
    search_path = os.path.join(seed_dir, stem.replace("_front", "_search_front") + ".png")
    payload = {
        "target": target_name,
        "seed": int(seed),
        "mode": mode,
        "budget_seconds": None if budget_s is None else float(budget_s),
        "cmax": int(cmax),
        "hypervolume": None if hypervolume is None else float(hypervolume),
        "cmin_high": None if cmin_high is None else int(cmin_high),
        "hypervolume_high": None if hv_high is None else float(hv_high),
        "front": [[cost, error] for cost, error in points],
        "front_digits": [[cost, (-math.log10(error) if error > 0 and math.isfinite(error) else 0.0)]
                         for cost, error in points],
        "archive": [[cost, error] for cost, error in archive_points],
    }
    if front_structures is not None:
        payload["front_structures"] = front_structures
    if milestone_seconds is not None:
        payload["milestone_seconds"] = milestone_seconds
    if stats is not None:
        payload["stats"] = stats
    if best_program is not None:
        payload["best_program"] = best_program
    if hv_snapshots is not None:
        payload["hv_snapshots"] = hv_snapshots
    if front_f64 is not None:
        payload["front_f64"] = [[int(c), float(e)] for c, e in front_f64]
    if hv_high_f64 is not None:
        payload["hypervolume_high_f64"] = float(hv_high_f64)
    tmp_path = json_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    os.replace(tmp_path, json_path)

    kind_str = "rel." if TARGETS[target_name].kind == "rel" else "abs."
    ref_front = paper_front(target_name, n_test=100_001, unseen=True)
    if points:
        costs, errors = zip(*points)
        digits = [max(0.0, -math.log10(e)) if e > 0 and math.isfinite(e) else 0.0 for e in errors]
    else:
        costs, errors, digits = [], [], []

    # Plot 1: Paper-style Pareto front (operations vs accuracy digits = -log10(error), upward!)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    if ref_front:
        rc, re = zip(*ref_front)
        rd = [max(0.0, -math.log10(e)) for e in re]
        ax.plot(rc, rd, "^--", color="black", alpha=.8, label="AutoNumerics-Zero (published)")
    if costs:
        ax.step(list(costs) + [max(costs) + 0.5], digits + [digits[-1]], where="post", color="C0", alpha=.5)
        ax.plot(costs, digits, "o-", color="C0", label=f"LadderGP ({mode or 'search'})")
    ax.set_xlabel("number of operations")
    ax.set_ylabel(f"accuracy (digits, -log10 max {kind_str} error)")
    ax.set_title(f"{target_name}: accuracy Pareto front (seed {seed})")
    ax.grid(True, which="both", alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(pareto_path, dpi=150); plt.close(fig)

    # Plot 2: Log-error view with archive scatter
    ylabel = "max relative error" if TARGETS[target_name].kind == "rel" else "max absolute error"
    fig, ax = plt.subplots(figsize=(7, 4.5))
    if archive_points:
        ac, ae = zip(*archive_points)
        ax.semilogy(ac, ae, ".", color="lightgray", label="archive (best per cost)")
    if ref_front:
        rc, re = zip(*ref_front)
        ax.semilogy(rc, re, "^--", color="black", alpha=.75, label="AutoNumerics-Zero (published)")
    ax.semilogy(costs, errors, "o-", color="C0", label="Pareto front")
    ax.set_xlabel("operations"); ax.set_ylabel(ylabel)
    ax.set_title(f"{target_name}: search front for seed {seed}")
    ax.grid(True, which="both", alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(search_path, dpi=150); plt.close(fig)
    return json_path, pareto_path, search_path


def save_combined_fronts(outdir, target_name, seed_runs, *, mode=None, budget_s=None,
                         cmin_high=None, cmax=15):
    """Save the union archive/front and Paper-style accuracy plots across all seeds."""
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    combined_dir = os.path.join(outdir, "combined")
    os.makedirs(combined_dir, exist_ok=True)
    archive = [point for run in seed_runs for point in run["archive"]]
    front = pareto_filter(archive)
    ref_front = paper_front(target_name, n_test=100_001, unseen=True)
    payload = {
        "target": target_name,
        "mode": mode,
        "budget_seconds": None if budget_s is None else float(budget_s),
        "cmax": int(cmax),
        "cmin_high": None if cmin_high is None else int(cmin_high),
        "seed_count": len(seed_runs),
        "seeds": [run["seed"] for run in seed_runs],
        "hypervolumes": [run["hypervolume"] for run in seed_runs],
        "hypervolumes_high": [run.get("hypervolume_high") for run in seed_runs],
        "front": [[int(c), float(e)] for c, e in front],
        "front_digits": [[int(c), (-math.log10(e) if e > 0 and math.isfinite(e) else 0.0)]
                         for c, e in front],
        "paper_reference_front": [[int(c), float(e)] for c, e in ref_front],
    }
    json_path = os.path.join(combined_dir, f"{target_name}_{len(seed_runs)}seeds_front.json")
    tmp_path = json_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    os.replace(tmp_path, json_path)

    kind_str = "rel." if TARGETS[target_name].kind == "rel" else "abs."
    costs, errors = zip(*front) if front else ([], [])
    digits = [max(0.0, -math.log10(e)) if e > 0 and math.isfinite(e) else 0.0 for e in errors]
    pareto_path = os.path.join(combined_dir, f"{target_name}_{len(seed_runs)}seeds_pareto_front.png")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    if ref_front:
        rc, re = zip(*ref_front)
        rd = [max(0.0, -math.log10(e)) for e in re]
        ax.plot(rc, rd, "^--", color="black", alpha=.8, label="AutoNumerics-Zero (published)")
    if costs:
        ax.step(list(costs) + [max(costs) + 0.5], digits + [digits[-1]], where="post", color="C3", alpha=.5)
        ax.plot(costs, digits, "o-", color="C3", label=f"union front ({len(seed_runs)} seeds)")
    ax.set_xlabel("number of operations")
    ax.set_ylabel(f"accuracy (digits, -log10 max {kind_str} error)")
    ax.set_title(f"{target_name}: combined accuracy Pareto front ({len(seed_runs)} seeds)")
    ax.grid(True, which="both", alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(pareto_path, dpi=150); plt.close(fig)

    ylabel = "max relative error" if TARGETS[target_name].kind == "rel" else "max absolute error"
    search_path = os.path.join(combined_dir, f"{target_name}_{len(seed_runs)}seeds_search_front.png")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    if archive:
        ac, ae = zip(*archive)
        ax.semilogy(ac, ae, ".", color="lightgray", alpha=.35, label="all seed archives")
    if ref_front:
        rc, re = zip(*ref_front)
        ax.semilogy(rc, re, "^--", color="black", alpha=.75, label="AutoNumerics-Zero (published)")
    ax.semilogy(costs, errors, "o-", color="C3", label=f"union front ({len(seed_runs)} seeds)")
    ax.set_xlabel("operations"); ax.set_ylabel(ylabel)
    ax.set_title(f"{target_name}: combined search front ({len(seed_runs)} seeds)")
    ax.grid(True, which="both", alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(search_path, dpi=150); plt.close(fig)
    return json_path, pareto_path, search_path


def make_plots(outdir=".", recompute=False, search_budget=40, seed=1, front_file=None, mode="zero-knowledge"):
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    out = []
    # --- Table 1
    t1 = dict(T1_RECORDED)
    if recompute:
        for k in range(6):
            r = exp2_refit(k); t1[r["ops"]] = (r["closed"], r["refit"], t1[r["ops"]][2], t1[r["ops"]][3])
    ops = sorted(t1)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.semilogy(ops, [t1[o][0] for o in ops], "s--", color="gray", label="closed form (2)")
    ax.semilogy(ops, [t1[o][1] for o in ops], "o-", color="C0", label="refit (this code)")
    po = [o for o in ops if t1[o][2]]
    ax.semilogy(po, [t1[o][2] for o in po], "^-", color="C3", label="paper (proven bound)")
    ax.semilogy(ops, [t1[o][3] for o in ops], "x:", color="C2", label="proposal (refit)")
    ax.set_xlabel("operations (7 + k)"); ax.set_ylabel("max relative error")
    ax.set_title("2^x on (0,1]: core + k squarings"); ax.grid(True, which="both", alpha=.3); ax.legend()
    f = os.path.join(outdir, "fig_table1_exp2.png"); fig.tight_layout(); fig.savefig(f, dpi=150); plt.close(fig); out.append(f)
    # --- Table 2 (computed live, fast)
    ops2, lad, pol, pap = [], [], [], []
    for o, (m, k) in {7: (2, 1), 9: (3, 1), 11: (4, 1), 13: (5, 1)}.items():
        ops2.append(o); lad.append(cos_ladder(m, k)[1]); pol.append(cos_ladder(m + k, 0)[1]); pap.append(COS_PAPER[o])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.semilogy(ops2, pol, "s--", color="gray", label="polynomial only (k=0)")
    ax.semilogy(ops2, lad, "o-", color="C0", label="hand ladder (m,1)")
    ax.semilogy(ops2, pap, "^-", color="C3", label="paper evolved program")
    ax.set_xlabel("operations"); ax.set_ylabel("max absolute error"); ax.set_title("cos on [0, pi/2]")
    ax.grid(True, which="both", alpha=.3); ax.legend()
    f = os.path.join(outdir, "fig_table2_cos.png"); fig.tight_layout(); fig.savefig(f, dpi=150); plt.close(fig); out.append(f)
    # --- search front (runs a short search)
    if front_file:
        fr = _load_recorded_front(front_file)
        pts = fr
        front_label = "LadderGP seed 1 (1800s, recorded)"
        archive_label = "recorded front points"
    else:
        arch, st = search(TARGETS["exp2"], K=3, budget_s=search_budget, seed=seed, verbose=False, mode=mode)
        fr = arch.front()
        pts = [(c, e) for c, (e, _, _) in arch.best.items()]
        front_label = f"LadderGP front ({search_budget}s, seed {seed})"
        archive_label = "archive (best per cost)"
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.semilogy([c for c, _ in pts], [e for _, e in pts], ".", color="lightgray", label=archive_label)
    ax.semilogy([c for c, _ in fr], [e for _, e in fr], "o-", color="C0", label=front_label)
    pf_exp2 = paper_front("exp2")
    if pf_exp2:
        ax.semilogy([c for c, _ in pf_exp2], [e for _, e in pf_exp2], "^--", color="black", alpha=.75, label="paper f2..f10 (sampled f64)")
    pp = sorted((o, v[2]) for o, v in T1_RECORDED.items() if v[2])
    ax.semilogy([o for o, _ in pp], [v for _, v in pp], "^-", color="C3", label="paper f7..f10 (proven bound)")
    ax.set_xlabel("operations"); ax.set_ylabel("max relative error"); ax.set_title("Search from empty programs: 2^x")
    ax.grid(True, which="both", alpha=.3); ax.legend()
    f = os.path.join(outdir, "fig_search_front.png"); fig.tight_layout(); fig.savefig(f, dpi=150); plt.close(fig); out.append(f)
    return out

def pareto_filter(pts):
    """non-dominated (cost, err) points: no other point has cost <= and err <="""
    out, best = [], float("inf")
    for c, e in sorted(pts):
        if e < best: out.append((c, e)); best = e
    return out

def hv_area(front, c0, c1):
    """Discrete HV with accuracy reference zero on integer costs c0..c1."""
    tot = 0.0
    for c in range(c0, c1 + 1):
        v = [e for cc, e in front if cc <= c]
        accuracy = -math.log10(min(v)) if v and min(v) > 0 else 0.0
        tot += max(0.0, accuracy)
    return tot

def plot_pareto(outdir="figs", search_budget=40, seed=1, front_file=None, mode="zero-knowledge"):
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    recorded_front = _load_recorded_front(front_file) if front_file else None
    if recorded_front is None:
        arch, _ = search(TARGETS["exp2"], K=3, budget_s=search_budget, seed=seed, verbose=False, mode=mode)
        search_points = [(c, e) for c, (e, _, _) in arch.best.items() if c > 0]
        search_name = f"LadderGP search ({search_budget}s)"
    else:
        search_points = recorded_front
        search_name = "LadderGP seed 1 (1800s, recorded)"
    exp = {"paper (proven bound)": [(o, v[2]) for o, v in T1_RECORDED.items() if v[2]],
           "proposal (refit)": [(o, v[3]) for o, v in T1_RECORDED.items()],
           "this code, refit": [(o, v[1]) for o, v in T1_RECORDED.items()],
           search_name: search_points}
    cosd = {"paper evolved": list(COS_PAPER.items()), "hand ladder (m,1)": [], "polynomial only": []}
    for o, (m, k) in {7: (2, 1), 9: (3, 1), 11: (4, 1), 13: (5, 1)}.items():
        cosd["hand ladder (m,1)"].append((o, cos_ladder(m, k)[1])); cosd["polynomial only"].append((o, cos_ladder(m + k, 0)[1]))
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, data, title, yl in ((axs[0], exp, "2^x on (0,1]", "accuracy  -log10(max rel. error)"),
                                (axs[1], cosd, "cos on [0, pi/2]", "accuracy  -log10(max abs. error)")):
        for i, (name, pts) in enumerate(data.items()):
            fr = pareto_filter(pts)
            ax.scatter([c for c, _ in pts], [-math.log10(e) for _, e in pts], s=18, color=f"C{i}", alpha=.35)
            xs = [c for c, _ in fr]; ys = [-math.log10(e) for _, e in fr]
            ax.step(xs + [max(xs) + 0.5], ys + [ys[-1]], where="post", color=f"C{i}", label=name)
        ax.set_xlabel("operations"); ax.set_ylabel(yl); ax.set_title("Pareto front: " + title)
        ax.grid(True, alpha=.3); ax.legend(fontsize=8)
    f = os.path.join(outdir, "fig_pareto_front.png"); fig.tight_layout(); fig.savefig(f, dpi=150); plt.close(fig)
    print("Hypervolume (area under the accuracy envelope):")
    print("  2^x, ops 7..10:", {n: round(hv_area(pareto_filter(p), 7, 10), 1) for n, p in exp.items()})
    print("  cos, ops 7..13:", {n: round(hv_area(pareto_filter(p), 7, 13), 1) for n, p in cosd.items()})
    return f
