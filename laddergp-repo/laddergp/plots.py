"""Plotting helpers for the recorded tables and search fronts."""
import json
import math
from .benchmarks import T1_RECORDED, COS_PAPER, exp2_refit, cos_ladder
from .search import search
from .targets import TARGETS


def _load_recorded_front(front_file):
    with open(front_file, encoding="utf-8") as fh:
        data = json.load(fh)
    return [(int(cost), float(error)) for cost, error in data["front"]]


def make_plots(outdir=".", recompute=False, search_budget=40, seed=1, front_file=None):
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
        arch, st = search(TARGETS["exp2"], K=3, budget_s=search_budget, seed=seed, verbose=False)
        fr = arch.front()
        pts = [(c, e) for c, (e, _, _) in arch.best.items()]
        front_label = f"LadderGP front ({search_budget}s, seed {seed})"
        archive_label = "archive (best per cost)"
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.semilogy([c for c, _ in pts], [e for _, e in pts], ".", color="lightgray", label=archive_label)
    ax.semilogy([c for c, _ in fr], [e for _, e in fr], "o-", color="C0", label=front_label)
    pp = sorted((o, v[2]) for o, v in T1_RECORDED.items() if v[2])
    ax.semilogy([o for o, _ in pp], [v for _, v in pp], "^-", color="C3", label="paper front (proven bound)")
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

def plot_pareto(outdir="figs", search_budget=40, seed=1, front_file=None):
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    recorded_front = _load_recorded_front(front_file) if front_file else None
    if recorded_front is None:
        arch, _ = search(TARGETS["exp2"], K=3, budget_s=search_budget, seed=seed, verbose=False)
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
