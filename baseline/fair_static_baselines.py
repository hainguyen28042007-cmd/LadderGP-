"""Fair static & equal-budget (300s) polish baselines for GECCO 2027 (P0-3).

Implements two standalone baselines in baseline/ (zero edits to proposed/laddergp/):
  1. full_nm     : Sweeps the full (n, m) rational-to-CF surrogate grid across all
                   portfolio amplifiers and k = 0..K_max, with full LM+Lawson
                   minimax fitting (and dd_polish when precision == "dd").
  2. polish_300s : Starts from full_nm and spends the remaining 300s wall-clock
                   budget doing multi-restart LM + Lawson + jitter hill-climbing
                   on the screened CF+S&S structures (no GP structural search).

Usage:
  python baseline/fair_static_baselines.py --mode full_nm --targets exp2_wide exp2 --precision f64
  python baseline/fair_static_baselines.py --mode polish_300s --targets exp2_wide --precision f64 --budget 300
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "proposed"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from laddergp.benchmarks import discrete_hv_from_points
from laddergp.fitting import fit_minimax, max_err
from laddergp.screen import (
    _cheb_vander,
    _fit_rational,
    _pullback_dd,
    _cheb_vander_dd,
    _dd_lstsq_mgs,
    _dd_sum_axis,
    _err,
    compose_ladder,
    enumerate_amplifiers,
    screen,
    seed_cores_for_entry,
    select_ray_portfolio,
)
from laddergp.search import Archive, Individual, RayPoint, _init_worker_env
from laddergp.targets import HIGH_ACC_CMIN, TARGETS


EXTENDED_NM = (
    [(n, 0) for n in range(0, 11)]
    + [(n, m) for n in range(1, 8) for m in range(1, 6) if n + m <= 11]
)


def _generate_surrogate_cores(tg, amp, betas, k, cmax, precision, seed_style="cf"):
    """Fit all extended (n, m) rational surrogates on pullback target and convert to CF cores."""
    lo, hi = tg.lo, tg.hi
    n_nodes = 160 if precision == "dd" else 220
    # Chebyshev nodes on [lo, hi]
    idx = np.arange(n_nodes)
    t_cheb = np.cos((2 * idx + 1) * np.pi / (2 * n_nodes))
    x = 0.5 * (lo + hi) + 0.5 * (hi - lo) * t_cheb
    g = tg.g(x)

    if k == 0:
        h = g.copy()
        w = np.ones_like(x)
    else:
        # Pullback in f64; for dd we still generate rational coefficients cleanly via f64 pullback
        # and then refine in dd_polish below.
        from laddergp.screen import _pullback_and_weight
        h, w = _pullback_and_weight(amp, betas, g, x, tg.kind)
        if h is None:
            return []

    vars_to_try = [("x", x, 0)]
    if tg.even_sym:
        vars_to_try.append(("x2", x * x, 1))
    if tg.odd_sym:
        vars_to_try.append(("x_x2", x * x, 2))

    cores = []
    for var_name, u, extra_ops in vars_to_try:
        u_lo, u_hi = float(np.min(u)), float(np.max(u))
        span = u_hi - u_lo
        if span <= 1e-15:
            continue
        tu = (2.0 * u - (u_lo + u_hi)) / span
        target_h = h / np.where(np.abs(x) > 1e-12, x, 1.0) if var_name == "x_x2" else h
        w_eff = w * (np.abs(x) if var_name == "x_x2" else 1.0)

        for n, m in EXTENDED_NM:
            if n + m == 0:
                continue
            # Rough op budget check before fitting
            if (n + m) + k * amp.cost() > cmax + 3:
                continue
            res = _fit_rational(tu, target_h, w_eff, n, m, lawson=4, sk=0)
            if res is None:
                continue
            p_t, q_t = res
            entry = {
                "n": n,
                "m": m,
                "var": var_name,
                "u_lo": u_lo,
                "u_hi": u_hi,
                "p_t": p_t,
                "q_t": q_t,
            }
            for core in seed_cores_for_entry(entry, seed_style):
                if core.cost() + k * amp.cost() <= cmax:
                    cores.append(core)
    return cores


def run_fair_baseline(
    tgt: str,
    mode: str,
    precision: str = "f64",
    budget_s: float = 300.0,
    workers: int = 8,
    seed: int = 200,
    outdir: Path | None = None,
):
    t_start = time.perf_counter()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, "1")

    tg = TARGETS[tgt]
    cmin = HIGH_ACC_CMIN.get(tgt, 7)
    cmax = 20 if tgt == "airy" else 16

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker_env) as ex:
        mapper = lambda f, it: ex.map(f, it, chunksize=4)
        rows = screen(
            tg, enumerate_amplifiers(3), K=6, cmax=cmax, cmin=cmin,
            mapper=mapper, precision=precision, ray_cap=True, seed_style="cf",
        )
    port, pred_union = select_ray_portfolio(
        rows, cmax=cmax, cmin=cmin, size=4, min_gain=1.0, precision=precision
    )

    dd_u_grid = None
    if precision == "dd":
        from laddergp.dd import dd_polish, get_dd_grid, get_dd_unseen, max_err_dd
        dd_u_grid = get_dd_unseen(tg, 100_001)
        x_dd, gf_h, gf_l = get_dd_grid(tg, 300, is_nodes=True)
        xt_dd, gth, gtl = get_dd_grid(tg, 4001, is_nodes=False)

    arch = Archive()
    xt = tg.test(4001)
    gt = tg.g(xt)
    evals = 0

    # Phase A: Full (n, m) x (A, k) ray sweep with minimax polish
    for r in port:
        amp = r["amp"]
        amp_cost = amp.cost()
        nA = amp.n_consts()
        is_flat = (amp_cost == 0)
        k_list = [0] if is_flat else list(range(0, (cmax // max(1, amp_cost)) + 1))

        for k in k_list:
            if k == 0:
                betas = np.zeros((0, nA))
            else:
                b_vec = r.get("betas_by_k", {}).get(k, r.get("beta", np.zeros(nA)))
                betas = np.tile(np.asarray(b_vec, float)[:nA], (k, 1)) if nA > 0 else np.zeros((k, 0))

            # 1) Include original screened entry cores if available
            seen_cores = []
            for _, entry in sorted(r["front"].items()):
                for cprog in seed_cores_for_entry(entry, "cf"):
                    if cprog.cost() + k * amp_cost <= cmax:
                        seen_cores.append(cprog)

            # 2) Include full extended (n, m) surrogate sweep
            try:
                seen_cores.extend(_generate_surrogate_cores(tg, amp, betas, k, cmax, precision, "cf"))
            except Exception:
                pass

            for core in seen_cores:
                cost = core.cost() + k * amp_cost
                if cost > cmax:
                    continue
                th = core.consts()
                free = np.ones(core.n_consts(), bool)
                free[np.asarray(core.fixed_const_indices(), dtype=int)] = False
                th_f, betas_f, _ = fit_minimax(core, amp, k, tg, th, betas, free, 300, 30, 4)
                th_lo, b_lo = None, None
                if precision == "dd":
                    th_h2, th_l2, bs_h2, bs_l2, _ = dd_polish(
                        core, amp, k, x_dd, gf_h, gf_l, tg.kind,
                        th_f, np.zeros_like(th_f), np.asarray(betas_f, float),
                        np.zeros_like(np.asarray(betas_f, float)), free,
                        steps=25, lawson_steps=2,
                    )
                    err = max_err_dd(core, amp, th_h2, th_l2, bs_h2, bs_l2, xt_dd, gth, gtl, tg.kind)
                    th_f, betas_f, th_lo, b_lo = th_h2, bs_h2, th_l2, bs_l2
                else:
                    err = max_err(core, amp, th_f, betas_f, xt, gt, tg.kind)
                evals += 1
                if np.isfinite(err):
                    rp = RayPoint(k, cost, err, th_f.copy(), np.array(betas_f), err, th_lo, b_lo)
                    arch.add(Individual(core.copy(), amp.copy(), [rp]))

    # Phase B: Optional equal-budget (300s) multi-restart hill-climb / LM+Lawson polish
    if mode == "polish_300s":
        rng = np.random.default_rng(seed)
        while time.perf_counter() - t_start < budget_s:
            front_items = [
                (ind, next(q for q in ind.ray if q.k == k))
                for _, (_, ind, k) in sorted(arch.best.items())
            ]
            if not front_items:
                break
            ind, rp = front_items[int(rng.integers(0, len(front_items)))]
            core = ind.core.copy()
            amp = ind.amp.copy()
            k = rp.k
            cost = rp.cost
            free = np.ones(core.n_consts(), bool)
            free[np.asarray(core.fixed_const_indices(), dtype=int)] = False
            scale = float(rng.choice([1e-4, 1e-3, 1e-2, 5e-2]))
            th_try = rp.theta.copy()
            if th_try.size > 0:
                th_try[free] += rng.normal(0.0, scale, size=int(np.sum(free))) * np.maximum(1.0, np.abs(th_try[free]))
            b_try = np.array(rp.betas, float).copy()
            if b_try.size > 0 and rng.random() < 0.5:
                b_try += rng.normal(0.0, scale, size=b_try.shape) * np.maximum(1.0, np.abs(b_try))

            th_f, betas_f, _ = fit_minimax(core, amp, k, tg, th_try, b_try, free, 350, 40, 6)
            th_lo, b_lo = None, None
            if precision == "dd":
                th_h2, th_l2, bs_h2, bs_l2, _ = dd_polish(
                    core, amp, k, x_dd, gf_h, gf_l, tg.kind,
                    th_f, np.zeros_like(th_f), np.asarray(betas_f, float),
                    np.zeros_like(np.asarray(betas_f, float)), free,
                    steps=30, lawson_steps=3,
                )
                err = max_err_dd(core, amp, th_h2, th_l2, bs_h2, bs_l2, xt_dd, gth, gtl, tg.kind)
                th_f, betas_f, th_lo, b_lo = th_h2, bs_h2, th_l2, bs_l2
            else:
                err = max_err(core, amp, th_f, betas_f, xt, gt, tg.kind)
            evals += 1
            if np.isfinite(err):
                new_rp = RayPoint(k, cost, err, th_f.copy(), np.array(betas_f), err, th_lo, b_lo)
                arch.add(Individual(core, amp, [new_rp]))

    elapsed = time.perf_counter() - t_start
    unseen_best, unseen_front = arch.evaluate_unseen(
        tg, n_test=100_001, precision=precision, dd_unseen_grid=dd_u_grid
    )
    hv_high = discrete_hv_from_points([(c, e[0]) for c, e in unseen_best.items()], cmax, cmin=cmin)
    hv_full = discrete_hv_from_points([(c, e[0]) for c, e in unseen_best.items()], cmax, cmin=1)
    hv_high_f64 = None
    if precision == "dd":
        ub64, _ = arch.evaluate_unseen(tg, n_test=100_001, precision="f64")
        hv_high_f64 = discrete_hv_from_points([(c, v[0]) for c, v in ub64.items()], cmax, cmin=cmin)

    # Full-front TaylorModel certification (DEG=10, dps=60)
    from experiments.certify_programs import certify_program
    cert_pts, failed_costs = [], []
    if tgt not in ("bessel", "airy"):
        for c, e in unseen_front:
            if c > cmax:
                continue
            _, ind, k_pt = unseen_best[c]
            rp_pt = next(q for q in ind.ray if q.k == k_pt)
            core_cp = ind.core.copy()
            core_cp.set_consts(rp_pt.theta)
            amp_cp = ind.amp.copy()
            if k_pt > 0 and len(rp_pt.betas):
                amp_cp.set_consts(rp_pt.betas[-1])
            betas_arg = rp_pt.betas.tolist() if (k_pt > 0 and len(rp_pt.betas)) else ([[] for _ in range(k_pt)] if k_pt > 0 else None)
            th_lo_arg = rp_pt.theta_lo.tolist() if rp_pt.theta_lo is not None else None
            b_lo_arg = rp_pt.betas_lo.tolist() if rp_pt.betas_lo is not None else None
            res_tm = certify_program(
                tgt, core_cp.to_code("core", "x"), amp_cp.to_code("amp", "y"),
                betas_arg, theta=rp_pt.theta.tolist(), theta_lo=th_lo_arg, betas_lo=b_lo_arg,
                dps=60, n_iv=48, max_boxes=160, n_ulp=51, rel_tol=0.05,
            )
            if res_tm["iv_pole_free"]:
                cert_pts.append((int(c), float(e)))
            else:
                failed_costs.append(int(c))
        cert_hv_high = discrete_hv_from_points(cert_pts, cmax, cmin=cmin)
    else:
        cert_hv_high = None

    out = {
        "target": tgt,
        "mode": mode,
        "precision": precision,
        "seed": seed,
        "elapsed_s": round(elapsed, 2),
        "evals": evals,
        "hv_high": round(float(hv_high), 4),
        "cert_hv_high": round(float(cert_hv_high), 4) if cert_hv_high is not None else None,
        "failed_costs": failed_costs,
        "hv_full": round(float(hv_full), 4),
        "hv_high_f64": round(float(hv_high_f64), 4) if hv_high_f64 is not None else None,
        "front_digits": [[int(c), round(float(-np.log10(max(e, 1e-35))), 4)] for c, e in unseen_front],
    }
    if outdir is not None:
        outdir.mkdir(parents=True, exist_ok=True)
        out_file = outdir / f"{tgt}_{precision}_{mode}_s{seed}.json"
        out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    cert_str = f"{cert_hv_high:.2f}" if cert_hv_high is not None else "N/A"
    print(f"[{mode}] {tgt} ({precision}) RawHV={hv_high:.2f} | CertHV={cert_str} (fail={failed_costs}) | evals={evals} | time={elapsed:.1f}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full_nm", "polish_300s"], required=True)
    ap.add_argument("--targets", nargs="+", default=["exp2_wide", "exp2"])
    ap.add_argument("--precision", choices=["f64", "dd"], default="f64")
    ap.add_argument("--budget", type=float, default=300.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=200)
    ap.add_argument("--outdir", type=str, default=str(REPO_ROOT / "figs" / "confirm_200_209" / "fair_static"))
    args = ap.parse_args()

    for t in args.targets:
        run_fair_baseline(
            tgt=t, mode=args.mode, precision=args.precision,
            budget_s=args.budget, workers=args.workers, seed=args.seed,
            outdir=Path(args.outdir),
        )


if __name__ == "__main__":
    main()
