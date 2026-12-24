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
from laddergp.fitting import fit_minimax, max_err, pullback
from laddergp.screen import (
    VARIABLES,
    _cheb_vander,
    _fit_rational,
    _pullback_dd,
    _cheb_vander_dd,
    _dd_lstsq_mgs,
    _dd_sum_axis,
    _err,
    compose_ladder,
    enumerate_amplifiers,
    rational_ops,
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


PF_MAX_TRIES = 30  # candidates certified per cost (most accurate first) before giving up on that cost


def _generate_surrogate_cores(tg, amp, betas, k, cmax, precision, seed_style="cf"):
    """Fit all extended (n, m) rational surrogates on pullback target and convert to CF cores."""
    n_nodes = 160 if precision == "dd" else 220
    x = tg.nodes(n_nodes)
    g = tg.g(x)
    xt = tg.test(1201)
    gt = tg.g(xt)
    amp_cost = k * amp.cost()
    betas_list = [np.atleast_1d(betas[j]) for j in range(k)] if (k and amp.cost()) else []

    with np.errstate(all="ignore"):
        if betas_list:
            h = pullback(amp, betas_list, g, x=x)
            if h is None or not np.all(np.isfinite(h)):
                return []
            eps = 1e-6 * np.maximum(np.abs(h), 1e-3)
            dA = (compose_ladder(amp, betas_list, h + eps) - compose_ladder(amp, betas_list, h - eps)) / (2 * eps)
        else:
            h = g.copy()
            dA = np.ones_like(h)
        w0 = np.abs(dA) / (np.abs(g) if tg.kind == "rel" else 1.0)
    if not np.all(np.isfinite(w0)) or np.max(w0) <= 0:
        return []

    cores = []
    eff_style = "cf" if seed_style == "cf" else "horner"
    for var_name, extra_ops in VARIABLES.items():
        if var_name == "x":
            z, zt, hz, w = x, xt, h, w0
        else:
            z, zt = x * x, xt * xt
            hz, w = (h, w0) if var_name == "x2" else (h / x, w0 * np.abs(x))
        if not np.all(np.isfinite(hz)) or not np.all(np.isfinite(w)) or np.max(w) <= 0:
            continue
        w = w / np.max(w)
        u_lo, u_hi = float(np.min(z)), float(np.max(z))
        if u_hi <= u_lo + 1e-15:
            continue
        tu = 2.0 * (z - u_lo) / (u_hi - u_lo) - 1.0
        tt = 2.0 * (zt - u_lo) / (u_hi - u_lo) - 1.0
        mult = xt if var_name == "x_x2" else 1.0

        for n, m in EXTENDED_NM:
            if n == 0 and m == 0:
                continue
            if rational_ops(n, m, eff_style) + extra_ops + amp_cost > cmax:
                continue
            fit = _fit_rational(tu, hz, w, n, m, lawson=6, sk=3)
            if fit is None:
                continue
            a, b = fit
            with np.errstate(all="ignore"):
                q = _cheb_vander(tt, m) @ b
                if m and np.min(q) <= 0:
                    continue
                f = compose_ladder(amp, betas_list, mult * (_cheb_vander(tt, n) @ a) / q)
            e = float(_err(f, gt, tg.kind))
            if not np.isfinite(e):
                continue
            entry = (e, n, m, a, b, u_lo, u_hi, var_name)
            try:
                for core in seed_cores_for_entry(entry, seed_style):
                    if core.cost() + amp_cost <= cmax:
                        cores.append(core)
            except (ZeroDivisionError, ValueError):
                continue
    return cores


def _cert_pass(tgt, ind, rp):
    """TaylorModel (DEG=10, dps=60) pole-free check of one (core, amp, ray point), as in the front audit."""
    from experiments.certify_programs import certify_program
    k = rp.k
    core = ind.core.copy()
    core.set_consts(rp.theta)
    amp = ind.amp.copy()
    has_b = k > 0 and len(rp.betas)
    if has_b:
        amp.set_consts(rp.betas[-1])
    res = certify_program(
        tgt, core.to_code("core", "x"), amp.to_code("amp", "y"),
        rp.betas.tolist() if has_b else ([[] for _ in range(k)] if k > 0 else None),
        theta=rp.theta.tolist(),
        theta_lo=rp.theta_lo.tolist() if rp.theta_lo is not None else None,
        betas_lo=rp.betas_lo.tolist() if rp.betas_lo is not None else None,
        dps=60, n_iv=48, max_boxes=160, n_ulp=51, rel_tol=0.05,
    )
    return bool(res["iv_pole_free"])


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
    extended_cores_count = 0
    pole_filter = mode == "polish_300s_pf"
    if pole_filter and tgt in ("bessel", "airy"):
        raise ValueError("polish_300s_pf needs TaylorModel, which has no sqrt support")
    cands = []  # pole_filter: Phase A candidates, certified per cost after the sweep
    cert_calls = 0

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

            # 2) Include full extended (n, m) surrogate sweep (screen_only reproduces the screened front alone)
            if mode != "screen_only":
                ext_cores = _generate_surrogate_cores(tg, amp, betas, k, cmax, precision, "cf")
                extended_cores_count += len(ext_cores)
                seen_cores.extend(ext_cores)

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
                    ind_new = Individual(core.copy(), amp.copy(), [rp])
                    if pole_filter:
                        cands.append((cost, err, ind_new, rp))
                    else:
                        arch.add(ind_new)

    # Pole-aware static pipeline: per cost, keep the most accurate candidate that passes TaylorModel
    if pole_filter:
        for c in sorted({cand[0] for cand in cands}):
            ranked = sorted((cd for cd in cands if cd[0] == c), key=lambda cd: cd[1])
            for _, _, ind_c, rp_c in ranked[:PF_MAX_TRIES]:
                cert_calls += 1
                if _cert_pass(tgt, ind_c, rp_c):
                    arch.add(ind_c)
                    break

    # Phase B: Optional equal-budget (300s) multi-restart hill-climb / LM+Lawson polish
    if mode in ("polish_300s", "polish_300s_pf"):
        rng = np.random.default_rng(seed)
        # pole filter: the 300s polish clock starts after certification (generous to the baseline)
        t_b = time.perf_counter() if pole_filter else t_start
        while time.perf_counter() - t_b < budget_s:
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
                new_ind = Individual(core, amp, [new_rp])
                if pole_filter:
                    old = arch.best.get(cost)
                    if old is not None and err >= old[0]:
                        continue
                    cert_calls += 1
                    if not _cert_pass(tgt, new_ind, new_rp):
                        continue
                arch.add(new_ind)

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
    cert_pts, failed_costs = [], []
    if tgt not in ("bessel", "airy"):
        for c, e in unseen_front:
            if c > cmax:
                continue
            _, ind, k_pt = unseen_best[c]
            if _cert_pass(tgt, ind, next(q for q in ind.ray if q.k == k_pt)):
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
        "extended_cores_generated": extended_cores_count,
        "cert_calls_in_search": cert_calls,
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
    print(f"[{mode}] {tgt} ({precision}) RawHV={hv_high:.2f} | CertHV={cert_str} (fail={failed_costs}) | evals={evals} (ext_cores={extended_cores_count}) | time={elapsed:.1f}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["screen_only", "full_nm", "polish_300s", "polish_300s_pf"], required=True)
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
