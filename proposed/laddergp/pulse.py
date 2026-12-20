"""PULSE: Pull-back Ladder Screening and Evolution (with optional PULSE-Ray mode).

    1. Screen   rank ladders L = (A, beta, k) of a target-agnostic amplifier
                library by the predicted front of its pulled-back target
                h_L = A^{-k} o g (cheap classical surrogate, target-precision in
                Stage 2; see screen.py).
    2. Select   greedy facility-location portfolio maximizing predicted union
                hypervolume; the flat ladder (k = 0) is always included. In
                PULSE-Ray (--ray), rungs of each amplifier A are grouped into a
                single precision-bounded ray arm RAY(A, k in 1..K_max).
    3. Evolve   flat core-GP per arm, with A fixed (and k fixed in standard
                PULSE, or free along the ray with lazy ray sweeps in PULSE-Ray)
                and all constants refit end-to-end by Levenberg-Marquardt.
                Supports both wall-clock (--budget) and deterministic
                evaluation-count (--max-evals) budgets.
"""
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import contextlib
import math
import os
import random
import time

import numpy as np

from .dag import identity, mutate, new_const, square_amp
from .fitting import fit_minimax, fitness_score, max_err, pullback_warm
from .screen import (_stage2_task, amp_label, enumerate_amplifiers, horner_core,
                     hv_of, screen, seed_cores_for_entry, select_portfolio,
                     select_ray_portfolio)
from .search import Archive, Individual, RayPoint, _init_worker_env, _program_structure
from .targets import TARGETS


# --------------------------------------------------------------------------- worker
def _fit_core_task(args):
    """Fit one core inside a fixed (A, k); returns (err, score, theta, betas, th_lo, b_lo, sec, dd_pol)."""
    name, core, amp, k, b0, seed, env, lazy_lawson, precision = args
    t0 = time.perf_counter()
    tg = TARGETS[name]
    rng = random.Random(seed)
    nA = amp.n_consts()
    b0 = np.asarray(b0, dtype=float).reshape(k, nA) if k else np.zeros((0, nA))
    free = np.ones(core.n_consts(), bool)
    free[np.asarray(core.fixed_const_indices(), dtype=int)] = False
    th0 = core.consts()
    starts = [th0]
    if len(th0):
        if core.has_division():
            starts += list(core.sample_pole_free_thetas(tg.nodes(32), rng, 4))
        else:
            starts.append(np.array([new_const(rng, -2.0, 2.0) for _ in th0]))
        if k:
            warm = pullback_warm(core, amp, k, tg, th0, b0, free, n_nodes=112, iters=80)
            if warm is not None:
                starts.append(warm)
    quick = []
    for s in starts:
        t_, b_, e_ = fit_minimax(core, amp, k, tg, s, b0, free, 96, 22, 0)
        quick.append((e_ if np.isfinite(e_) else np.inf, t_, b_))
    _, th, bs = min(quick, key=lambda q: q[0])
    th, bs, _ = fit_minimax(core, amp, k, tg, th, bs, free, 300, 40, 0)
    xt = tg.test(4001)
    gt = tg.g(xt)
    err = max_err(core, amp, th, bs, xt, gt, tg.kind)
    score = fitness_score(err, th, bs)
    th_lo, b_lo = None, None
    dd_pol = 0
    if precision == "dd":
        # Lazy dd_polish: only polish candidates near the current envelope or at the f64 floor.
        f64_gate = max(env * (10.0 ** 0.5), 5e-14) if (np.isfinite(env) and env > 0) else 1e-10
        if np.isfinite(err) and err < 1e-10 and err <= f64_gate:
            dd_pol = 1
            from .dd import dd_polish, get_dd_grid, max_err_dd
            x_dd, gf_h, gf_l = get_dd_grid(tg, 300, is_nodes=True)
            xt_dd, gth, gtl = get_dd_grid(tg, 4001, is_nodes=False)
            bs_arr = np.asarray(bs, dtype=float)
            th_h2, th_l2, bs_h2, bs_l2, _ = dd_polish(
                core, amp, k, x_dd, gf_h, gf_l, tg.kind,
                th, np.zeros_like(th), bs_arr, np.zeros_like(bs_arr), free,
                steps=25, lawson_steps=2,
            )
            e_dd = max_err_dd(core, amp, th_h2, th_l2, bs_h2, bs_l2, xt_dd, gth, gtl, tg.kind)
            if np.isfinite(e_dd) and e_dd < err:
                th, bs, th_lo, b_lo, err = th_h2, bs_h2, th_l2, bs_l2, e_dd
                score = fitness_score(err, th, bs)
    elif lazy_lawson and np.isfinite(err) and err <= env * 10 ** 0.15:
        t2, b2, _ = fit_minimax(core, amp, k, tg, th, bs, free, 300, 30, 6)
        e2 = max_err(core, amp, t2, b2, xt, gt, tg.kind)
        s2 = fitness_score(e2, t2, b2)
        if np.isfinite(e2) and s2 < score:
            th, bs, err, score = t2, b2, e2, s2
    return (err, score, np.asarray(th, float), np.asarray(bs, float),
            th_lo, b_lo, time.perf_counter() - t0, dd_pol)


# --------------------------------------------------------------------------- ladder state
class Ladder:
    """One search arm: either a fixed-(A, beta, k) ladder or a PULSE-Ray arm RAY(A, ks)."""

    def __init__(self, idx, row, init="seed"):
        self.idx = idx
        self.init = init
        self.is_ray = bool(row.get("is_ray", False))
        self.amp = row["amp"]
        self.k = int(row["k"])
        self.ks = list(row["ks"]) if self.is_ray else [self.k]
        self.beta = np.asarray(row["beta"], float)
        self.betas_by_k = dict(row.get("betas_by_k") or {})
        self.front_k_src = dict(row.get("front_k_src") or {})
        self.predicted = row["front"]
        self.predicted_hv = float(row["hv"])
        self.amp_unit_cost = self.amp.cost()
        self.amp_cost = (min(self.ks) * self.amp_unit_cost) if self.is_ray else (self.k * self.amp_unit_cost)
        self.elites = {}       # cost -> (err, score, core, betas, k_used)
        self.pool = {}         # structure -> (err, score, core, betas, k_used)
        self.swept_sigs = set()
        self.sweep_queue = deque()
        self.evals = 0
        self.seconds = 0.0

    @property
    def label(self):
        if self.k == 0:
            base = "flat"
        elif self.is_ray:
            base = f"ray k={min(self.ks)}..{max(self.ks)} A[{amp_label(self.amp)}] beta={np.round(self.beta, 4)}"
        else:
            base = f"k={self.k} A[{amp_label(self.amp)}] beta={np.round(self.beta, 4)}"
        return f"{base} ({self.init})"

    def envelope(self, cost):
        v = [e[0] for c, e in self.elites.items() if c <= cost]
        return min(v) if v else np.inf

    def betas0(self):
        nA = self.amp.n_consts()
        return np.tile(self.beta[:nA], (self.k, 1)) if self.k else np.zeros((0, nA))

    def betas_for_k(self, k, donor_betas=None, donor_k=None):
        nA = self.amp.n_consts()
        if k == 0 or nA == 0:
            return np.zeros((k, nA))
        if donor_betas is not None and donor_k == k:
            arr = np.asarray(donor_betas, float)
            if arr.shape == (k, nA):
                return arr.copy()
        base_b = np.asarray(self.betas_by_k.get(k, self.beta), float)[:nA]
        if donor_betas is not None and len(donor_betas) > 0:
            arr = np.asarray(donor_betas, float).reshape(-1, nA)
            if len(arr) >= k:
                return arr[-k:].copy()
            pad = np.tile(base_b, (k - len(arr), 1))
            return np.vstack([pad, arr])
        return np.tile(base_b, (k, 1))

    def front(self):
        return {c: v[0] for c, v in self.elites.items()}

    def absorb(self, core, err, score, betas, k_used=None, margin=1.25, limit=150):
        """Update per-cost elites and the near-front pool of distinct structures."""
        ku = self.k if k_used is None else int(k_used)
        cost = core.cost() + ku * self.amp_unit_cost
        entry = (err, score, core, betas, ku)
        sig = _program_structure(core)
        envelope = self.envelope
        env = envelope(cost)
        gap = math.log10(max(err, 1e-300) / max(env, 1e-300)) if np.isfinite(env) else 0.0
        if gap <= margin:
            old = self.pool.get(sig)
            if old is None or score < old[1]:
                self.pool[sig] = entry
            if len(self.pool) > limit:
                def g(e):
                    ev = envelope(e[2].cost() + e[4] * self.amp_unit_cost)
                    return math.log10(max(e[0], 1e-300) / max(ev, 1e-300)) if np.isfinite(ev) else 0.0
                keep = sorted(self.pool.items(), key=lambda kv: g(kv[1]))[:limit]
                self.pool = dict(keep)
        old = self.elites.get(cost)
        if old is None or score < old[1]:
            self.elites[cost] = entry
            return True
        return False


def _union_hv(ladders, cmax, cmin, skip=None):
    union = {}
    for L in ladders:
        if L is skip:
            continue
        for c, e in L.front().items():
            union[c] = min(e, union.get(c, np.inf))
    return hv_of(union, cmax, cmin)


def _halving_schedule(m, final_frac=0.4):
    """Successive halving m -> ceil(m/2) -> ... -> 1 over ceil(log2 m) + 1 rounds."""
    counts = [m]
    while counts[-1] > 1:
        counts.append(math.ceil(counts[-1] / 2))
    if len(counts) == 1:
        return [(1.0, 1)]
    early = (1.0 - final_frac) / (len(counts) - 1)
    return [(early, c) for c in counts[:-1]] + [(final_frac, 1)]


# --------------------------------------------------------------------------- search
def pulse_search(tg, budget_s=300, seed=0, workers=8, cmax=16, cmin=7, K=6, LA=3,
                 portfolio_size=4, keep=8, min_gain=1.0, use_screen=True, use_halving=True,
                 use_seeds=True, lazy_lawson=True, precision="f64", use_ray=False,
                 use_post_ray=False, oracle_amp=None, seed_style="horner",
                 max_evals=None, snapshot_times=None, verbose=True, amps=None):
    """Run PULSE / PULSE-Ray (and controls: post_ray, oracle_amp, seed_style)."""
    t_start = time.perf_counter()
    rng = random.Random(seed)
    workers = max(1, int(workers))
    eval_cap = None if max_evals is None else max(1, int(max_evals))
    arch = Archive()
    stats = dict(mode="pulse", precision=precision, seed_style=seed_style,
                 workers=workers, children=0, full=0,
                 seeds_evaluated=0, ray_sweep_evals=0, post_ray_evals=0, dd_polish_calls=0,
                 pullback_calls=0, pullback_success=0, pullback_failure=0,
                 use_screen=int(use_screen), use_halving=int(use_halving),
                 use_seeds=int(use_seeds), lazy_lawson=int(lazy_lawson),
                 use_ray=int(use_ray), use_post_ray=int(use_post_ray),
                 oracle_amp=(oracle_amp or ""), max_evals=(0 if eval_cap is None else eval_cap))
    milestones = {f"{v:.0e}": None for v in (1e-3, 1e-6, 1e-9, 1e-12)}
    snap_targets = sorted(float(v) for v in (snapshot_times or ()) if float(v) > 0)
    snapshots = {}

    def elapsed():
        return time.perf_counter() - t_start

    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, "1")

    pool_cm = (ProcessPoolExecutor(max_workers=workers, initializer=_init_worker_env)
               if workers > 1 else contextlib.nullcontext(None))
    with pool_cm as ex:
        mapper = (lambda f, it: ex.map(f, it, chunksize=4)) if ex is not None else map  # noqa: E731
        # ---- 1-2. screen and select -------------------------------------------------
        if oracle_amp == "y2":
            eff_amps, eff_keep = [square_amp()], 1
        else:
            eff_amps = enumerate_amplifiers(LA) if amps is None else amps
            eff_keep = keep
        if use_screen or oracle_amp:
            rows = screen(tg, eff_amps, K=K, cmax=cmax, cmin=cmin, keep=eff_keep,
                          mapper=mapper, precision=precision,
                          ray_cap=bool(use_ray or use_post_ray), seed_style=seed_style)
            if use_ray or use_post_ray:
                port, pred_union = select_ray_portfolio(rows, cmax, cmin, portfolio_size,
                                                        min_gain, precision=precision)
            else:
                port, pred_union = select_portfolio(rows, cmax, cmin, portfolio_size, min_gain)
        else:
            rows = [_stage2_task((tg.name, None, 0, None, cmax, cmin, precision, seed_style))]
            port, pred_union = rows, rows[0]["hv"]
        stats["screen_seconds"] = elapsed()
        stats["portfolio_size"] = len(port)
        stats["predicted_union_hv"] = pred_union
        stats["predicted_flat_hv"] = next(r["hv"] for r in rows if r["k"] == 0)
        inits = ("seed",) if use_seeds else ("scratch",)
        all_ladders = [Ladder(len(port) * j + i, r, init) for j, init in enumerate(inits)
                       for i, r in enumerate(port)]
        if use_post_ray:
            ladders = [L for L in all_ladders if L.k == 0]
            post_ray_ladders = [L for L in all_ladders if L.k > 0]
        else:
            ladders = all_ladders
            post_ray_ladders = []
        if verbose:
            tag = "post-ray" if use_post_ray else ("pulse-ray" if use_ray else "pulse")
            print(f"[{tag}] screen {stats['screen_seconds']:.1f}s ({precision}, seeds={seed_style}), "
                  f"predicted union HV {pred_union:.2f} (flat {stats['predicted_flat_hv']:.2f})")
            for L in all_ladders:
                print(f"   ladder {L.idx}: predicted HV {L.predicted_hv:6.2f}  {L.label}")

        inflight = {}
        submitted = [0]

        def _absorb_payload(L, core, ku, is_sweep, res):
            err, score, th, bs, th_lo, b_lo, sec, dd_pol = res
            L.evals += 1
            L.seconds += sec
            stats["full"] += 1
            stats["dd_polish_calls"] += dd_pol
            if is_sweep:
                stats["ray_sweep_evals"] += 1
            if not np.isfinite(err):
                return
            core = core.copy()
            if len(th) == core.n_consts():
                core.set_consts(th)
            cost = core.cost() + ku * L.amp_unit_cost
            prev_env = L.envelope(cost)
            improved = L.absorb(core, err, score, bs, k_used=ku)
            if improved:
                rp = RayPoint(ku, cost, err, th.copy(), np.array(bs), score, th_lo, b_lo)
                arch.add(Individual(core.copy(), L.amp.copy(), [rp]))
            if L.is_ray and not is_sweep:
                near_env = np.isfinite(prev_env) and err <= prev_env * (10.0 ** 0.30)
                if improved or near_env:
                    sig = _program_structure(core)
                    if sig not in L.swept_sigs:
                        L.swept_sigs.add(sig)
                        for ko in L.ks:
                            if ko != ku and core.cost() + ko * L.amp_unit_cost <= cmax:
                                L.sweep_queue.append((core.copy(), ko, bs, ku))
            for label in milestones:
                if milestones[label] is None and err <= float(label):
                    milestones[label] = {"seconds": elapsed(), "cost": cost}

        def submit(L, core, betas, ku=None, force_env=None, is_sweep=False):
            if eval_cap is not None and submitted[0] >= eval_cap:
                return False
            ku_eff = L.k if ku is None else int(ku)
            cost = core.cost() + ku_eff * L.amp_unit_cost
            env = arch.envelope(cost) if force_env is None else force_env
            task_args = (tg.name, core, L.amp, ku_eff, betas,
                         rng.randrange(1 << 30), env, lazy_lawson, precision)
            submitted[0] += 1
            if ex is None:
                _absorb_payload(L, core, ku_eff, is_sweep, _fit_core_task(task_args))
            else:
                fut = ex.submit(_fit_core_task, task_args)
                inflight[fut] = (L, core, ku_eff, is_sweep)
            return True

        def absorb(fut):
            L, core, ku_eff, is_sweep = inflight.pop(fut)
            _absorb_payload(L, core, ku_eff, is_sweep, fut.result())

        def drain_one(until):
            if not inflight:
                return
            timeout = None if eval_cap is not None else max(0.0, until - elapsed())
            done, _ = wait(list(inflight), timeout=timeout, return_when=FIRST_COMPLETED)
            for f in done:
                absorb(f)
            while snap_targets and elapsed() >= snap_targets[0]:
                snapshots[snap_targets.pop(0)] = arch.clone_best()

        def drain_all(until):
            while inflight and (eval_cap is not None or elapsed() < until):
                drain_one(until)

        def parent(L):
            u = rng.random()
            group = list(L.elites.values()) if u < 0.5 else list(L.pool.values())
            if not group or u >= 0.95:
                k0 = L.ks[len(L.ks) // 2] if L.is_ray else L.k
                b0 = L.betas_for_k(k0) if L.is_ray else L.betas0()
                return identity(), b0, k0  # immigrant from the empty program
            a, b = rng.choice(group), rng.choice(group)

            def gap(e):
                c = e[2].cost() + e[4] * L.amp_unit_cost
                env = L.envelope(c)
                return math.log10(max(e[0], 1e-300) / max(env, 1e-300)) if np.isfinite(env) else 0.0
            best = a if gap(a) <= gap(b) else b
            return best[2], best[3], best[4]

        def run_slice(L, t_end, eval_end=None):
            max_core = cmax - L.amp_cost

            def _budget_ok():
                if eval_end is not None:
                    return submitted[0] < eval_end
                return elapsed() < t_end

            while _budget_ok():
                while (ex is None or len(inflight) < 2 * workers) and _budget_ok():
                    if L.is_ray and L.sweep_queue:
                        sw_core, sw_k, donor_b, donor_k = L.sweep_queue.popleft()
                        b_sw = L.betas_for_k(sw_k, donor_b, donor_k)
                        submit(L, sw_core, b_sw, ku=sw_k, is_sweep=True)
                        if ex is None:
                            continue
                        continue
                    core, betas, kp = parent(L)
                    child = mutate(core, rng, max_core, allow_sqrt=tg.allow_sqrt)
                    if not L.is_ray:
                        if child.cost() + L.amp_cost > cmax:
                            continue
                        stats["children"] += 1
                        submit(L, child, betas)
                    else:
                        valid_ks = [kk for kk in L.ks if child.cost() + kk * L.amp_unit_cost <= cmax]
                        if not valid_ks:
                            continue
                        if kp in valid_ks and rng.random() < 0.7:
                            near = [kk for kk in (kp - 1, kp, kp + 1) if kk in valid_ks]
                            kc = rng.choice(near)
                        else:
                            kc = rng.choice(valid_ks)
                        bc = L.betas_for_k(kc, betas, kp)
                        stats["children"] += 1
                        submit(L, child, bc, ku=kc)
                    if ex is None and not _budget_ok():
                        break
                if ex is not None:
                    drain_one(t_end)

        # ---- 3a. seed every ladder with its surrogate cores ---------------------------
        if use_seeds:
            seed_eval_cap = (max(1, int(0.35 * eval_cap)) if eval_cap is not None else None)
            for L in (L for L in ladders if L.init == "seed"):
                for ops, entry in sorted(L.predicted.items()):
                    if seed_eval_cap is not None and submitted[0] >= seed_eval_cap:
                        break
                    ku = L.front_k_src.get(ops, L.k) if L.is_ray else L.k
                    for core in seed_cores_for_entry(entry, seed_style):
                        if seed_eval_cap is not None and submitted[0] >= seed_eval_cap:
                            break
                        if core.cost() + ku * L.amp_unit_cost <= cmax:
                            b_init = L.betas_for_k(ku) if L.is_ray else L.betas0()
                            if submit(L, core, b_init, ku=ku, force_env=0.0):
                                stats["seeds_evaluated"] += 1
            drain_all(min(budget_s, elapsed() + 0.15 * budget_s))

        # ---- 3b. successive halving over ladders --------------------------------------
        post_frac = 0.15 if (use_post_ray and post_ray_ladders) else 0.0
        gp_budget_s = elapsed() + (1.0 - post_frac) * max(0.0, budget_s - elapsed())
        gp_eval_cap = (submitted[0] + max(1, int(round((1.0 - post_frac) * max(0, eval_cap - submitted[0]))))
                       if eval_cap is not None else None)
        rem_s = max(0.0, gp_budget_s - elapsed())
        rem_evals = (max(0, gp_eval_cap - submitted[0]) if gp_eval_cap is not None else None)
        active = list(ladders)
        schedule = (_halving_schedule(len(active)) if use_halving and len(active) > 1
                    else [(1.0, len(active))])
        for r, (frac, n_keep) in enumerate(schedule):
            if use_halving and r > 0:
                contrib = {L.idx: _union_hv(ladders, cmax, cmin) - _union_hv(ladders, cmax, cmin, skip=L)
                           for L in active}
                active.sort(key=lambda L: (contrib[L.idx], hv_of(L.front(), cmax, cmin)), reverse=True)
                active = active[:n_keep]
            if gp_eval_cap is not None:
                is_last_round = (r == len(schedule) - 1)
                round_tot = (gp_eval_cap - submitted[0]) if is_last_round else int(round(frac * rem_evals))
                per_arm = max(0, round_tot // max(1, len(active)))
                for idx_a, L in enumerate(active):
                    arm_end = (gp_eval_cap if (is_last_round and idx_a == len(active) - 1)
                               else min(gp_eval_cap, submitted[0] + per_arm))
                    run_slice(L, gp_budget_s, eval_end=arm_end)
                    drain_all(gp_budget_s)
            else:
                slice_s = frac * rem_s / len(active)
                for L in active:
                    run_slice(L, min(gp_budget_s, elapsed() + slice_s))
            stats[f"round{r}_survivors"] = len(active)

        # ---- 3c. optional post-hoc ray sweep control (flat GP -> apply screened ray) --
        if use_post_ray and post_ray_ladders:
            drain_all(gp_budget_s + 15)
            flat_L = ladders[0]
            seen_c, cand_cores = set(), []
            # Elites first (best per op count), then near-front pool structures by envelope gap
            for _, entry in sorted(flat_L.elites.items()):
                sig = _program_structure(entry[2])
                if sig not in seen_c and entry[2].cost() >= 1:
                    seen_c.add(sig)
                    cand_cores.append(entry[2].copy())
            pool_sorted = sorted(
                flat_L.pool.values(),
                key=lambda e: math.log10(max(e[0], 1e-300) / max(flat_L.envelope(e[2].cost()), 1e-300)),
            )
            for entry in pool_sorted:
                sig = _program_structure(entry[2])
                if sig not in seen_c and entry[2].cost() >= 1:
                    seen_c.add(sig)
                    cand_cores.append(entry[2].copy())
            post_jobs = [
                (Lr, c_prog, ku)
                for c_prog in cand_cores
                for Lr in post_ray_ladders
                for ku in Lr.ks
                if c_prog.cost() + ku * Lr.amp_unit_cost <= cmax
            ]
            p_idx = 0
            while p_idx < len(post_jobs):
                if eval_cap is not None and submitted[0] >= eval_cap:
                    break
                if eval_cap is None and elapsed() >= budget_s:
                    break
                while (ex is None or len(inflight) < 2 * workers) and p_idx < len(post_jobs):
                    if eval_cap is not None and submitted[0] >= eval_cap:
                        break
                    if eval_cap is None and elapsed() >= budget_s:
                        break
                    Lr, c_prog, ku = post_jobs[p_idx]
                    p_idx += 1
                    if submit(Lr, c_prog.copy(), Lr.betas_for_k(ku), ku=ku, is_sweep=True):
                        stats["post_ray_evals"] += 1
                if ex is not None:
                    drain_one(budget_s)
            ladders = all_ladders

        drain_all(budget_s + 30)
        for f in list(inflight):
            f.cancel()
        inflight.clear()

    while snap_targets:
        snapshots[snap_targets.pop(0)] = arch.clone_best()
    stats["wall_seconds"] = elapsed()
    stats["wall_budget_seconds"] = budget_s
    stats["total_evals"] = stats["full"]
    stats["milestone_seconds"] = milestones
    for L in ladders:
        stats[f"ladder{L.idx}_k"] = L.k
        stats[f"ladder{L.idx}_is_ray"] = int(L.is_ray)
        stats[f"ladder{L.idx}_amp_ops"] = L.amp.cost()
        stats[f"ladder{L.idx}_evals"] = L.evals
        stats[f"ladder{L.idx}_fit_seconds"] = round(L.seconds, 2)
        stats[f"ladder{L.idx}_predicted_hv"] = round(L.predicted_hv, 3)
        stats[f"ladder{L.idx}_realized_hv"] = round(hv_of(L.front(), cmax, cmin), 3)
    stats["final_survivor_k"] = active[0].k if active else 0
    stats["final_survivor_seeded"] = int(bool(active) and active[0].init == "seed")
    stats["ladder_labels"] = [L.label for L in ladders]
    if snapshot_times:
        stats["snapshot_archives"] = snapshots
    if verbose:
        for L in ladders:
            print(f"   ladder {L.idx}: evals={L.evals:5d} realized HV {hv_of(L.front(), cmax, cmin):6.2f}  {L.label}")
    return arch, stats
