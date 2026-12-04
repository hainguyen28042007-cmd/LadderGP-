"""Ray evaluation, archive management, and outer structural search."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import math, os, random, time
from dataclasses import dataclass, field
import numpy as np
from .dag import (Prog, identity, is_degenerate_amp, mutate, new_const,
                  fold_square_tail, is_square_amp, square_amp,
                  theory_amplifier, unfold)
from .fingerprints import fingerprint
from .fitting import fit_minimax, fitness_score, max_err, pullback_warm
from .targets import TARGETS


@dataclass
class RayPoint:
    k: int
    cost: int
    err: float
    theta: np.ndarray
    betas: np.ndarray
    score: float = np.inf


def _validation_score(core, amp, theta, betas, xt, gt, tg):
    """Score a fitted point using sampled float64 target error."""
    err = max_err(core, amp, theta, betas, xt, gt, tg.kind)
    score = fitness_score(err, theta, betas)
    return err, score


def _append_distinct_warm_start(candidates, warm_start, stats=None):
    """Append a usable pull-back start, avoiding duplicate LM runs."""
    if warm_start is None:
        if stats is not None:
            stats["pullback_warm_unavailable"] = stats.get("pullback_warm_unavailable", 0) + 1
        return False
    warm_start = np.asarray(warm_start, dtype=float)
    duplicate = any(np.array_equal(warm_start, np.asarray(c, dtype=float))
                    for c in candidates)
    if duplicate:
        if stats is not None:
            stats["pullback_duplicate_skips"] = stats.get("pullback_duplicate_skips", 0) + 1
        return False
    candidates.append(warm_start)
    return True


def eval_ray(core, amp, K, tg, free, theta0=None, betas0=None, *, cheap=False, rng=None,
             restarts=6, bucket_theta=None, pullback_stats=None,
             beta_warm_ray=None):
    nA = amp.n_consts(); la = amp.cost()
    amp_degen = la > 0 and is_degenerate_amp(amp)
    th = core.consts() if theta0 is None else np.array(theta0, float)
    n_nodes, iters, lawson = (48, 18, 1) if cheap else (300, 35, 5)
    ray, prev_b = [], np.zeros((0, nA))
    xt = tg.test(801 if cheap else 4001); gt = tg.g(xt)
    has_free_core = bool(len(th) and np.any(free))
    has_div = any(n[1] == "/" for n in core.nodes)
    eff_restarts = restarts if has_div else min(2, restarts)

    for k in range(K + 1):
        if k > 0 and (la == 0 or amp_degen):
            break  # identity or constant/affine amplifier: skip wasted rungs
        base = amp.consts()
        if k > 0:
            inherited = next((q for q in beta_warm_ray or () if q.k == k), None)
            inherited_betas = (np.asarray(inherited.betas, dtype=float).reshape(k, nA)
                               if inherited is not None and
                               np.asarray(inherited.betas).size == k * nA else None)
            new_beta = inherited_betas[-1] if inherited_betas is not None else base
            b0 = np.vstack([prev_b, new_beta[None, :]])
        else:
            b0 = np.zeros((0, nA))
        cands = [th]
        if k == 0 and has_free_core and rng is not None:
            if bucket_theta is not None and len(bucket_theta) == len(th):
                _append_distinct_warm_start(cands, bucket_theta)
            n_rs = 1 if cheap else eff_restarts
            for idx_r in range(n_rs):
                # Span both O(1) and Pade-scale O(10^2..10^3) regimes so nested rationals escape 1-pole traps.
                hi_exp = 1.5 if idx_r % 2 == 0 else 3.8
                cands.append(np.array([new_const(rng, -2.0, hi_exp) for _ in th]))
        if k > 0 and has_free_core:
            high_acc = bool(ray and ray[0].err < 1e-5)
            pb_nodes, pb_iters = (48, 35) if cheap else ((160, 220) if high_acc else (112, 80))
            warm = pullback_warm(core, amp, k, tg, th, b0, free,
                                 n_nodes=pb_nodes, iters=pb_iters,
                                 stats=pullback_stats)
            _append_distinct_warm_start(cands, warm, pullback_stats)
        best = None
        if cheap and len(cands) > 1:
            # Screen candidate starts quickly on k=0/pull-back with 0 Lawson steps, then refine only the winner.
            best_init = None
            for c in cands:
                t_, b_, e_ = fit_minimax(core, amp, k, tg, c, b0, free, n_nodes, 10, 0)
                if best_init is None or e_ < best_init[2]:
                    best_init = (t_, b_, e_)
            t_, b_, e_ = fit_minimax(core, amp, k, tg, best_init[0], best_init[1], free, n_nodes, iters, lawson)
            _, s_ = _validation_score(core, amp, t_, b_, xt, gt, tg)
            best = (t_, b_, e_, s_)
        else:
            if len(cands) > 2:
                scored_inits = []
                for c in cands:
                    t_, b_, e_ = fit_minimax(core, amp, k, tg, c, b0, free, 96, 22, 1)
                    scored_inits.append((e_, t_, b_))
                scored_inits.sort(key=lambda item: item[0])
                polish_cands = [(item[1], item[2]) for item in scored_inits[:2]]
            else:
                polish_cands = [(c, b0) for c in cands]
            for c_th, c_b in polish_cands:
                t_, b_, e_ = fit_minimax(core, amp, k, tg, c_th, c_b, free, n_nodes, 40, 6)
                _, s_ = _validation_score(core, amp, t_, b_, xt, gt, tg)
                if best is None or s_ < best[3]:
                    best = (t_, b_, e_, s_)
        th_, b_, _, _ = best
        e, score = _validation_score(core, amp, th_, b_, xt, gt, tg)
        ray.append(RayPoint(k, core.cost() + k * la, e, th_.copy(),
                            np.array(b_), score))
        th, prev_b = th_, np.array(b_).reshape(k, nA) if k > 0 else prev_b
        # Early ray cutoff: if rung 1 fails to improve over k=0, skip higher rungs on this amplifier.
        if k == 1 and len(ray) >= 2 and np.isfinite(ray[0].err) and e >= ray[0].err * 0.9:
            break

    if not cheap and la > 0 and not amp_degen and len(ray) > 1 and has_free_core:
        # Descending pass: continue from the best rung down to k = 0 (pull-back warm start), keep improvements.
        top = min(range(len(ray)), key=lambda i: ray[i].err)
        th = ray[top].theta
        for k in range(top - 1, -1, -1):
            b0 = ray[top].betas.reshape(top, nA)[:k] if k > 0 else np.zeros((0, nA))
            cands = []
            warm = pullback_warm(core, amp, k, tg, th, b0, free,
                                 n_nodes=160, iters=220,
                                 stats=pullback_stats)
            if not _append_distinct_warm_start(cands, warm, pullback_stats):
                th = ray[k].theta
                continue
            best = None
            for c in cands:
                t_, b_, e_ = fit_minimax(core, amp, k, tg, c, b0, free, 300, 35, 5)
                _, s_ = _validation_score(core, amp, t_, b_, xt, gt, tg)
                if best is None or s_ < best[3]:
                    best = (t_, b_, e_, s_)
            e, score = _validation_score(core, amp, best[0], best[1], xt, gt, tg)
            if score < ray[k].score:
                ray[k] = RayPoint(k, core.cost() + k * la, e, best[0].copy(),
                                  np.array(best[1]), score)
            th = ray[k].theta
    return ray


class Archive:
    def __init__(self):
        self.best = {}  # cost -> (err, individual, k)

    def envelope(self, cost):
        v = [e for c, (e, _, _) in self.best.items() if c <= cost]
        return min(v) if v else np.inf

    def add(self, ind):
        imp = False
        for r in ind.ray:
            score = r.score if np.isfinite(r.score) else fitness_score(
                r.err, r.theta, r.betas)
            old = self.best.get(r.cost)
            old_r = (next((q for q in old[1].ray if q.k == old[2]), None)
                     if old is not None else None)
            old_score = (old_r.score if old_r is not None and np.isfinite(old_r.score)
                         else fitness_score(old[0], old_r.theta, old_r.betas)
                         if old_r is not None else np.inf)
            if np.isfinite(r.err) and score < old_score:
                self.best[r.cost] = (r.err, ind, r.k); imp = True
        return imp

    def front(self):
        out, cur = [], np.inf
        for c in sorted(self.best):
            e = self.best[c][0]
            if e < cur: out.append((c, e)); cur = e
        return out

    def hypervolume(self, cmax):
        """Discrete HV: sum max(0, a(c)-0) for integer costs c=1..cmax."""
        hv, cur = 0.0, 0.0
        for c in range(1, cmax + 1):
            e = self.envelope(c)
            cur = max(cur, -math.log10(e)) if np.isfinite(e) and e > 0 else cur
            hv += cur
        return hv


@dataclass
class Individual:
    core: Prog
    amp: Prog
    ray: list = field(default_factory=list)


def _program_structure(prog):
    """A constant-value-independent signature for safe fit-parameter reuse."""
    nodes = tuple((n[1], None if n[1] == "c" else n[2],
                   None if n[1] == "c" else n[3]) for n in prog.nodes)
    return nodes, prog.out


def _inherit_fitted_parameters(ind):
    """Write the best fitted core and amplifier constants back to an individual."""
    usable = [q for q in ind.ray if np.isfinite(q.score) or np.isfinite(q.err)]
    if not usable:
        return
    best_core = min(usable, key=lambda q: q.score if np.isfinite(q.score) else q.err)
    if len(best_core.theta) == ind.core.n_consts():
        ind.core.set_consts(best_core.theta)

    positive = [q for q in usable if q.k > 0 and
                np.asarray(q.betas).size == q.k * ind.amp.n_consts()]
    if positive and ind.amp.n_consts():
        best_amp = min(positive, key=lambda q: q.score if np.isfinite(q.score) else q.err)
        beta_rows = np.asarray(best_amp.betas, dtype=float).reshape(best_amp.k, -1)
        ind.amp.set_consts(beta_rows[-1])


def _positive_rung_score(ind):
    vals = [q.score if np.isfinite(q.score) else q.err
            for q in ind.ray if q.k > 0 and np.isfinite(q.err)]
    return min(vals, default=np.inf)


def _positive_efficiency_rank(ind, arch=None):
    """Rank k>0 candidates by envelope proximity and accuracy gain per amplifier op."""
    if arch is None:
        return _positive_rung_score(ind)
    e0_Point = next((q for q in ind.ray if q.k == 0 and np.isfinite(q.err) and q.err > 0), None)
    e0 = e0_Point.err if e0_Point is not None else None
    la = max(1, ind.amp.cost())
    best = np.inf
    for q in ind.ray:
        if q.k <= 0 or not np.isfinite(q.err) or q.err <= 0:
            continue
        env = arch.envelope(q.cost)
        gap = (math.log10(max(q.err, 1e-300) / max(env, 1e-300))
               if np.isfinite(env) and env > 0 else 0.0)
        gain_per_op = (math.log10(e0 / max(q.err, 1e-300)) / (q.k * la)
                       if e0 is not None and e0 > q.err else 0.0)
        rank_val = gap - 0.35 * gain_per_op
        if rank_val < best:
            best = rank_val
    return best


def _retain_positive_candidate(reservoir, ind, limit=48, arch=None):
    """Keep a bounded reservoir of fitted k>0 candidates stratified by |A|."""
    score = _positive_rung_score(ind)
    if not np.isfinite(score):
        return
    key = (_program_structure(ind.core), _program_structure(ind.amp))
    by_structure = {
        (_program_structure(p.core), _program_structure(p.amp)): p
        for p in reservoir
    }
    old = by_structure.get(key)
    if old is None or _positive_efficiency_rank(ind, arch) < _positive_efficiency_rank(old, arch):
        by_structure[key] = ind

    buckets_by_la = {}
    for cand in by_structure.values():
        buckets_by_la.setdefault(cand.amp.cost(), []).append(cand)
    per_la_cap = max(8, limit // max(1, min(3, len(buckets_by_la))))
    merged = []
    for la in sorted(buckets_by_la):
        ranked_la = sorted(buckets_by_la[la], key=lambda p: _positive_efficiency_rank(p, arch))
        merged.extend(ranked_la[:per_la_cap])
    reservoir[:] = sorted(merged, key=lambda p: _positive_efficiency_rank(p, arch))[:limit]


def _pick_stratified_positive(rng, positive_pool, arch=None):
    """Select an amplifier-bearing individual uniformly across distinct |A| sizes."""
    by_la = {}
    for p in positive_pool:
        if p.amp.cost() > 0:
            by_la.setdefault(p.amp.cost(), []).append(p)
    if not by_la:
        return rng.choice(positive_pool)
    chosen_la = rng.choice(list(by_la.keys()))
    group = by_la[chosen_la]
    if len(group) == 1:
        return group[0]
    a, b = rng.sample(group, 2)
    return a if _positive_efficiency_rank(a, arch) <= _positive_efficiency_rank(b, arch) else b


def _relative_envelope_gap(ind, arch):
    """Smallest log10 ratio between any rung of ind and the archive envelope."""
    best_gap = np.inf
    for q in ind.ray:
        if not np.isfinite(q.err) or q.err <= 0:
            continue
        env = arch.envelope(q.cost)
        if not np.isfinite(env) or env <= 0:
            return 0.0
        gap = math.log10(max(q.err, 1e-300) / max(env, 1e-300))
        if gap < best_gap:
            best_gap = gap
    return best_gap


def _select_parent(rng, arch, pool, positive_pool, root):
    """Cost-stratified Pareto selection: balance archive elites, k>0 rays, and near-front pool."""
    elites = [entry[1] for entry in arch.best.values()]
    u = rng.random()
    if elites and u < 0.55:
        # Uniform across distinct cost slots in Archive so larger cores (5..10 ops) get equal mutation budget.
        return rng.choice(elites)
    if positive_pool and u < 0.82:
        return _pick_stratified_positive(rng, positive_pool, arch)
    if pool:
        if len(pool) == 1:
            return pool[0]
        a, b = rng.sample(pool, 2)
        return a if _relative_envelope_gap(a, arch) <= _relative_envelope_gap(b, arch) else b
    return root


def _prune_pool(pool, arch, root, margin, limit=150):
    """Retain structurally distinct candidates closest to the current Pareto envelope."""
    by_struct = {}
    for p in pool:
        if p is root:
            continue
        gap = _relative_envelope_gap(p, arch)
        if gap > margin + 1.25:
            continue
        sig = (_program_structure(p.core), _program_structure(p.amp))
        prev = by_struct.get(sig)
        if prev is None or gap < prev[0]:
            by_struct[sig] = (gap, p)
    ranked = [item[1] for item in sorted(by_struct.values(), key=lambda t: t[0])[:limit - 1]]
    return [root] + ranked


def _init_worker_env():
    """Pin BLAS/OpenMP libraries inside worker processes to 1 thread to prevent CPU thrashing."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)
    except Exception:
        pass


def _evaluate_candidate_worker(task):
    """Picklable worker entry point for multi-process evaluation on Windows/POSIX."""
    (target_name, core, amp, effective_K, free, key, bt, beta_warm_ray,
     use_racing, margin, envelopes, child_seed) = task
    tg = TARGETS[target_name]
    rng = random.Random(child_seed)
    local_stats = {
        "cheap_fit_seconds": 0.0,
        "cheap_rung_fits": 0,
        "raced_out": 0,
        "full": 0,
        "full_fit_seconds": 0.0,
        "full_rung_fits": 0,
        "pullback_calls": 0,
        "pullback_success": 0,
        "pullback_failure": 0,
        "pullback_fallback": 0,
        "pullback_duplicate_skips": 0,
        "pullback_warm_unavailable": 0,
    }
    if use_racing:
        t0 = time.perf_counter()
        ray_c = eval_ray(core, amp, effective_K, tg, free, cheap=True, rng=rng,
                         pullback_stats=local_stats, beta_warm_ray=beta_warm_ray)
        local_stats["cheap_fit_seconds"] += time.perf_counter() - t0
        local_stats["cheap_rung_fits"] += len(ray_c)
        eff_margin = margin + (0.25 if core.cost() >= 6 else 0.0)
        passed = any(
            r_.err <= envelopes.get(r_.cost, np.inf) * (10.0 ** eff_margin)
            for r_ in ray_c
        )
        if not passed:
            local_stats["raced_out"] = 1
            return None, key, local_stats

    local_stats["full"] = 1
    t0 = time.perf_counter()
    ray = eval_ray(core, amp, effective_K, tg, free, rng=rng, bucket_theta=bt,
                   pullback_stats=local_stats, beta_warm_ray=beta_warm_ray)
    local_stats["full_fit_seconds"] += time.perf_counter() - t0
    local_stats["full_rung_fits"] += len(ray)
    return (core, amp, ray), key, local_stats


SEARCH_MODES = ("zero-knowledge", "theory-guided", "no-amp")


def _propose_child(par, rng, mode, max_core, LA, allow_sqrt, stats,
                   arch=None, positive_pool=None):
    core, amp = par.core.copy(), par.amp.copy()
    if mode == "no-amp":
        core = mutate(core, rng, max_core, allow_sqrt=allow_sqrt)
        amp = identity()
        return core, amp, None

    # Modular crossover (20%): pair an Archive elite's Core with a stratified k>0 Amplifier.
    if (arch is not None and arch.best and positive_pool and rng.random() < 0.20):
        core_donor = rng.choice(list(arch.best.values()))[1]
        amp_donor = _pick_stratified_positive(rng, positive_pool, arch)
        if amp_donor.amp.cost() > 0:
            core = core_donor.core.copy()
            amp = amp_donor.amp.copy()
            if rng.random() < 0.35:
                core = mutate(core, rng, max_core, allow_sqrt=allow_sqrt)
            core.simplify(); amp.simplify()
            stats["crossover"] = stats.get("crossover", 0) + 1
            return core, amp, amp_donor.ray

    r = rng.random()
    if r < 0.68:
        core = mutate(core, rng, max_core, allow_sqrt=allow_sqrt)
    elif r < 0.90:
        amp = mutate(amp, rng, LA, allow_sqrt=allow_sqrt)
    elif r < 0.96:
        folded_core, count = fold_square_tail(core)
        if count and (amp.cost() == 0 or is_square_amp(amp)):
            if amp.cost() == 0:
                amp = square_amp()
            core = folded_core
            stats["fold"] += 1
        else:
            core = mutate(core, rng, max_core, allow_sqrt=allow_sqrt)
    else:
        if amp.cost() > 0:
            unfolded = unfold(core, amp)
            core = unfolded if unfolded.cost() <= max_core else par.core.copy()

    core.simplify(); amp.simplify()
    # Canonicalize self-product tails discovered in Core into an empty/square Amplifier (Proposal Sec. 3.1).
    folded_core, count = fold_square_tail(core)
    if count and (amp.cost() == 0 or is_square_amp(amp)):
        if amp.cost() == 0:
            amp = square_amp()
        core = folded_core.simplify()
        stats["fold"] += 1
    return core, amp, None


def search(tg, K=3, LA=3, max_core=12, budget_s=60, seed=0, margin=0.35, verbose=True,
           use_racing=True, use_fingerprint=True, mode="zero-knowledge", workers=1):
    if mode not in SEARCH_MODES:
        raise ValueError(f"unknown search mode {mode!r}; expected one of {SEARCH_MODES}")
    workers = max(1, int(workers))
    rng = random.Random(seed)
    effective_K = 0 if mode == "no-amp" else K
    arch, pool, positive_pool, buckets = Archive(), [], [], {}
    theory_seeded = int(mode == "theory-guided")
    stats = dict(mode=mode, workers=workers, children=0, raced_out=0,
                 fingerprint_invalid=0, full=0, fold=0, crossover=0,
                 bucket_hits=0, frozen=0,
                 cheap_rung_fits=0, full_rung_fits=0, cheap_fit_seconds=0.0,
                 full_fit_seconds=0.0, pullback_calls=0, pullback_success=0,
                 pullback_failure=0, pullback_fallback=0,
                 pullback_duplicate_skips=0,
                 pullback_warm_unavailable=0,
                 positive_k_candidates=0, theory_prior_seeded=theory_seeded)
    init_amp = theory_amplifier(tg.name) if mode == "theory-guided" else identity()
    root = Individual(identity(), init_amp)
    root.ray = [RayPoint(0, 0, 1e9, np.zeros(0), np.zeros((0, 0)))]
    pool.append(root)
    t0 = time.time(); run_clock = time.perf_counter(); last = 0
    thresholds = (1e-3, 1e-6, 1e-9, 1e-12)
    milestones = {f"{value:.0e}": None for value in thresholds}

    def _absorb_evaluated(core, amp, ray, key):
        elapsed = time.perf_counter() - run_clock
        for threshold in thresholds:
            label = f"{threshold:.0e}"
            if milestones[label] is None:
                attained = [point for point in ray if point.err <= threshold]
                if attained:
                    milestones[label] = {
                        "seconds": elapsed,
                        "cost": min(point.cost for point in attained),
                    }
        if key is not None and ray:
            b = min(ray, key=lambda q: q.err)
            if len(b.theta) == key[0] and np.isfinite(b.err):
                buckets[key] = b.theta
        ind = Individual(core.copy(), amp.copy(), ray)
        _inherit_fitted_parameters(ind)
        if _positive_rung_score(ind) < np.inf:
            stats["positive_k_candidates"] += 1
            _retain_positive_candidate(positive_pool, ind, arch=arch)
        arch.add(ind)
        if _relative_envelope_gap(ind, arch) <= margin + 1.0:
            pool.append(ind)
            if len(pool) > 150:
                pool[:] = _prune_pool(pool, arch, root, margin, limit=150)

    def _prepare_task():
        par = _select_parent(rng, arch, pool, positive_pool, root)
        core, amp, donor_ray = _propose_child(
            par, rng, mode, max_core, LA, tg.allow_sqrt, stats,
            arch=arch, positive_pool=positive_pool,
        )
        stats["children"] += 1
        if donor_ray is not None:
            beta_warm_ray = donor_ray
        else:
            beta_warm_ray = (par.ray if _program_structure(amp) ==
                             _program_structure(par.amp) else None)
        if use_fingerprint:
            key, free = fingerprint(core, rng)
            if key[1] < 0:
                stats["fingerprint_invalid"] += 1
                return None
            if key[0] > key[1]:
                stats["frozen"] += key[0] - key[1]
            free[np.asarray(core.fixed_const_indices(), dtype=int)] = False
        else:
            key = None
            free = np.ones(core.n_consts(), bool)
            free[np.asarray(core.fixed_const_indices(), dtype=int)] = False
        bt = buckets.get(key) if key is not None else None
        if bt is not None:
            stats["bucket_hits"] += 1
        max_cost = max_core + effective_K * max(1, LA)
        envelopes = {c: arch.envelope(c) for c in range(max_cost + 1)}
        child_seed = rng.randrange(1 << 30)
        return (tg.name, core, amp, effective_K, free, key, bt,
                beta_warm_ray, use_racing, margin, envelopes, child_seed)

    if workers == 1:
        while time.time() - t0 < budget_s:
            task = _prepare_task()
            if task is None:
                continue
            result, key, local_st = _evaluate_candidate_worker(task)
            for sk, sv in local_st.items():
                stats[sk] += sv
            if result is not None:
                _absorb_evaluated(result[0], result[1], result[2], key)
            if verbose and time.time() - last > 10:
                last = time.time()
                print(f"[{last - t0:5.0f}s] children={stats['children']} full={stats['full']} "
                      f"front={[(c, f'{e:.1e}') for c, e in arch.front()][:12]}", flush=True)
    else:
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ.setdefault(var, "1")
        max_inflight = workers * 2
        inflight = set()
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker_env) as ex:
            while time.time() - t0 < budget_s or inflight:
                while time.time() - t0 < budget_s and len(inflight) < max_inflight:
                    task = _prepare_task()
                    if task is None:
                        if stats["children"] % 64 == 0 and time.time() - t0 >= budget_s:
                            break
                        continue
                    inflight.add(ex.submit(_evaluate_candidate_worker, task))
                if not inflight:
                    break
                done, inflight = wait(inflight, timeout=0.5, return_when=FIRST_COMPLETED)
                for fut in done:
                    result, key, local_st = fut.result()
                    for sk, sv in local_st.items():
                        stats[sk] += sv
                    if result is not None:
                        _absorb_evaluated(result[0], result[1], result[2], key)
                if verbose and time.time() - last > 10:
                    last = time.time()
                    print(f"[{last - t0:5.0f}s] children={stats['children']} full={stats['full']} "
                          f"front={[(c, f'{e:.1e}') for c, e in arch.front()][:12]}", flush=True)

    stats["wall_seconds"] = time.time() - t0
    stats["wall_budget_seconds"] = budget_s
    stats["positive_k_pool"] = len(positive_pool)
    stats["milestone_seconds"] = milestones
    return arch, stats
