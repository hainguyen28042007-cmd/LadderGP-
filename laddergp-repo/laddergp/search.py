"""Ray evaluation, archive management, and outer structural search."""
import math, random, time
from dataclasses import dataclass, field
import numpy as np
from .dag import (Prog, identity, mutate, new_const, fold_square_tail,
                  is_square_amp, square_amp, theory_amplifier, unfold)
from .fingerprints import fingerprint
from .fitting import fit_minimax, fitness_score, max_err, pullback_warm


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
             restarts=2, bucket_theta=None, pullback_stats=None,
             beta_warm_ray=None):
    nA = amp.n_consts(); la = amp.cost()
    th = core.consts() if theta0 is None else np.array(theta0, float)
    n_nodes, iters, lawson = (64, 15, 0) if cheap else (400, 40, 6)
    ray, prev_b = [], np.zeros((0, nA))
    xt = tg.test(1001 if cheap else 4001); gt = tg.g(xt)
    for k in range(K + 1):
        if k > 0 and la == 0:
            break  # identity amplifier: all rungs coincide with k = 0
        base = amp.consts()
        if k > 0:
            inherited = next((q for q in beta_warm_ray or () if q.k == k), None)
            inherited_betas = (np.asarray(inherited.betas, dtype=float).reshape(k, nA)
                               if inherited is not None and
                               np.asarray(inherited.betas).size == k * nA else None)
            # Refit the lower rungs on this candidate, but seed the newly added
            # rung with the corresponding fitted beta from its parent.
            new_beta = inherited_betas[-1] if inherited_betas is not None else base
            b0 = np.vstack([prev_b, new_beta[None, :]])
        else:
            b0 = np.zeros((0, nA))
        cands = [th]
        if k == 0 and not cheap and rng is not None:
            if bucket_theta is not None and len(bucket_theta) == len(th): cands.append(bucket_theta)
            for _ in range(restarts):
                cands.append(np.array([new_const(rng) for _ in th]))
        if k > 0:
            warm = pullback_warm(core, amp, k, tg, th, b0, free,
                                 stats=pullback_stats)
            _append_distinct_warm_start(cands, warm, pullback_stats)
        best = None
        for c in cands:
            t_, b_, e_ = fit_minimax(core, amp, k, tg, c, b0, free, n_nodes, iters, lawson)
            _, s_ = _validation_score(core, amp, t_, b_, xt, gt, tg)
            if best is None or s_ < best[3]: best = (t_, b_, e_, s_)
        th_, b_, _, _ = best
        e, score = _validation_score(core, amp, th_, b_, xt, gt, tg)
        ray.append(RayPoint(k, core.cost() + k * la, e, th_.copy(),
                            np.array(b_), score))
        th, prev_b = th_, np.array(b_).reshape(k, nA) if k > 0 else prev_b
    if not cheap and la > 0 and len(ray) > 1:
        # descending pass: continue from the best rung down to k = 0 (pull-back warm start), keep improvements
        top = min(range(len(ray)), key=lambda i: ray[i].err)
        th = ray[top].theta
        for k in range(top - 1, -1, -1):
            b0 = ray[top].betas.reshape(top, nA)[:k] if k > 0 else np.zeros((0, nA))
            cands = []
            warm = pullback_warm(core, amp, k, tg, th, b0, free,
                                 stats=pullback_stats)
            if not _append_distinct_warm_start(cands, warm, pullback_stats):
                th = ray[k].theta
                continue
            best = None
            for c in cands:
                t_, b_, e_ = fit_minimax(core, amp, k, tg, c, b0, free, 400, 40, 6)
                _, s_ = _validation_score(core, amp, t_, b_, xt, gt, tg)
                if best is None or s_ < best[3]: best = (t_, b_, e_, s_)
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
        """Discrete HV: sum max(0, a(c)-0) for integer costs c=1..cmax.

        Reference quality is a=0 and the cost window is fixed by cmax. This is
        a reproducible discrete summary, not a continuous Pareto hypervolume.
        """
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


def _retain_positive_candidate(reservoir, ind, limit=32):
    """Keep a bounded, structurally diverse reservoir of fitted k>0 candidates."""
    score = _positive_rung_score(ind)
    if not np.isfinite(score):
        return
    key = (_program_structure(ind.core), _program_structure(ind.amp))
    by_structure = {
        (_program_structure(p.core), _program_structure(p.amp)): p
        for p in reservoir
    }
    old = by_structure.get(key)
    if old is None or score < _positive_rung_score(old):
        by_structure[key] = ind
    reservoir[:] = sorted(by_structure.values(), key=_positive_rung_score)[:limit]

SEARCH_MODES = ("zero-knowledge", "theory-guided", "no-amp")


def search(tg, K=3, LA=3, max_core=12, budget_s=60, seed=0, margin=0.75, verbose=True,
           use_racing=True, use_fingerprint=True, mode="zero-knowledge"):
    if mode not in SEARCH_MODES:
        raise ValueError(f"unknown search mode {mode!r}; expected one of {SEARCH_MODES}")
    rng = random.Random(seed)
    effective_K = 0 if mode == "no-amp" else K
    arch, pool, positive_pool, buckets = Archive(), [], [], {}
    theory_seeded = int(mode == "theory-guided")
    stats = dict(mode=mode, children=0, raced_out=0, fingerprint_invalid=0, full=0,
                 fold=0,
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
    thresholds = (1e-3, 1e-4, 1e-5)
    milestones = {f"{value:.0e}": None for value in thresholds}
    while time.time() - t0 < budget_s:
        # The separate reservoir prevents positive-rung structures from being
        # lost merely because they do not improve the global archive this time.
        parents = list(pool)
        seen_ids = {id(p) for p in parents}
        parents.extend(p for p in positive_pool if id(p) not in seen_ids)
        par = rng.choice(parents)
        core, amp = par.core.copy(), par.amp.copy()
        if mode == "no-amp":
            core = mutate(core, rng, max_core, allow_sqrt=tg.allow_sqrt)
            amp = identity()
        else:
            r = rng.random()
            if r < 0.70:
                core = mutate(core, rng, max_core, allow_sqrt=tg.allow_sqrt)
            elif r < 0.90:
                amp = mutate(amp, rng, LA, allow_sqrt=tg.allow_sqrt)
            elif r < 0.97:
                folded_core, count = fold_square_tail(core)
                if count and (amp.cost() == 0 or is_square_amp(amp)):
                    if amp.cost() == 0:
                        amp = square_amp()
                    core = folded_core
                    stats["fold"] += 1
                else:
                    core = mutate(core, rng, max_core, allow_sqrt=tg.allow_sqrt)
            else:
                if amp.cost() > 0:
                    unfolded = unfold(core, amp)
                    core = unfolded if unfolded.cost() <= max_core else par.core.copy()
        stats["children"] += 1
        beta_warm_ray = (par.ray if _program_structure(amp) ==
                         _program_structure(par.amp) else None)
        key, free = (None, None)
        if use_fingerprint:
            key, free = fingerprint(core, rng)
            if key[1] < 0: stats["fingerprint_invalid"] += 1; continue
            if key[0] > key[1]: stats["frozen"] += key[0] - key[1]
            free[np.asarray(core.fixed_const_indices(), dtype=int)] = False
        else:
            free = np.ones(core.n_consts(), bool)
            free[np.asarray(core.fixed_const_indices(), dtype=int)] = False
        if use_racing:
            fit_t0 = time.perf_counter()
            ray = eval_ray(core, amp, effective_K, tg, free, cheap=True, rng=rng,
                           pullback_stats=stats, beta_warm_ray=beta_warm_ray)
            stats["cheap_fit_seconds"] += time.perf_counter() - fit_t0
            stats["cheap_rung_fits"] += len(ray)
            if not any(r_.err <= arch.envelope(r_.cost) * 10 ** margin for r_ in ray):
                stats["raced_out"] += 1; continue
        stats["full"] += 1
        bt = buckets.get(key) if key is not None else None
        if bt is not None: stats["bucket_hits"] += 1
        fit_t0 = time.perf_counter()
        ray = eval_ray(core, amp, effective_K, tg, free, rng=rng, bucket_theta=bt,
                       pullback_stats=stats, beta_warm_ray=beta_warm_ray)
        stats["full_fit_seconds"] += time.perf_counter() - fit_t0
        stats["full_rung_fits"] += len(ray)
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
            if len(b.theta) == key[0]: buckets[key] = b.theta
        ind = Individual(core.copy(), amp.copy(), ray)
        _inherit_fitted_parameters(ind)
        if _positive_rung_score(ind) < np.inf:
            stats["positive_k_candidates"] += 1
            _retain_positive_candidate(positive_pool, ind)
        if arch.add(ind):
            pool.append(ind)
            if len(pool) > 150:
                pool = [p for p in pool if p is root or any(
                    q.err <= arch.envelope(q.cost) * 10 ** (margin + 1) for q in p.ray)][:150]
        if verbose and time.time() - last > 10:
            last = time.time()
            print(f"[{last - t0:5.0f}s] children={stats['children']} full={stats['full']} "
                  f"front={[(c, f'{e:.1e}') for c, e in arch.front()][:12]}", flush=True)
    stats["wall_seconds"] = time.time() - t0
    stats["wall_budget_seconds"] = budget_s
    stats["positive_k_pool"] = len(positive_pool)
    stats["milestone_seconds"] = milestones
    return arch, stats
