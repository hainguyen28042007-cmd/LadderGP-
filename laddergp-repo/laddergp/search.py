"""Ray evaluation, archive management, and outer structural search."""
import math, random, time
from dataclasses import dataclass, field
import numpy as np
from .dag import (Prog, identity, mutate, mutate_square, new_const,
                  fold_square_tail, is_affine_amp, is_square_amp,
                  is_theory_square_amp, square_amp, theory_square_amp,
                  canonicalize_input_self_division, unfold)
from .fingerprints import fingerprint
from .fitting import (fit_minimax, fitness_score, max_err, max_ulp_error,
                      pullback_warm)


@dataclass
class RayPoint:
    k: int
    cost: int
    err: float
    theta: np.ndarray
    betas: np.ndarray
    ulp: float = np.inf
    score: float = np.inf

def _validation_score(core, amp, theta, betas, xt, gt, tg, *, use_ulp):
    """Score a fitted point on validation data, optionally including float32."""
    err = max_err(core, amp, theta, betas, xt, gt, tg.kind)
    score = fitness_score(core, amp, err, theta, betas)
    ulp = np.inf
    if use_ulp and tg.kind == "rel":
        ulp = max_ulp_error(core, amp, theta, betas, xt, tg)
        score *= 1.0 + 0.05 * np.log1p(min(ulp, 1e12))
        # Once a candidate is already accurate in float64, reject clearly
        # unstable float32 realizations from the archive competition.
        if err < 1e-2 and ulp > 4096.0:
            score = np.inf
    return err, ulp, score

def eval_ray(core, amp, K, tg, free, theta0=None, betas0=None, *, cheap=False, rng=None,
             restarts=2, bucket_theta=None, pullback_stats=None):
    nA = amp.n_consts(); la = amp.cost()
    th = core.consts() if theta0 is None else np.array(theta0, float)
    n_nodes, iters, lawson = (64, 15, 0) if cheap else (400, 40, 6)
    ray, prev_b = [], np.zeros((0, nA))
    xt = tg.test(1001 if cheap else 4001); gt = tg.g(xt)
    for k in range(K + 1):
        if k > 0 and la == 0:
            break  # identity amplifier: all rungs coincide with k = 0
        base = amp.consts()
        b0 = np.vstack([prev_b, base[None, :]]) if k > 0 else np.zeros((0, nA))
        cands = [th]
        if k == 0 and not cheap and rng is not None:
            if bucket_theta is not None and len(bucket_theta) == len(th): cands.append(bucket_theta)
            for _ in range(restarts):
                cands.append(np.array([new_const(rng) for _ in th]))
        if k > 0:
            cands.append(pullback_warm(core, amp, k, tg, th, b0, free,
                                       stats=pullback_stats))
        best = None
        for c in cands:
            t_, b_, e_ = fit_minimax(core, amp, k, tg, c, b0, free, n_nodes, iters, lawson)
            _, _, s_ = _validation_score(core, amp, t_, b_, xt, gt, tg,
                                         use_ulp=not cheap)
            if best is None or s_ < best[3]: best = (t_, b_, e_, s_)
        th_, b_, _, _ = best
        e, ulp, score = _validation_score(core, amp, th_, b_, xt, gt, tg,
                                          use_ulp=not cheap)
        ray.append(RayPoint(k, core.cost() + k * la, e, th_.copy(),
                            np.array(b_), ulp, score))
        th, prev_b = th_, np.array(b_).reshape(k, nA) if k > 0 else prev_b
    if not cheap and la > 0 and len(ray) > 1:
        # descending pass: continue from the best rung down to k = 0 (pull-back warm start), keep improvements
        top = min(range(len(ray)), key=lambda i: ray[i].err)
        th = ray[top].theta
        for k in range(top - 1, -1, -1):
            b0 = ray[top].betas.reshape(top, nA)[:k] if k > 0 else np.zeros((0, nA))
            cands = [pullback_warm(core, amp, k, tg, th, b0, free,
                                   stats=pullback_stats)]
            best = None
            for c in cands:
                t_, b_, e_ = fit_minimax(core, amp, k, tg, c, b0, free, 400, 40, 6)
                _, _, s_ = _validation_score(core, amp, t_, b_, xt, gt, tg,
                                             use_ulp=True)
                if best is None or s_ < best[3]: best = (t_, b_, e_, s_)
            e, ulp, score = _validation_score(core, amp, best[0], best[1], xt, gt, tg,
                                              use_ulp=True)
            if score < ray[k].score:
                ray[k] = RayPoint(k, core.cost() + k * la, e, best[0].copy(),
                                  np.array(best[1]), ulp, score)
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
                ind.core, ind.amp, r.err, r.theta, r.betas)
            old = self.best.get(r.cost)
            old_r = (next((q for q in old[1].ray if q.k == old[2]), None)
                     if old is not None else None)
            old_score = (old_r.score if old_r is not None and np.isfinite(old_r.score)
                         else fitness_score(old[1].core, old[1].amp, old[0],
                                            old_r.theta, old_r.betas)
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

def search(tg, K=3, LA=3, max_core=12, budget_s=60, seed=0, margin=0.75, verbose=True,
           use_racing=True, use_fingerprint=True, fixed_identity_amp=False):
    rng = random.Random(seed)
    arch, pool, buckets = Archive(), [], {}
    stats = dict(children=0, raced_out=0, fingerprint_invalid=0, full=0, fold=0,
                 fold_attempts=0, fold_tail_found=0, fold_rejected_amp=0,
                 fold_auto=0,
                 square_mutations=0,
                 linear_rejected=0, theory_rejected=0, bucket_hits=0, frozen=0,
                 cheap_rung_fits=0, full_rung_fits=0, cheap_fit_seconds=0.0,
                 full_fit_seconds=0.0, pullback_calls=0, pullback_success=0,
                 pullback_failure=0, pullback_square_calls=0,
                 pullback_square_success=0, pullback_square_failure=0,
                 pullback_fallback=0)
    root = Individual(identity(), identity())
    root.ray = [RayPoint(0, 0, 1e9, np.zeros(0), np.zeros((0, 0)))]
    pool.append(root)
    # Give the population one valid square-ladder seed so the directed
    # mutation and pull-back path are reachable from generation zero.
    pool.append(Individual(identity(), theory_square_amp()))
    t0 = time.time(); last = 0
    while time.time() - t0 < budget_s:
        par = rng.choice(pool)
        core, amp = par.core.copy(), par.amp.copy()
        r = rng.random()
        if r < 0.70 or fixed_identity_amp:
            core = mutate(core, rng, max_core)
            # Canonicalize a tail created by the ordinary Core mutation
            # immediately; otherwise the same repeated squaring can remain
            # hidden in Core and never become an amplifier rung.
            stats["fold_attempts"] += 1
            c2, s = fold_square_tail(core)
            if s > 0:
                stats["fold_tail_found"] += 1
            if s > 0 and (amp.cost() == 0 or is_square_amp(amp) or
                           is_theory_square_amp(amp)):
                if amp.cost() == 0 or is_square_amp(amp): amp = theory_square_amp()
                core = c2; stats["fold"] += 1; stats["fold_auto"] += 1
            elif s > 0:
                stats["fold_rejected_amp"] += 1
        elif r < 0.85:
            if tg.name == "exp2":
                amp = theory_square_amp()
            elif rng.random() < 0.5:
                amp = mutate_square(amp, rng, LA)
                stats["square_mutations"] += 1
            else:
                amp = mutate(amp, rng, LA)
        elif r < 0.97:
            stats["fold_attempts"] += 1
            c2, s = fold_square_tail(core)
            if s > 0:
                stats["fold_tail_found"] += 1
            if s > 0 and (amp.cost() == 0 or is_square_amp(amp)):
                if amp.cost() == 0 or is_square_amp(amp): amp = theory_square_amp()
                core = c2; stats["fold"] += 1
            else:
                if s > 0: stats["fold_rejected_amp"] += 1
                core = mutate(core, rng, max_core)
                stats["fold_attempts"] += 1
                c2, s = fold_square_tail(core)
                if s > 0:
                    stats["fold_tail_found"] += 1
                if s > 0 and (amp.cost() == 0 or is_square_amp(amp) or
                               is_theory_square_amp(amp)):
                    if amp.cost() == 0: amp = square_amp()
                    core = c2; stats["fold"] += 1; stats["fold_auto"] += 1
                elif s > 0:
                    stats["fold_rejected_amp"] += 1
        else:
            if amp.cost() > 0: core = unfold(core, amp); core = core if core.cost() <= max_core else par.core.copy()
        stats["children"] += 1
        if tg.name in {"exp2", "tanh", "log1p"}:
            core = canonicalize_input_self_division(core)
        # This prior is intentionally target-specific: exp2 is the target for
        # which repeated squaring is the intended amplifier family. Other
        # targets must retain the general amplifier search space.
        if tg.name == "exp2" and amp.cost() > 0 and not is_theory_square_amp(amp):
            stats["theory_rejected"] += 1
            continue
        if tg.name == "exp2" and is_affine_amp(amp):
            stats["linear_rejected"] += 1
            continue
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
            ray = eval_ray(core, amp, K, tg, free, cheap=True, rng=rng,
                           pullback_stats=stats)
            stats["cheap_fit_seconds"] += time.perf_counter() - fit_t0
            stats["cheap_rung_fits"] += len(ray)
            if not any(r_.err <= arch.envelope(r_.cost) * 10 ** margin for r_ in ray):
                stats["raced_out"] += 1; continue
        stats["full"] += 1
        bt = buckets.get(key) if key is not None else None
        if bt is not None: stats["bucket_hits"] += 1
        fit_t0 = time.perf_counter()
        ray = eval_ray(core, amp, K, tg, free, rng=rng, bucket_theta=bt,
                       pullback_stats=stats)
        stats["full_fit_seconds"] += time.perf_counter() - fit_t0
        stats["full_rung_fits"] += len(ray)
        if key is not None and ray:
            b = min(ray, key=lambda q: q.err)
            if len(b.theta) == key[0]: buckets[key] = b.theta
        ind = Individual(core.copy(), amp.copy(), ray)
        best = min(ray, key=lambda q: q.err)
        ind.core.set_consts(ray[0].theta if len(ray[0].theta) == core.n_consts() else core.consts())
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
    return arch, stats
