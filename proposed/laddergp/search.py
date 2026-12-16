"""Ray evaluation, archive management, and outer structural search."""
from collections import deque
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
    theta_lo: np.ndarray = None
    betas_lo: np.ndarray = None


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
             beta_warm_ray=None, max_total_ops=18, envelopes=None, margin=0.35,
             use_pullback=True, use_lawson=True, use_lm=True, opt="lm", precision="f64"):
    if not use_lm and opt == "lm":
        opt = "powell"
    nA = amp.n_consts(); la = amp.cost()
    amp_degen = la > 0 and is_degenerate_amp(amp)
    th = core.consts() if theta0 is None else np.array(theta0, float)
    n_nodes, iters, lawson = (48, 18, 1 if use_lawson else 0) if cheap else (300, 45, 6 if use_lawson else 0)
    ray, prev_b = [], np.zeros((0, nA))
    xt = tg.test(801 if cheap else 4001); gt = tg.g(xt)
    has_free_core = bool(len(th) and np.any(free))
    has_div = core.has_division()
    eff_restarts = restarts if has_div else min(2, restarts)
    x_probe = tg.nodes(32) if has_div else None

    for k in range(K + 1):
        if k > 0 and (la == 0 or amp_degen or core.cost() + k * la > max_total_ops):
            break  # skip degenerate or overly bloated rungs
        base = amp.consts()
        if k > 0:
            inherited = next((q for q in beta_warm_ray or () if q.k == k), None)
            inherited_betas = (np.asarray(inherited.betas, dtype=float).reshape(k, nA)
                               if inherited is not None and
                               np.asarray(inherited.betas).size == k * nA else None)
            # Preserve `prev_b` on the OUTER rungs (which already invert target g)
            # and prepend the new rung at the INNERMOST position (index 0).
            inner_seed = (inherited_betas[0] if inherited_betas is not None
                          else (prev_b[0] if len(prev_b) else base))
            b0 = np.vstack([inner_seed[None, :], prev_b])
        else:
            b0 = np.zeros((0, nA))
        cands = [th]
        if k == 0 and has_free_core and rng is not None:
            if bucket_theta is not None and len(bucket_theta) == len(th):
                if not has_div or core.is_pole_free(x_probe, bucket_theta):
                    _append_distinct_warm_start(cands, bucket_theta)
            n_rs = (3 if has_div else 1) if cheap else eff_restarts
            if has_div:
                for pf_th in core.sample_pole_free_thetas(x_probe, rng, n_rs):
                    _append_distinct_warm_start(cands, pf_th)
            else:
                for idx_r in range(n_rs):
                    hi_exp = 1.5 if idx_r % 2 == 0 else 3.8
                    cands.append(np.array([new_const(rng, -2.0, hi_exp) for _ in th]))
        if use_pullback and k > 0 and has_free_core and (not cheap or nA == 0):
            high_acc = bool(ray and ray[0].err < 1e-5)
            pb_nodes, pb_iters = (48, 30) if cheap else ((160, 220) if high_acc else (112, 80))
            warm = pullback_warm(core, amp, k, tg, th, b0, free,
                                 n_nodes=pb_nodes, iters=pb_iters,
                                 stats=pullback_stats, use_lm=use_lm, opt=opt)
            _append_distinct_warm_start(cands, warm, pullback_stats)
        best = None
        if cheap and len(cands) > 1:
            # Screen candidate starts quickly on k=0/pull-back with 0 Lawson steps, then refine only the winner.
            best_init = None
            for c in cands:
                t_, b_, e_ = fit_minimax(core, amp, k, tg, c, b0, free, n_nodes, 10, 0, use_lm=use_lm, opt=opt)
                if best_init is None or e_ < best_init[2]:
                    best_init = (t_, b_, e_)
            t_, b_, e_ = fit_minimax(core, amp, k, tg, best_init[0], best_init[1], free, n_nodes, iters, lawson, use_lm=use_lm, opt=opt)
            _, s_ = _validation_score(core, amp, t_, b_, xt, gt, tg)
            best = (t_, b_, e_, s_)
        else:
            if len(cands) > 2:
                scored_inits = []
                for c in cands:
                    t_, b_, e_ = fit_minimax(core, amp, k, tg, c, b0, free, 96, 22, 1 if use_lawson else 0, use_lm=use_lm, opt=opt)
                    scored_inits.append((e_, t_, b_))
                scored_inits.sort(key=lambda item: item[0])
                polish_cands = [(item[1], item[2]) for item in scored_inits[:2]]
            else:
                polish_cands = [(c, b0) for c in cands]
            for c_th, c_b in polish_cands:
                t_, b_, e_ = fit_minimax(core, amp, k, tg, c_th, c_b, free, n_nodes, 40, 6 if use_lawson else 0, use_lm=use_lm, opt=opt)
                _, s_ = _validation_score(core, amp, t_, b_, xt, gt, tg)
                if best is None or s_ < best[3]:
                    best = (t_, b_, e_, s_)
        th_, b_, _, _ = best
        e, score = _validation_score(core, amp, th_, b_, xt, gt, tg)
        th_lo, b_lo = None, None
        if precision == "dd" and not cheap and np.isfinite(e) and e < 1e-10:
            from .dd import dd_polish, get_dd_grid, max_err_dd
            x_dd, gf_h, gf_l = get_dd_grid(tg, n_nodes, is_nodes=True)
            xt_dd, gth, gtl = get_dd_grid(tg, 4001, is_nodes=False)
            th_l0 = (ray[-1].theta_lo.copy()
                     if (k > 0 and ray and ray[-1].theta_lo is not None and len(ray[-1].theta_lo) == len(th_))
                     else np.zeros_like(th_))
            bs_arr = np.asarray(b_, dtype=float)
            bs_l0 = np.zeros_like(bs_arr)
            th_h2, th_l2, bs_h2, bs_l2, _ = dd_polish(
                core, amp, k, x_dd, gf_h, gf_l, tg.kind,
                th_, th_l0, bs_arr, bs_l0, free,
                steps=25, lawson_steps=2,
            )
            e_dd = max_err_dd(core, amp, th_h2, th_l2, bs_h2, bs_l2, xt_dd, gth, gtl, tg.kind)
            if np.isfinite(e_dd) and e_dd < e:
                th_, b_, th_lo, b_lo, e = th_h2, bs_h2, th_l2, bs_l2, e_dd
                score = fitness_score(e, th_, b_)
        ray.append(RayPoint(k, core.cost() + k * la, e, th_.copy(),
                            np.array(b_), score, th_lo, b_lo))
        th, prev_b = th_, np.array(b_).reshape(k, nA) if k > 0 else prev_b
        # Early ray cutoff: if rung 1 fails to improve over k=0, skip higher rungs on this amplifier.
        if k == 1 and len(ray) >= 2 and np.isfinite(ray[0].err) and e >= ray[0].err * 0.9:
            break

    if use_pullback and not cheap and la > 0 and not amp_degen and len(ray) > 1 and has_free_core:
        # Descending pass: continue from the best rung down to k = 0 (pull-back warm start), keep improvements.
        top = min(range(len(ray)), key=lambda i: ray[i].err)
        top_env = envelopes.get(ray[top].cost, np.inf) if envelopes is not None else np.inf
        if top > 0 and (envelopes is None or ray[top].err <= top_env * (10.0 ** (margin + 0.5))):
            th = ray[top].theta
            for k in range(top - 1, -1, -1):
                # Keep the outermost `k` rungs from `ray[top]` so A^{-k}(g) stays valid.
                b0 = ray[top].betas.reshape(top, nA)[top - k:] if k > 0 else np.zeros((0, nA))
                cands = []
                warm = pullback_warm(core, amp, k, tg, th, b0, free,
                                     n_nodes=160, iters=220,
                                     stats=pullback_stats, use_lm=use_lm, opt=opt)
                if not _append_distinct_warm_start(cands, warm, pullback_stats):
                    th = ray[k].theta
                    continue
                best = None
                for c in cands:
                    t_, b_, e_ = fit_minimax(core, amp, k, tg, c, b0, free, 300, 35, 5 if use_lawson else 0, use_lm=use_lm, opt=opt)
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
        self.best = {}        # cost -> (err, individual, k)
        self.niche_best = {}  # (cost, is_rational) -> (err, individual, k)

    def envelope(self, cost):
        v = [e for c, (e, _, _) in self.best.items() if c <= cost]
        return min(v) if v else np.inf

    def niche_envelope(self, cost, is_rational):
        v = [e for (c, rat), (e, _, _) in self.niche_best.items()
             if rat == bool(is_rational) and c <= cost]
        return min(v) if v else np.inf

    def add(self, ind):
        """Pure 2-objective Pareto admission on (operations, sampled error)."""
        imp = False
        core_rat = ind.core.has_division()
        amp_rat = ind.amp.has_division()
        for r in ind.ray:
            if not np.isfinite(r.err):
                continue
            # Guard only against numerically degenerate constants (>1e12).
            all_c = np.concatenate([np.asarray(r.theta, float).ravel(),
                                    np.asarray(r.betas, float).ravel()])
            if all_c.size and np.max(np.abs(all_c)) > 1e12:
                continue
            # 1. Global best per operation cost (pure error minimization = accuracy maximization).
            old = self.best.get(r.cost)
            if old is None or r.err < old[0]:
                self.best[r.cost] = (r.err, ind, r.k)
                imp = True

            # 2. Dual structural niche (polynomial vs rational) to preserve rational stepping stones.
            is_rat = bool(core_rat or (r.k > 0 and amp_rat))
            nkey = (r.cost, is_rat)
            n_old = self.niche_best.get(nkey)
            if n_old is None or r.err < n_old[0]:
                self.niche_best[nkey] = (r.err, ind, r.k)
                imp = True
        return imp

    def front(self):
        out, cur = [], np.inf
        for c in sorted(self.best):
            e = self.best[c][0]
            if e < cur: out.append((c, e)); cur = e
        return out

    def hypervolume(self, cmax, cmin=1):
        """Discrete HV: sum max(0, a(c)) for integer costs c=cmin..cmax."""
        hv, cur = 0.0, 0.0
        for c in range(1, cmax + 1):
            e = self.envelope(c)
            cur = max(cur, -math.log10(e)) if np.isfinite(e) and e > 0 else cur
            if c >= cmin:
                hv += cur
        return hv

    def clone_best(self):
        """Return a lightweight immutable copy of current best champions per cost."""
        snap = Archive()
        for c, (err, ind, k) in self.best.items():
            rays = [
                RayPoint(
                    r.k, r.cost, r.err, r.theta.copy(), r.betas.copy(), r.score,
                    None if r.theta_lo is None else r.theta_lo.copy(),
                    None if r.betas_lo is None else r.betas_lo.copy(),
                )
                for r in ind.ray
            ]
            snap.best[c] = (err, Individual(ind.core.copy(), ind.amp.copy(), rays), k)
        return snap

    def evaluate_unseen(self, tg, n_test=100_001, precision="f64", dd_unseen_grid=None):
        """Re-evaluate all Archive champions on the dense unseen test set U (Paper Appendix A.10)."""
        if precision == "dd":
            from .dd import get_dd_unseen, max_err_dd
            xu, ghu, glu = dd_unseen_grid if dd_unseen_grid is not None else get_dd_unseen(tg, n_test)
        else:
            xu = tg.unseen_test(n_test)
            gu = tg.g(xu)
        unseen_best = {}
        for c, (_, ind, k) in sorted(self.best.items()):
            rp = next((q for q in ind.ray if q.k == k), None)
            if rp is None:
                continue
            if precision == "dd":
                bs_h = np.asarray(rp.betas, dtype=float)
                th_l = np.zeros_like(rp.theta) if rp.theta_lo is None else rp.theta_lo
                bs_l = np.zeros_like(bs_h) if rp.betas_lo is None else rp.betas_lo
                eu = max_err_dd(ind.core, ind.amp, rp.theta, th_l, bs_h, bs_l, xu, ghu, glu, tg.kind)
            else:
                eu = max_err(ind.core, ind.amp, rp.theta, rp.betas, xu, gu, tg.kind)
            if np.isfinite(eu):
                unseen_best[c] = (eu, ind, k)
        front_u, cur = [], np.inf
        for c in sorted(unseen_best):
            eu = unseen_best[c][0]
            if eu < cur:
                front_u.append((c, eu))
                cur = eu
        return unseen_best, front_u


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


def _select_niche_elite(rng, arch):
    """Pick an Archive elite with 50/50 balance between rational and polynomial niches."""
    poly_elites = [v[1] for (_, rat), v in arch.niche_best.items() if not rat]
    rat_elites = [v[1] for (_, rat), v in arch.niche_best.items() if rat]
    if poly_elites and rat_elites:
        group = rat_elites if rng.random() < 0.5 else poly_elites
        return rng.choice(group)
    if rat_elites:
        return rng.choice(rat_elites)
    if poly_elites:
        return rng.choice(poly_elites)
    if arch.best:
        return rng.choice(list(arch.best.values()))[1]
    return None


def _select_parent(rng, arch, pool, positive_pool, root):
    """Dual-niche Pareto selection: balance rational/poly elites, k>0 rays, and near-front pool."""
    u = rng.random()
    elite = _select_niche_elite(rng, arch) if u < 0.58 else None
    if elite is not None:
        return elite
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


class AdaptivePursuit:
    """Adaptive Pursuit operator selection (Thierens, GECCO 2005).

    Each arm keeps a running quality estimate ``q``; selection probabilities are
    pursued toward ``p_max`` for the current best arm and ``p_min`` for all others,
    so no variation stream is ever switched off entirely.
    """

    def __init__(self, arms, rng, prior=None, p_min=0.03, alpha=0.15, beta=0.15):
        self.arms = list(arms)
        self.rng = rng
        n = len(self.arms)
        self.p_min = p_min if n > 1 else 1.0
        self.p_max = 1.0 - (n - 1) * self.p_min
        self.alpha, self.beta = alpha, beta
        raw = {a: max(float((prior or {}).get(a, 1.0)), 1e-9) for a in self.arms}
        tot = sum(raw.values())
        # Affine projection keeps every arm >= p_min and the sum exactly 1.
        free_mass = 1.0 - n * self.p_min
        self.p = {a: self.p_min + free_mass * raw[a] / tot for a in self.arms}
        self.prior = dict(self.p)
        self.q = {a: 0.0 for a in self.arms}
        self.n = {a: 0 for a in self.arms}
        self.credit = {a: 0.0 for a in self.arms}

    def _renormalize(self):
        tot = sum(self.p.values())
        for a in self.arms:
            self.p[a] /= tot

    def select(self):
        u, acc = self.rng.random(), 0.0
        for a in self.arms:
            acc += self.p[a]
            if u < acc:
                return a
        return self.arms[-1]

    def update(self, arm, reward):
        if arm not in self.q:
            return
        self.n[arm] += 1
        self.credit[arm] += reward
        self.q[arm] += self.alpha * (reward - self.q[arm])
        best_q = max(self.q.values())
        if best_q <= 0.0:
            return  # no informative credit yet: keep the current (prior) allocation
        best = max(self.arms, key=lambda a: self.q[a])
        for a in self.arms:
            target = self.p_max if a == best else self.p_min
            self.p[a] += self.beta * (target - self.p[a])
        self._renormalize()

    def reset(self):
        self.p = dict(self.prior)
        self.q = {a: 0.0 for a in self.arms}

    def summary(self):
        out = {}
        for a in self.arms:
            out[f"aos_p_{a}"] = round(self.p[a], 4)
            out[f"aos_n_{a}"] = self.n[a]
            out[f"aos_credit_{a}"] = round(self.credit[a], 4)
        return out


# Variation streams of the zero-knowledge proposal distribution and their legacy
# (fixed) probabilities: 0.60 core stream, then 0.5 crossover of the remainder,
# then 0.68 / 0.22 / 0.10 core-mutate / amp-mutate / fold-unfold.
AOS_ARMS = ("core_k0", "crossover", "core_mut", "amp_mut", "fold_unfold")
AOS_PRIOR = {"core_k0": 0.60, "crossover": 0.20, "core_mut": 0.136,
             "amp_mut": 0.044, "fold_unfold": 0.02}


def _lazy_lawson_polish(core, amp, ray, tg, free, envelopes, niche_envelopes,
                        use_lm, opt, stats, slack=0.15):
    """Run Lawson minimax reweighting only on rungs that can reach the archive."""
    nA = amp.n_consts()
    core_rat, amp_rat = core.has_division(), amp.has_division()
    xt = tg.test(4001); gt = tg.g(xt)
    for i, r in enumerate(ray):
        if not np.isfinite(r.err) or r.err <= 0:
            continue
        env = min(envelopes.get(r.cost, np.inf),
                  niche_envelopes.get((r.cost, bool(core_rat or (r.k > 0 and amp_rat))), np.inf))
        if np.isfinite(env) and r.err > env * (10.0 ** slack):
            continue
        b0 = (np.asarray(r.betas, dtype=float).reshape(r.k, nA) if r.k > 0
              else np.zeros((0, nA)))
        stats["lazy_lawson_polish"] = stats.get("lazy_lawson_polish", 0) + 1
        t_, b_, _ = fit_minimax(core, amp, r.k, tg, r.theta, b0, free, 300, 30, 6,
                                use_lm=use_lm, opt=opt)
        e, s = _validation_score(core, amp, t_, b_, xt, gt, tg)
        if np.isfinite(e) and s < r.score:
            stats["lazy_lawson_improved"] = stats.get("lazy_lawson_improved", 0) + 1
            ray[i] = RayPoint(r.k, r.cost, e, np.asarray(t_).copy(), np.array(b_), s)
    return ray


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
     use_racing, force_full, margin, envelopes, niche_envelopes, max_total_ops, child_seed,
     use_pullback, use_lawson, use_lm, opt, precision, lazy_lawson) = task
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
    if use_racing and not force_full:
        t0 = time.perf_counter()
        ray_c = eval_ray(core, amp, effective_K, tg, free, cheap=True, rng=rng,
                         pullback_stats=local_stats, beta_warm_ray=beta_warm_ray,
                         max_total_ops=max_total_ops,
                         use_pullback=use_pullback, use_lawson=use_lawson, use_lm=use_lm,
                         opt=opt, precision=precision)
        local_stats["cheap_fit_seconds"] += time.perf_counter() - t0
        local_stats["cheap_rung_fits"] += len(ray_c)
        eff_margin = margin + (0.25 if core.cost() >= 6 else 0.0)
        core_rat = core.has_division()
        amp_rat = amp.has_division()
        passed = any(
            r_.err <= max(
                envelopes.get(r_.cost, np.inf),
                niche_envelopes.get((r_.cost, bool(core_rat or (r_.k > 0 and amp_rat))), np.inf),
            ) * (10.0 ** eff_margin)
            for r_ in ray_c
        )
        if not passed:
            local_stats["raced_out"] = 1
            return None, key, local_stats

    local_stats["full"] = 1
    t0 = time.perf_counter()
    ray = eval_ray(core, amp, effective_K, tg, free, rng=rng, bucket_theta=bt,
                   pullback_stats=local_stats, beta_warm_ray=beta_warm_ray,
                   max_total_ops=max_total_ops, envelopes=envelopes, margin=margin,
                   use_pullback=use_pullback, use_lawson=use_lawson, use_lm=use_lm,
                   opt=opt, precision=precision)
    if lazy_lawson and precision == "f64" and ray:
        ray = _lazy_lawson_polish(core, amp, ray, tg, free, envelopes, niche_envelopes,
                                  use_lm, opt, local_stats)
    local_stats["full_fit_seconds"] += time.perf_counter() - t0
    local_stats["full_rung_fits"] += len(ray)
    return (core, amp, ray), key, local_stats


SEARCH_MODES = ("zero-knowledge", "theory-guided", "no-amp")


def _propose_child(par, rng, mode, max_core, LA, allow_sqrt, stats,
                   arch=None, positive_pool=None, max_k0_core=None, arm=None):
    """Return (core, amp, donor_ray, used_arm).

    ``arm=None`` reproduces the legacy fixed proposal distribution; otherwise the
    named variation stream (one of AOS_ARMS) chosen by adaptive operator selection
    is applied, falling back to ``core_mut`` when it is not applicable.
    """
    core, amp = par.core.copy(), par.amp.copy()
    k0_cap = max_k0_core if max_k0_core is not None else max_core
    if mode == "no-amp":
        core = mutate(core, rng, k0_cap, allow_sqrt=allow_sqrt)
        amp = identity()
        return core, amp, None, "core_k0"

    # Fast k=0 Core exploration stream (60% in zero-knowledge): discover strong
    # single-DAG cores at full speed (up to max_total_ops), which Auto-Ray Promotion and crossover then amplify.
    if (arm == "core_k0" if arm is not None
            else (mode == "zero-knowledge" and rng.random() < 0.60)):
        donor = _select_niche_elite(rng, arch) if (arch is not None and arch.niche_best) else par
        core = mutate(donor.core, rng, k0_cap, allow_sqrt=allow_sqrt)
        amp = identity()
        folded_core, count = fold_square_tail(core)
        if count:
            core = folded_core.simplify()
            amp = square_amp()
            stats["fold"] += 1
        return core, amp, None, "core_k0"

    # Modular crossover (20%): pair a niche-balanced Archive elite's Core with a stratified k>0 Amplifier.
    if (arch is not None and arch.best and positive_pool and
            (arm == "crossover" if arm is not None else rng.random() < 0.50)):
        core_donor = _select_niche_elite(rng, arch)
        amp_donor = _pick_stratified_positive(rng, positive_pool, arch)
        if core_donor is not None and amp_donor.amp.cost() > 0:
            core = core_donor.core.copy()
            amp = amp_donor.amp.copy()
            if rng.random() < 0.35:
                core = mutate(core, rng, max_core, allow_sqrt=allow_sqrt)
            core.simplify(); amp.simplify()
            stats["crossover"] = stats.get("crossover", 0) + 1
            return core, amp, amp_donor.ray, "crossover"

    if arm is None:
        r = rng.random()
    else:
        r = {"amp_mut": 0.79, "fold_unfold": 0.93 if rng.random() < 0.6 else 0.98}.get(arm, 0.0)
    used = "core_mut" if r < 0.68 else ("amp_mut" if r < 0.90 else "fold_unfold")
    core_cap = k0_cap if amp.cost() == 0 else max_core
    if r < 0.68:
        core = mutate(core, rng, core_cap, allow_sqrt=allow_sqrt)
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
            core = mutate(core, rng, core_cap, allow_sqrt=allow_sqrt)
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
    return core, amp, None, used


def search(tg, K=3, LA=3, max_core=12, budget_s=60, seed=0, margin=0.35, verbose=True,
           use_racing=True, use_fingerprint=True, mode="zero-knowledge", workers=1,
           max_total_ops=16, use_pullback=True, use_lawson=True, use_lm=True, opt="lm",
           precision="f64", snapshot_times=None, aos=False, lazy_lawson=False,
           stagnation_s=None):
    """Outer structural search.

    Search-technique switches (all off by default, reproducing the published runs):
      aos          adaptive operator selection (Adaptive Pursuit) over AOS_ARMS,
                   rewarded by archive-HV gain per second of evaluation time;
      lazy_lawson  fit with plain LM during search and run Lawson minimax
                   reweighting only on rungs that can enter the archive
                   (implies use_lawson=False inside the search fits);
      stagnation_s if the archive HV has not improved for this many seconds,
                   inject random immigrants (children grown from the empty
                   program) for half that period and reset the AOS allocation.
    """
    if not use_lm and opt == "lm":
        opt = "powell"
    if lazy_lawson:
        use_lawson = False
    if mode not in SEARCH_MODES:
        raise ValueError(f"unknown search mode {mode!r}; expected one of {SEARCH_MODES}")
    workers = max(1, int(workers))
    rng = random.Random(seed)
    effective_K = 0 if mode == "no-amp" else K
    # Ensure k=0 single-DAG cores in ALL modes have the same total-operation ceiling (max_total_ops),
    # while k>0 amplified cores stay bounded by eff_max_core so amplifier rungs fit within max_total_ops.
    k0_max_core = max(max_core, max_total_ops)
    eff_max_core = k0_max_core if mode == "no-amp" else min(max_core, max_total_ops)
    arch, pool, positive_pool, buckets = Archive(), [], [], {}
    promotion_queue = deque()
    promoted_pairs = set()
    top_amp_sigs = {}  # la -> amp_structure
    theory_seeded = int(mode == "theory-guided")
    stats = dict(mode=mode, workers=workers, children=0, raced_out=0,
                 fingerprint_invalid=0, full=0, fold=0, crossover=0, promotions=0,
                 bucket_hits=0, frozen=0,
                 cheap_rung_fits=0, full_rung_fits=0, cheap_fit_seconds=0.0,
                 full_fit_seconds=0.0, pullback_calls=0, pullback_success=0,
                 pullback_failure=0, pullback_fallback=0,
                 pullback_duplicate_skips=0,
                 pullback_warm_unavailable=0,
                 positive_k_candidates=0, theory_prior_seeded=theory_seeded,
                 lazy_lawson_polish=0, lazy_lawson_improved=0,
                 aos_enabled=int(bool(aos) and mode != "no-amp"),
                 lazy_lawson_enabled=int(bool(lazy_lawson)),
                 stagnation_restarts=0, immigrants=0)
    bandit = None
    if aos and mode != "no-amp":
        arms = AOS_ARMS if mode == "zero-knowledge" else AOS_ARMS[1:]
        bandit = AdaptivePursuit(arms, random.Random(seed * 7919 + 17), prior=AOS_PRIOR)
    hv_cmax = max_total_ops
    hv_state = {"hv": 0.0, "last_gain_t": 0.0, "immigrant_until": -1.0,
                "eval_sec_mean": None}
    init_amp = theory_amplifier(tg.name) if mode == "theory-guided" else identity()
    root = Individual(identity(), init_amp)
    root.ray = [RayPoint(0, 0, 1e9, np.zeros(0), np.zeros((0, 0)))]
    pool.append(root)
    t0 = time.time(); run_clock = time.perf_counter(); last = 0
    thresholds = (1e-3, 1e-6, 1e-9, 1e-12)
    milestones = {f"{value:.0e}": None for value in thresholds}
    snap_targets = sorted({float(v) for v in (snapshot_times or ()) if float(v) > 0})
    next_snap_idx = 0
    snapshot_archives = {}

    def _capture_snapshots(force_to_budget=False):
        nonlocal next_snap_idx
        if not snap_targets:
            return
        elapsed = time.perf_counter() - run_clock
        cutoff = budget_s * 1.1 if force_to_budget else elapsed
        while next_snap_idx < len(snap_targets) and cutoff >= snap_targets[next_snap_idx]:
            snapshot_archives[snap_targets[next_snap_idx]] = arch.clone_best()
            next_snap_idx += 1

    def _best_amps_by_size():
        out = {}
        for p in positive_pool:
            la = p.amp.cost()
            if la <= 0:
                continue
            prev = out.get(la)
            if prev is None or _positive_efficiency_rank(p, arch) < _positive_efficiency_rank(prev, arch):
                out[la] = p
        return out

    def _enqueue_promotion(core_prog, amp_ind):
        if mode == "no-amp" or amp_ind.amp.cost() <= 0 or core_prog.cost() < 2:
            return
        pair_sig = (_program_structure(core_prog), _program_structure(amp_ind.amp))
        if pair_sig in promoted_pairs or len(promotion_queue) >= 32:
            return
        promoted_pairs.add(pair_sig)
        promotion_queue.append((core_prog.copy(), amp_ind.amp.copy(), amp_ind.ray))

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

        old_niche_k0 = {nk: v[0] for nk, v in arch.niche_best.items()}
        added = arch.add(ind)

        if mode != "no-amp":
            best_amps = _best_amps_by_size()
            # 1. Auto-Ray Promotion: if a new k=0 Core improved a niche in Archive, pair it with top amplifiers!
            if added and ray and ray[0].cost >= 2:
                c_rat = ind.core.has_division()
                nk = (ray[0].cost, c_rat)
                if ray[0].err < old_niche_k0.get(nk, np.inf):
                    for amp_champ in best_amps.values():
                        _enqueue_promotion(ind.core, amp_champ)
            # 2. Symmetric promotion: if a new #1 Amplifier emerged for size |A|, test it on current k=0 Archive cores!
            for la, amp_champ in best_amps.items():
                asig = _program_structure(amp_champ.amp)
                if top_amp_sigs.get(la) != asig:
                    top_amp_sigs[la] = asig
                    k0_elites = [
                        entry[1].core for cost_c, entry in sorted(arch.best.items())
                        if 2 <= cost_c <= 11
                    ]
                    for elite_core in k0_elites[:5]:
                        _enqueue_promotion(elite_core, amp_champ)

        if _relative_envelope_gap(ind, arch) <= margin + 1.0:
            pool.append(ind)
            if len(pool) > 150:
                pool[:] = _prune_pool(pool, arch, root, margin, limit=150)

    def _credit(arm, local_st, hv_before):
        """Update stagnation clock and the AOS bandit after one evaluation."""
        hv_after = arch.hypervolume(hv_cmax, cmin=1)
        gain = max(0.0, hv_after - hv_before)
        now = time.perf_counter() - run_clock
        if gain > 1e-9:
            hv_state["last_gain_t"] = now
        hv_state["hv"] = hv_after
        if bandit is None or arm is None:
            return
        sec = float(local_st.get("cheap_fit_seconds", 0.0) + local_st.get("full_fit_seconds", 0.0))
        mean = hv_state["eval_sec_mean"]
        mean = sec if mean is None else 0.98 * mean + 0.02 * sec
        hv_state["eval_sec_mean"] = mean
        # HV gain per *average-cost* evaluation: cheap raced-out children cost little,
        # long amplifier rays must earn proportionally more to be preferred.
        reward = min(10.0, gain * (max(mean, 1e-3) / max(sec, 1e-3)))
        bandit.update(arm, reward)

    def _check_stagnation():
        if not stagnation_s:
            return
        now = time.perf_counter() - run_clock
        if (now - hv_state["last_gain_t"] >= stagnation_s and
                now >= hv_state["immigrant_until"] and arch.best):
            stats["stagnation_restarts"] += 1
            hv_state["immigrant_until"] = now + 0.5 * stagnation_s
            hv_state["last_gain_t"] = now
            pool[:] = [root]
            if bandit is not None:
                bandit.reset()

    def _prepare_task():
        force_full = False
        arm = None
        if promotion_queue:
            core, amp, beta_warm_ray = promotion_queue.popleft()
            force_full = True
            stats["promotions"] += 1
            stats["children"] += 1
        else:
            immigrant = (time.perf_counter() - run_clock < hv_state["immigrant_until"]
                         and rng.random() < 0.3)
            if immigrant:
                par = root
                stats["immigrants"] += 1
            else:
                par = _select_parent(rng, arch, pool, positive_pool, root)
            want = bandit.select() if bandit is not None else None
            if immigrant and want in (None, "core_k0"):
                want = "core_mut"  # core_k0 would replace the root by an archive elite
            core, amp, donor_ray, arm = _propose_child(
                par, rng, mode, eff_max_core, LA, tg.allow_sqrt, stats,
                arch=arch, positive_pool=positive_pool, max_k0_core=k0_max_core,
                arm=want,
            )
            if bandit is not None and arm != want:
                stats[f"aos_fallback_{want}"] = stats.get(f"aos_fallback_{want}", 0) + 1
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
        max_cost = max(max_total_ops, eff_max_core + effective_K * max(1, LA))
        envelopes = {c: arch.envelope(c) for c in range(max_cost + 1)}
        niche_envelopes = {
            (c, is_rat): arch.niche_envelope(c, is_rat)
            for c in range(max_cost + 1) for is_rat in (False, True)
        }
        child_seed = rng.randrange(1 << 30)
        hv_state["pending_arm"] = arm
        return (tg.name, core, amp, effective_K, free, key, bt,
                beta_warm_ray, use_racing, force_full, margin, envelopes,
                niche_envelopes, max_total_ops, child_seed,
                use_pullback, use_lawson, use_lm, opt, precision, bool(lazy_lawson))

    if workers == 1:
        while time.time() - t0 < budget_s:
            _check_stagnation()
            task = _prepare_task()
            if task is None:
                continue
            arm = hv_state.pop("pending_arm", None)
            result, key, local_st = _evaluate_candidate_worker(task)
            for sk, sv in local_st.items():
                stats[sk] += sv
            hv_before = hv_state["hv"]
            if result is not None:
                _absorb_evaluated(result[0], result[1], result[2], key)
            _credit(arm, local_st, hv_before)
            _capture_snapshots()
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
        fut_arm = {}
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker_env) as ex:
            while time.time() - t0 < budget_s or inflight:
                _check_stagnation()
                while time.time() - t0 < budget_s and len(inflight) < max_inflight:
                    task = _prepare_task()
                    if task is None:
                        if stats["children"] % 64 == 0 and time.time() - t0 >= budget_s:
                            break
                        continue
                    fut = ex.submit(_evaluate_candidate_worker, task)
                    fut_arm[fut] = hv_state.pop("pending_arm", None)
                    inflight.add(fut)
                if not inflight:
                    break
                done, inflight = wait(inflight, timeout=0.5, return_when=FIRST_COMPLETED)
                for fut in done:
                    result, key, local_st = fut.result()
                    for sk, sv in local_st.items():
                        stats[sk] += sv
                    hv_before = hv_state["hv"]
                    if result is not None:
                        _absorb_evaluated(result[0], result[1], result[2], key)
                    _credit(fut_arm.pop(fut, None), local_st, hv_before)
                _capture_snapshots()
                if verbose and time.time() - last > 10:
                    last = time.time()
                    print(f"[{last - t0:5.0f}s] children={stats['children']} full={stats['full']} "
                          f"front={[(c, f'{e:.1e}') for c, e in arch.front()][:12]}", flush=True)

    _capture_snapshots(force_to_budget=True)
    stats["wall_seconds"] = time.time() - t0
    stats["wall_budget_seconds"] = budget_s
    stats["positive_k_pool"] = len(positive_pool)
    if bandit is not None:
        stats.update(bandit.summary())
    stats["milestone_seconds"] = milestones
    if snap_targets:
        stats["snapshot_archives"] = snapshot_archives
    return arch, stats
