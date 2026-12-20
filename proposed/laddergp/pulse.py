"""PULSE: Pull-back Ladder Screening and Evolution.

    1. Screen   rank every ladder L = (A, beta, k) of a target-agnostic amplifier
                library by the predicted front of its pulled-back target
                h_L = A^{-k} o g (cheap classical surrogate, see screen.py).
    2. Select   greedy facility-location portfolio of ladders maximizing the
                predicted union hypervolume; the flat ladder (k = 0) is always in.
    3. Evolve   one flat core-GP per arm (ladder x initialization), with A and k
                fixed and all constants refit end-to-end by Levenberg-Marquardt.
                Each ladder is seeded with the surrogate's Horner cores (families
                R(x), R(x^2), x R(x^2)) and keeps a near-front pool of distinct
                structures plus 5% immigrants from the empty program.
                Wall-clock budget is allocated across arms by successive halving
                on each arm's realized marginal HV.

The amplifier is never mutated: amplification is a discrete choice made by
screening, and evolution is spent only on the core.
"""
import math
import random
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np

from .dag import identity, mutate, new_const
from .fitting import fit_minimax, fitness_score, max_err, pullback_warm
from .screen import (_stage2_task, amp_label, enumerate_amplifiers, horner_core,
                     hv_of, screen, select_portfolio)
from .search import Archive, Individual, RayPoint, _init_worker_env, _program_structure
from .targets import TARGETS


# --------------------------------------------------------------------------- worker
def _fit_core_task(args):
    """Fit one core inside a fixed ladder; returns (err, score, theta, betas, seconds)."""
    name, core, amp, k, b0, seed, env, lazy_lawson = args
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
    if lazy_lawson and np.isfinite(err) and err <= env * 10 ** 0.15:
        t2, b2, _ = fit_minimax(core, amp, k, tg, th, bs, free, 300, 30, 6)
        e2 = max_err(core, amp, t2, b2, xt, gt, tg.kind)
        s2 = fitness_score(e2, t2, b2)
        if np.isfinite(e2) and s2 < score:
            th, bs, err, score = t2, b2, e2, s2
    return err, score, np.asarray(th, float), np.asarray(bs, float), time.perf_counter() - t0


# --------------------------------------------------------------------------- ladder state
class Ladder:
    """One search arm: a ladder (A, beta, k) with an initialization ('seed' or 'scratch')."""

    def __init__(self, idx, row, init="seed"):
        self.idx = idx
        self.init = init
        self.amp = row["amp"]
        self.k = int(row["k"])
        self.beta = np.asarray(row["beta"], float)
        self.predicted = row["front"]
        self.predicted_hv = float(row["hv"])
        self.amp_cost = self.k * self.amp.cost()
        self.elites = {}  # cost -> (err, score, core, betas)
        self.pool = {}    # structure -> (err, score, core, betas): near-front diversity
        self.evals = 0
        self.seconds = 0.0

    @property
    def label(self):
        base = "flat" if self.k == 0 else f"k={self.k} A[{amp_label(self.amp)}] beta={np.round(self.beta, 4)}"
        return f"{base} ({self.init})"

    def envelope(self, cost):
        v = [e[0] for c, e in self.elites.items() if c <= cost]
        return min(v) if v else np.inf

    def betas0(self):
        nA = self.amp.n_consts()
        return np.tile(self.beta[:nA], (self.k, 1)) if self.k else np.zeros((0, nA))

    def front(self):
        return {c: v[0] for c, v in self.elites.items()}

    def absorb(self, core, err, score, betas, margin=1.25, limit=150):
        """Update the per-cost elites and the near-front pool of distinct structures."""
        cost = core.cost() + self.amp_cost
        entry = (err, score, core, betas)
        sig = _program_structure(core)
        envelope = self.envelope  # arm-local: a strong arm never suppresses another
        env = envelope(cost)
        gap = math.log10(max(err, 1e-300) / max(env, 1e-300)) if np.isfinite(env) else 0.0
        if gap <= margin:
            old = self.pool.get(sig)
            if old is None or score < old[1]:
                self.pool[sig] = entry
            if len(self.pool) > limit:
                def g(e):
                    ev = envelope(e[2].cost() + self.amp_cost)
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
    """Successive halving m -> ceil(m/2) -> ... -> 1 over ceil(log2 m) + 1 rounds.

    The last round (single survivor) receives ``final_frac`` of the budget; the
    earlier rounds share the rest equally.
    """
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
                 use_seeds=True, lazy_lawson=True, snapshot_times=None, verbose=True, amps=None):
    """Run PULSE; returns (Archive, stats) compatible with the LadderGP CLI."""
    t_start = time.perf_counter()
    rng = random.Random(seed)
    workers = max(1, int(workers))
    arch = Archive()
    stats = dict(mode="pulse", workers=workers, children=0, full=0, seeds_evaluated=0,
                 pullback_calls=0, pullback_success=0, pullback_failure=0,
                 use_screen=int(use_screen), use_halving=int(use_halving),
                 use_seeds=int(use_seeds), lazy_lawson=int(lazy_lawson))
    milestones = {f"{v:.0e}": None for v in (1e-3, 1e-6, 1e-9, 1e-12)}
    snap_targets = sorted(float(v) for v in (snapshot_times or ()) if float(v) > 0)
    snapshots = {}

    def elapsed():
        return time.perf_counter() - t_start

    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker_env) as ex:
        mapper = lambda f, it: ex.map(f, it, chunksize=4)  # noqa: E731
        # ---- 1-2. screen and select -------------------------------------------------
        if use_screen:
            rows = screen(tg, enumerate_amplifiers(LA) if amps is None else amps, K=K, cmax=cmax, cmin=cmin,
                          keep=keep, mapper=mapper)
            port, pred_union = select_portfolio(rows, cmax, cmin, portfolio_size, min_gain)
        else:
            rows = [_stage2_task((tg.name, None, 0, None, cmax, cmin))]
            port, pred_union = rows, rows[0]["hv"]
        stats["screen_seconds"] = elapsed()
        stats["portfolio_size"] = len(port)
        stats["predicted_union_hv"] = pred_union
        stats["predicted_flat_hv"] = next(r["hv"] for r in rows if r["k"] == 0)
        inits = ("seed",) if use_seeds else ("scratch",)
        ladders = [Ladder(len(port) * j + i, r, init) for j, init in enumerate(inits)
                   for i, r in enumerate(port)]
        if verbose:
            print(f"[pulse] screen {stats['screen_seconds']:.1f}s, predicted union HV "
                  f"{pred_union:.2f} (flat {stats['predicted_flat_hv']:.2f})")
            for L in ladders:
                print(f"   ladder {L.idx}: predicted HV {L.predicted_hv:6.2f}  {L.label}")

        inflight = {}

        def submit(L, core, betas, force_env=None):
            env = arch.envelope(core.cost() + L.amp_cost) if force_env is None else force_env
            fut = ex.submit(_fit_core_task, (tg.name, core, L.amp, L.k, betas,
                                             rng.randrange(1 << 30), env, lazy_lawson))
            inflight[fut] = (L, core)

        def absorb(fut):
            L, core = inflight.pop(fut)
            err, score, th, bs, sec = fut.result()
            L.evals += 1
            L.seconds += sec
            stats["full"] += 1
            if not np.isfinite(err):
                return
            core = core.copy()
            if len(th) == core.n_consts():
                core.set_consts(th)
            cost = core.cost() + L.amp_cost
            if L.absorb(core, err, score, bs):
                rp = RayPoint(L.k, cost, err, th.copy(), np.array(bs), score)
                arch.add(Individual(core.copy(), L.amp.copy(), [rp]))
            for label in milestones:
                if milestones[label] is None and err <= float(label):
                    milestones[label] = {"seconds": elapsed(), "cost": cost}

        def drain_one(until):
            """Absorb whatever finishes first (or nothing by `until`)."""
            if not inflight:
                return
            done, _ = wait(list(inflight), timeout=max(0.0, until - elapsed()),
                           return_when=FIRST_COMPLETED)
            for f in done:
                absorb(f)
            while snap_targets and elapsed() >= snap_targets[0]:
                snapshots[snap_targets.pop(0)] = arch.clone_best()

        def drain_all(until):
            while inflight and elapsed() < until:
                drain_one(until)

        def parent(L):
            u = rng.random()
            group = list(L.elites.values()) if u < 0.5 else list(L.pool.values())
            if not group or u >= 0.95:
                return identity(), L.betas0()  # immigrant from the empty program
            a, b = rng.choice(group), rng.choice(group)

            def gap(e):
                c = e[2].cost() + L.amp_cost
                env = L.envelope(c)
                return math.log10(max(e[0], 1e-300) / max(env, 1e-300)) if np.isfinite(env) else 0.0
            best = a if gap(a) <= gap(b) else b
            return best[2], best[3]

        def run_slice(L, t_end):
            max_core = cmax - L.amp_cost
            while elapsed() < t_end:
                while len(inflight) < 2 * workers and elapsed() < t_end:
                    core, betas = parent(L)
                    child = mutate(core, rng, max_core, allow_sqrt=tg.allow_sqrt)
                    if child.cost() + L.amp_cost > cmax:
                        continue
                    stats["children"] += 1
                    submit(L, child, betas)
                drain_one(t_end)

        # ---- 3a. seed every ladder with its surrogate cores ---------------------------
        if use_seeds:
            for L in (L for L in ladders if L.init == "seed"):
                for ops, entry in sorted(L.predicted.items()):
                    core = horner_core(entry)
                    if core.cost() + L.amp_cost <= cmax:
                        submit(L, core, L.betas0(), force_env=0.0)
                        stats["seeds_evaluated"] += 1
            # at most 15% of the budget; unfinished seeds are absorbed during round 0
            drain_all(min(budget_s, elapsed() + 0.15 * budget_s))

        # ---- 3b. successive halving over ladders --------------------------------------
        remaining = max(0.0, budget_s - elapsed())
        active = list(ladders)
        schedule = (_halving_schedule(len(active)) if use_halving and len(active) > 1
                    else [(1.0, len(active))])
        for r, (frac, n_keep) in enumerate(schedule):
            if use_halving and r > 0:
                contrib = {L.idx: _union_hv(ladders, cmax, cmin) - _union_hv(ladders, cmax, cmin, skip=L)
                           for L in active}
                # ties (e.g. no marginal contribution yet) broken by own realized HV
                active.sort(key=lambda L: (contrib[L.idx], hv_of(L.front(), cmax, cmin)), reverse=True)
                active = active[:n_keep]
            slice_s = frac * remaining / len(active)
            for L in active:
                run_slice(L, min(budget_s, elapsed() + slice_s))
            stats[f"round{r}_survivors"] = len(active)
        drain_all(budget_s + 30)
        for f in list(inflight):
            f.cancel()
        inflight.clear()

    while snap_targets:
        snapshots[snap_targets.pop(0)] = arch.clone_best()
    stats["wall_seconds"] = elapsed()
    stats["wall_budget_seconds"] = budget_s
    stats["milestone_seconds"] = milestones
    for L in ladders:
        stats[f"ladder{L.idx}_k"] = L.k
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
