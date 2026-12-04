"""Built-in integration smoke checks (invoked by the CLI)."""
import random
import numpy as np
from .dag import Prog, from_code, identity, compose, mutate
from .targets import TARGETS
from .fitting import pullback
from .fingerprints import fingerprint
from .benchmarks import PAPER_F10
from .search import (Individual, RayPoint, _append_distinct_warm_start,
                     _inherit_fitted_parameters, _retain_positive_candidate,
                     search)


def run_tests():
    rng = random.Random(1)
    # 1. parser + evaluation of the printed 10-op program vs 2^x
    f10 = from_code(PAPER_F10); xt = TARGETS["exp2"].test()
    e = np.max(np.abs(f10.eval(xt) / 2 ** xt - 1))
    assert f10.cost() == 10 and e < 1e-13, e
    print(f"[ok] printed f10: cost={f10.cost()}, max rel err (float64) = {e:.1e}")
    # 2. Generic composition does not depend on a target-specific pattern.
    core = from_code("c1 = 2.0\nx1 = x + c1\nreturn x1")
    amp = from_code("c1 = 3.0\ny1 = x + c1\nreturn y1")
    composed = compose(core, amp)
    assert np.allclose(composed.eval(xt), amp.eval(core.eval(xt)))
    print("[ok] generic core/amplifier composition")
    # 3. Pull-back on a generic invertible affine amplifier.
    amp = Prog([[1, "c", 2.0, None], [2, "*", 0, 1],
                [3, "c", 1.0, None], [4, "+", 2, 3]], 4,
               fixed_consts={1, 3})
    y = np.linspace(1.2, 1.9, 9)
    bs = np.zeros((3, 0)); z = y.copy()
    for b in bs: z = amp.eval(z, b)
    assert np.allclose(pullback(amp, bs, z), y, atol=1e-10)
    print("[ok] pull-back inverts a 3-rung generic amplifier")
    # 4. fingerprint: rank-deficient redundant constant gets detected
    red = from_code("c1 = 2.0\nc2 = 3.0\nx1 = c1 * c2\nx2 = x1 * x\nreturn x2")
    key, free = fingerprint(red, rng)
    assert key[0] == 2 and key[1] == 1 and free.sum() == 1, key
    ok = from_code("c1 = 2.0\nc2 = 3.0\nx1 = c1 + x\nx2 = x1 * c2\nx3 = x2 + c1\nreturn x3")
    key2, free2 = fingerprint(ok, rng)
    print(f"[ok] fingerprint: c1*c2*x has rank {key[1]} of {key[0]} constants; (x+c1)*c2+c1 -> {key2}")
    # 5. mutation keeps validity (evaluable, topological, cost bound)
    q = identity()
    for _ in range(300):
        q = mutate(q, rng, 12)
        q.eval(np.linspace(0.1, 1, 5), q.consts())
        assert q.cost() <= 12
    print(f"[ok] 300 mutations from the empty program stay valid (final cost {q.cost()})")
    # 6. fitted core and per-rung amplifier parameters are inherited
    core = from_code("c1 = 1.0\nx1 = x + c1\nreturn x1")
    amp = from_code("c1 = 2.0\ny1 = x + c1\nreturn y1")
    individual = Individual(core, amp, [
        RayPoint(0, 1, 0.2, np.array([3.0]), np.zeros((0, 1)), 0.2),
        RayPoint(1, 2, 0.1, np.array([4.0]), np.array([[5.0]]), 0.1),
        RayPoint(2, 3, 0.05, np.array([6.0]), np.array([[7.0], [8.0]]), 0.05),
    ])
    _inherit_fitted_parameters(individual)
    assert np.allclose(individual.core.consts(), [6.0])
    assert np.allclose(individual.amp.consts(), [8.0])
    # 7. positive-rung candidates survive independently of archive admission
    reservoir = []
    k0_only = Individual(identity(), identity(), [
        RayPoint(0, 0, 0.01, np.zeros(0), np.zeros((0, 0)), 0.01)])
    _retain_positive_candidate(reservoir, k0_only)
    assert not reservoir
    _retain_positive_candidate(reservoir, individual)
    assert reservoir == [individual]
    print("[ok] fitted amplifier inheritance and protected positive-rung reservoir")
    # 8. failed or duplicate pull-back starts do not trigger another LM fit
    starts = [np.array([1.0, 2.0])]
    skipped = {"pullback_duplicate_skips": 0, "pullback_warm_unavailable": 0}
    assert not _append_distinct_warm_start(starts, None, skipped)
    assert not _append_distinct_warm_start(starts, np.array([1.0, 2.0]), skipped)
    assert _append_distinct_warm_start(starts, np.array([1.0, 3.0]), skipped)
    assert (len(starts) == 2 and skipped["pullback_duplicate_skips"] == 1 and
            skipped["pullback_warm_unavailable"] == 1)
    print("[ok] failed and duplicate pull-back starts skip redundant LM fits")
    # 9. explicit search modes preserve their structural invariants
    arch_zk, st_zk = search(TARGETS["exp2"], K=2, budget_s=0.35, seed=0, verbose=False, mode="zero-knowledge")
    assert st_zk["mode"] == "zero-knowledge" and st_zk["theory_prior_seeded"] == 0
    arch_tg, st_tg = search(TARGETS["exp2"], K=2, budget_s=0.35, seed=0, verbose=False, mode="theory-guided")
    assert st_tg["mode"] == "theory-guided" and st_tg["theory_prior_seeded"] == 1
    arch_na, st_na = search(TARGETS["exp2"], K=3, budget_s=0.35, seed=0, verbose=False, mode="no-amp")
    assert st_na["mode"] == "no-amp" and st_na["theory_prior_seeded"] == 0 and st_na["fold"] == 0
    assert all(ind.amp.cost() == 0 and k == 0 for _, ind, k in arch_na.best.values())
    print("[ok] search modes (zero-knowledge, theory-guided, no-amp) enforce invariants")
    print("all tests passed")
