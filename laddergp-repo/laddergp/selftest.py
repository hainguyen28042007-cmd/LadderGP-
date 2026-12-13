"""Built-in integration smoke checks (invoked by the CLI)."""
import math
import random
import numpy as np
from .dag import Prog, from_code, identity, compose, mutate
from .targets import TARGETS
from .fitting import forward_and_jac, pullback
from .fingerprints import fingerprint
from .benchmarks import PAPER_F10, PAPER_PROGRAMS, PROVEN_EXP2, eval_prog_sampled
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
    arch_zk, st_zk = search(TARGETS["exp2"], K=2, budget_s=0.35, seed=0, verbose=False,
                            mode="zero-knowledge", snapshot_times=(0.15, 0.35))
    assert st_zk["mode"] == "zero-knowledge" and st_zk["theory_prior_seeded"] == 0
    snaps = st_zk.get("snapshot_archives") or {}
    assert set(snaps) == {0.15, 0.35} and snaps[0.35].hypervolume(16, 7) >= snaps[0.15].hypervolume(16, 7) - 1e-9, list(snaps)
    arch_tg, st_tg = search(TARGETS["exp2"], K=2, budget_s=0.35, seed=0, verbose=False, mode="theory-guided")
    assert st_tg["mode"] == "theory-guided" and st_tg["theory_prior_seeded"] == 1
    arch_na, st_na = search(TARGETS["exp2"], K=3, budget_s=0.35, seed=0, verbose=False, mode="no-amp")
    assert st_na["mode"] == "no-amp" and st_na["theory_prior_seeded"] == 0 and st_na["fold"] == 0
    assert all(ind.amp.cost() == 0 and k == 0 for _, ind, k in arch_na.best.values())
    print("[ok] search modes (zero-knowledge, theory-guided, no-amp) enforce invariants")
    # 10. all targets and all 23 published Appendix D programs evaluate cleanly
    assert set(TARGETS) == {
        "exp2", "cos", "erf", "airy", "bessel", "tanh", "log1p",
        "exp2_w2", "exp2_w4", "exp2_wide", "exp2_w16", "cos_wide",
    }
    for name, tg in TARGETS.items():
        xn, xt_ = tg.nodes(64), tg.test(401)
        assert np.all(np.isfinite(tg.g(xn))) and np.all(np.isfinite(tg.g(xt_))), name
    total_progs = 0
    sampled = {}
    for name, progs in PAPER_PROGRAMS.items():
        tg = TARGETS[name]
        sampled[name] = {}
        for ops, src in sorted(progs.items()):
            p = from_code(src)
            assert p.cost() == ops, (name, ops, p.cost())
            err = eval_prog_sampled(p, tg)
            assert np.isfinite(err) and err > 0, (name, ops, err)
            sampled[name][ops] = err
            total_progs += 1
    assert total_progs == 23, total_progs
    for ops, bound in PROVEN_EXP2.items():
        assert sampled["exp2"][ops] <= bound * 1.05, (ops, sampled["exp2"][ops], bound)
    assert sampled["cos"][15] < 1e-14 and sampled["cos"][17] < 1e-14
    assert sampled["erf"][5] < 1e-2
    assert 3.8 <= -math.log10(sampled["airy"][19]) <= 4.6
    assert 7.8 <= -math.log10(sampled["bessel"][8]) <= 8.5 and sampled["bessel"][11] < 1e-13
    b8 = from_code(PAPER_PROGRAMS["bessel"][8])
    b8_key, b8_free = fingerprint(b8, rng)
    assert b8_key[0] == 4 and b8_key[1] > 0 and b8_free.sum() == b8_key[1], b8_key
    qs = identity()
    for _ in range(100):
        qs = mutate(qs, rng, 10, allow_sqrt=True)
        qs.eval(np.linspace(0.1, 1.0, 5), qs.consts())
        assert qs.cost() <= 10
    print(f"[ok] all 7 targets, sqrt DAG/fingerprint, and {total_progs} published Appendix D programs verified")
    # 11. analytical forward-mode Jacobian matches finite differences across Core + multi-rung Amp
    core_j = from_code("c1 = 2.5\nc2 = -1.3\nx1 = c1 / x\nx2 = x + x1\nx3 = x2 * c2\nreturn x3")
    amp_j = from_code("c1 = 0.7\ny1 = x * x\ny2 = y1 - c1\nreturn y2")
    xj = np.linspace(0.2, 1.0, 9)
    thj = core_j.consts()
    bsj = np.array([[0.4], [0.9]])
    fj, J_ana = forward_and_jac(core_j, amp_j, thj, bsj, [0, 1], True, xj)
    eps = 1e-7
    J_fd = np.zeros_like(J_ana)
    for col in range(4):
        th_p, bs_p = thj.copy(), bsj.copy()
        if col < 2:
            th_p[col] += eps
        else:
            bs_p[col - 2, 0] += eps
        y_p = core_j.eval(xj, th_p)
        for b_row in bs_p:
            y_p = amp_j.eval(y_p, b_row)
        J_fd[:, col] = (y_p - fj) / eps
    assert np.allclose(J_ana, J_fd, rtol=1e-5, atol=1e-6), np.max(np.abs(J_ana - J_fd))
    print("[ok] forward-mode analytical Jacobian matches finite differences across rungs")
    # 12. lossless peephole simplifier folds chained constants, CSE, and self-cancellation
    bloated = from_code("c1 = 2.0\nc2 = 3.0\nv1 = x * x\nv2 = x * x\nv3 = v1 + v2\nv4 = c1 + v3\nv5 = c2 + v4\nreturn v5")
    xs = np.linspace(0.1, 1.5, 17)
    before_vals = bloated.eval(xs).copy()
    assert bloated.cost() == 5
    bloated.simplify()
    assert bloated.cost() == 3 and np.allclose(bloated.eval(xs), before_vals)
    cancel = from_code("v1 = x / x\nv2 = x + v1\nreturn v2").simplify()
    assert cancel.cost() == 1 and np.allclose(cancel.eval(xs), xs + 1.0)
    from .search import Archive
    dist_amp = from_code("c1 = -0.015\nv1 = c1 / x\nv2 = v1 + x\nv3 = v2 * x\nreturn v3").simplify()
    assert dist_amp.cost() == 2 and np.allclose(dist_amp.eval(xs), xs * xs - 0.015)
    shared_c = from_code("c1 = 4.0\nv1 = x + c1\nv2 = v1 / c1\nreturn v2")
    shared_ref = shared_c.eval(xs).copy()
    shared_c.simplify()
    assert not shared_c.has_division() and np.allclose(shared_c.eval(xs), shared_ref)
    rat_prog = from_code("c1 = 1.0\nc2 = -0.5\nv1 = c2 + x\nv2 = c1 / v1\nreturn v2")
    probe = np.linspace(0.1, 1.0, 20)
    assert not rat_prog.is_pole_free(probe, np.array([1.0, -0.5]))
    pf_samples = rat_prog.sample_pole_free_thetas(probe, rng, 4)
    assert len(pf_samples) == 4 and all(rat_prog.is_pole_free(probe, th) for th in pf_samples)
    arch_n = Archive()
    poly_ind = Individual(from_code("c1 = 1.0\nc2 = 1.0\nv1 = c1 * x\nv2 = v1 + c2\nreturn v2"), identity(),
                          [RayPoint(0, 2, 0.03, np.array([1.0, 1.0]), np.zeros((0, 0)), 0.03)])
    rat_ind = Individual(from_code("c1 = -2.0\nc2 = -2.0\nv1 = c2 + x\nv2 = c1 / v1\nreturn v2"), identity(),
                         [RayPoint(0, 2, 0.04, np.array([-2.0, -2.0]), np.zeros((0, 0)), 0.04)])
    arch_n.add(poly_ind); arch_n.add(rat_ind)
    assert arch_n.best[2][0] == 0.03 and (2, False) in arch_n.niche_best and (2, True) in arch_n.niche_best
    assert np.isclose(arch_n.hypervolume(4, cmin=3), 2 * (-math.log10(0.03)))
    unseen_b, unseen_f = arch_n.evaluate_unseen(TARGETS["exp2"], n_test=501)
    assert 2 in unseen_b and len(unseen_f) == 1
    print("[ok] DAG peephole simplifier, pole-free sampler, dual-niche Archive, and unseen 100k evaluator verified")
    print("all tests passed")
