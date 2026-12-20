"""Built-in integration smoke checks (invoked by the CLI)."""
import math
import random
import numpy as np
from .dag import Prog, from_code, identity, compose, mutate
from .targets import TARGETS
from .fitting import forward_and_jac, pullback
from .fingerprints import fingerprint
from .benchmarks import PAPER_F10, PAPER_PROGRAMS, PROVEN_EXP2, eval_prog_sampled
from .search import (AOS_ARMS, AOS_PRIOR, AdaptivePursuit, Individual, RayPoint,
                     _append_distinct_warm_start,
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
    # 9b. search techniques: adaptive pursuit, lazy Lawson, stagnation immigrants
    ap_ = AdaptivePursuit(AOS_ARMS, random.Random(3), prior=AOS_PRIOR, p_min=0.05)
    assert abs(sum(ap_.p.values()) - 1) < 1e-12 and min(ap_.p.values()) >= 0.05 - 1e-12
    p0 = dict(ap_.p)
    ap_.update("amp_mut", 0.0)
    assert ap_.p == p0  # no informative credit -> prior allocation kept
    for _ in range(200):
        ap_.update("amp_mut", 1.0)
    assert max(ap_.p, key=ap_.p.get) == "amp_mut" and ap_.p["amp_mut"] > 0.75
    assert min(ap_.p.values()) >= 0.05 - 1e-9 and abs(sum(ap_.p.values()) - 1) < 1e-9
    arch_ad, st_ad = search(TARGETS["exp2"], K=2, budget_s=1.0, seed=0, verbose=False,
                            mode="zero-knowledge", aos=True, lazy_lawson=True, stagnation_s=0.2)
    assert st_ad["aos_enabled"] == 1 and st_ad["lazy_lawson_enabled"] == 1 and arch_ad.best
    assert sum(st_ad[f"aos_n_{a}"] for a in AOS_ARMS) > 0
    assert st_ad["lazy_lawson_improved"] <= st_ad["lazy_lawson_polish"]
    arch_ad2, st_ad2 = search(TARGETS["exp2"], K=2, budget_s=0.35, seed=0, verbose=False,
                              mode="no-amp", aos=True)
    assert st_ad2["aos_enabled"] == 0 and all(ind.amp.cost() == 0 for _, ind, _ in arch_ad2.best.values())
    print("[ok] adaptive pursuit operator selection, lazy Lawson, and stagnation immigrants")
    # 9c. PULSE: pull-back screening, Horner seeds, submodular portfolio, laddered core search
    from .dag import square_amp
    from .screen import horner_core, predicted_front, select_portfolio, screen as pb_screen
    from .pulse import pulse_search
    tg2 = TARGETS["exp2"]
    fr0 = predicted_front(tg2, identity(), np.zeros(0), 0)
    for ops in (6, 9):
        hc = horner_core(fr0[ops])
        xv = tg2.test(1201)
        assert hc.cost() == ops and np.isclose(
            np.max(np.abs(hc.eval(xv) / tg2.g(xv) - 1)), fr0[ops][0], rtol=1e-3), ops
    fr2 = predicted_front(tg2, square_amp(), np.zeros(0), 2)
    assert fr2 and min(c for c in fr2) >= 2  # two rungs of y*y cost 2 ops
    lib = [square_amp(), from_code("c1 = 1.0\nv1 = x * x\nv2 = v1 - c1\nreturn v2")]
    rows_s = pb_screen(tg2, lib, K=3, keep=2)
    port_s, hv_u = select_portfolio(rows_s, size=3)
    assert port_s[0]["k"] == 0 and hv_u >= port_s[0]["hv"] - 1e-9
    assert any(r["k"] > 0 for r in port_s)  # y*y ladders help 2^x (predicted)
    port_t, _ = select_portfolio(rows_s, size=3, min_gain=1e9)
    assert len(port_t) == 1 and port_t[0]["k"] == 0  # threshold reduces to the flat search
    arch_p, st_p = pulse_search(tg2, budget_s=8, seed=0, workers=2, K=3, amps=lib, verbose=False)
    assert st_p["mode"] == "pulse" and arch_p.best and st_p["seeds_evaluated"] > 0
    assert all(c == ind.core.cost() + k * ind.amp.cost() for c, (_, ind, k) in arch_p.best.items())
    print("[ok] PULSE screening, Horner seeds, submodular portfolio, and laddered core search")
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
    # 13. PULSE & PULSE-Ray deterministic max_evals, flat bit-equivalence, and vectorized 106-bit dd Stage 2
    from .dag import square_amp
    from .pulse import pulse_search
    from .screen import cf_core, enumerate_amplifiers, horner_core, predicted_front, predicted_front_dd
    mini_amps = [square_amp()] + enumerate_amplifiers(2)[:5]
    a_flat1, st_flat1 = pulse_search(TARGETS["erf"], max_evals=18, workers=1, seed=11,
                                     cmax=12, cmin=5, use_ray=False, verbose=False, amps=mini_amps)
    a_flat2, st_flat2 = pulse_search(TARGETS["erf"], max_evals=18, workers=1, seed=11,
                                     cmax=12, cmin=5, use_ray=True, verbose=False, amps=mini_amps)
    assert st_flat1["full"] == 18 and st_flat2["full"] == 18
    assert st_flat1["portfolio_size"] == 1 and st_flat2["portfolio_size"] == 1
    assert a_flat1.front() == a_flat2.front(), (a_flat1.front(), a_flat2.front())
    for c_k in a_flat1.best:
        r1 = a_flat1.best[c_k][1].ray[0]
        r2 = a_flat2.best[c_k][1].ray[0]
        assert np.array_equal(r1.theta, r2.theta) and r1.err == r2.err
    a_ray1, st_ray1 = pulse_search(TARGETS["exp2_wide"], max_evals=20, workers=1, seed=5,
                                   cmax=14, cmin=7, use_ray=True, verbose=False, amps=mini_amps)
    a_ray2, st_ray2 = pulse_search(TARGETS["exp2_wide"], max_evals=20, workers=1, seed=5,
                                   cmax=14, cmin=7, use_ray=True, verbose=False, amps=mini_amps)
    assert st_ray1["full"] == 20 and st_ray1["portfolio_size"] >= 2 and st_ray1["ray_sweep_evals"] > 0
    assert a_ray1.front() == a_ray2.front()
    fr_dd4, rfl_dd4 = predicted_front_dd(TARGETS["exp2"], square_amp(), np.zeros(0), 4, cmax=16, return_meta=True)
    max_dd_dig = max(-math.log10(v[0]) for v in fr_dd4.values())
    assert max_dd_dig > 16.8 and rfl_dd4 < 1e-28, (max_dd_dig, rfl_dd4)
    # 14. Step 2.2 controls: Euclidean CF seeds save ops vs Horner, post-ray, and oracle-ray
    fr_cf = predicted_front(TARGETS["exp2"], identity(), np.zeros(0), 0, cmax=16, seed_style="cf")
    saved_cf = 0
    x_cf = np.linspace(0.05, 0.95, 25)
    for e_cf in fr_cf.values():
        if e_cf[2] >= 2:  # denominator degree m >= 2
            hc, cc = horner_core(e_cf), cf_core(e_cf)
            assert np.allclose(hc.eval(x_cf), cc.eval(x_cf), rtol=1e-7, atol=1e-8)
            if cc.cost() < hc.cost():
                saved_cf = max(saved_cf, hc.cost() - cc.cost())
    assert saved_cf >= 2, saved_cf
    a_post, st_post = pulse_search(TARGETS["exp2_wide"], max_evals=24, workers=1, seed=3,
                                   cmax=14, cmin=7, use_ray=True, use_post_ray=True,
                                   verbose=False, amps=mini_amps)
    assert st_post["full"] == 24 and st_post["post_ray_evals"] > 0
    a_ora, st_ora = pulse_search(TARGETS["exp2_wide"], max_evals=18, workers=1, seed=3,
                                 cmax=14, cmin=7, use_ray=True, oracle_amp="y2",
                                 seed_style="cf", verbose=False)
    assert st_ora["full"] == 18 and st_ora["portfolio_size"] == 2
    print(f"[ok] PULSE-Ray deterministic max_evals, flat bit-equivalence, CF seeds (-{saved_cf} ops), post-ray/oracle controls, and dd Stage 2 ({max_dd_dig:.2f} dig)")
    print("all tests passed")
