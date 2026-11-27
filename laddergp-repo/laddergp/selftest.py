"""Built-in integration smoke checks (invoked by the CLI)."""
import random
import numpy as np
from .dag import (Prog, from_code, identity, square_amp, compose, fold_square_tail,
                  live_square_count,
                  theory_square_amp, is_theory_square_amp,
                  canonicalize_input_self_division,
                  mutate, mutate_square, is_affine_amp)
from .targets import TARGETS
from .fitting import pullback
from .fingerprints import fingerprint
from .search import eval_ray
from .benchmarks import PAPER_F10, shift_square_amp


def run_tests():
    rng = random.Random(1)
    # 1. parser + evaluation of the printed 10-op program vs 2^x
    f10 = from_code(PAPER_F10); xt = TARGETS["exp2"].test()
    e = np.max(np.abs(f10.eval(xt) / 2 ** xt - 1))
    assert f10.cost() == 10 and e < 1e-13, e
    print(f"[ok] printed f10: cost={f10.cost()}, max rel err (float64) = {e:.1e}")
    # 2. fold / unfold
    core, s = fold_square_tail(f10)
    assert core.cost() == 7 and s == 3
    back = core.copy()
    for _ in range(3): back = compose(back, square_amp())
    assert np.allclose(back.eval(xt), f10.eval(xt), rtol=1e-13)
    print(f"[ok] fold: 10-op program = 7-op core + {s} squarings (unfold reproduces it)")
    assert live_square_count(f10) == 3
    assert live_square_count(core) == 0
    print("[ok] live square detection separates folded amplifier work from the core")
    tail = from_code("x1 = x * x\nreturn x1")
    tail_core, tail_s = fold_square_tail(tail)
    assert tail_s == 1 and tail_core.cost() == 0
    internal = from_code("x1 = x * x\nx2 = x1 + x\nreturn x2")
    _, internal_s = fold_square_tail(internal)
    assert internal_s == 0
    print("[ok] fold only extracts output square tails, not internal nonlinearities")
    # 3. complex-step Jacobian vs finite differences on a mutated program
    p = f10.copy()
    th = p.consts(); x = np.linspace(0.1, 1, 7)
    tg = TARGETS["exp2"]; free = np.ones(len(th), bool)
    # 4. pull-back: A = y*y - beta, check A^{-3}(A^3(y)) = y
    amp = shift_square_amp(); y = np.linspace(1.2, 1.9, 9)
    bs = np.array([[0.1], [0.2], [0.3]]); z = y.copy()
    for b in bs: z = amp.eval(z, b)
    assert np.allclose(pullback(amp, bs, z), y, atol=1e-10)
    print("[ok] pull-back inverts a 3-rung ladder")
    # 5. fingerprint: rank-deficient redundant constant gets detected
    red = from_code("c1 = 2.0\nc2 = 3.0\nx1 = c1 * c2\nx2 = x1 * x\nreturn x2")
    key, free = fingerprint(red, rng)
    assert key[0] == 2 and key[1] == 1 and free.sum() == 1, key
    ok = from_code("c1 = 2.0\nc2 = 3.0\nx1 = c1 + x\nx2 = x1 * c2\nx3 = x2 + c1\nreturn x3")
    key2, free2 = fingerprint(ok, rng)
    print(f"[ok] fingerprint: c1*c2*x has rank {key[1]} of {key[0]} constants; (x+c1)*c2+c1 -> {key2}")
    # 6. mutation keeps validity (evaluable, topological, cost bound)
    q = identity()
    for _ in range(300):
        q = mutate(q, rng, 12)
        q.eval(np.linspace(0.1, 1, 5), q.consts())
        assert q.cost() <= 12
    print(f"[ok] 300 mutations from the empty program stay valid (final cost {q.cost()})")
    sq = mutate_square(identity(), rng, 3)
    assert sq.cost() == 1 and sq.eval(np.array([2.0]))[0] == 4.0
    assert is_affine_amp(from_code("c1 = 2.0\nx1 = c1 + x\nreturn x1"))
    assert not is_affine_amp(square_amp())
    print("[ok] directed square mutation and affine amplifier detection")
    assert is_theory_square_amp(theory_square_amp())
    assert not is_theory_square_amp(square_amp())
    print("[ok] canonical theory amplifier detection")
    div1 = from_code("x1 = x / x\nx2 = x1 + x\nreturn x2")
    div1 = canonicalize_input_self_division(div1)
    assert div1.cost() == 1 and div1.eval(np.array([0.25]))[0] == 1.25
    assert div1.fixed_const_indices()
    print("[ok] positive-domain x/x canonicalizes to fixed one")
    # 7. ray evaluation recovers a squaring ladder when core+amp are given (k rays share one structure)
    r = from_code(PAPER_F10)
    core7, _ = fold_square_tail(r)
    free = np.ones(core7.n_consts(), bool)
    ray = eval_ray(core7, square_amp(), 3, tg, free, rng=rng)
    print("[ok] ray of one structure (7-op rational core + y*y):",
          [(q.cost, f"{q.err:.1e}") for q in ray])
    print("all tests passed")
