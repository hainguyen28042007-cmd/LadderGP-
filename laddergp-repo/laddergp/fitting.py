"""Constant fitting, pull-back warm starts, and numerical error metrics."""
import numpy as np
from scipy.optimize import least_squares
from .dag import identity


def forward(core, amp, theta, betas, x):
    y = core.eval(x, theta)
    for b in betas:
        y = amp.eval(y, b)
    return y

def pullback(amp, betas, g, iters=60, x=None, rtol=1e-14, atol=1e-15):
    """Invert each rung by continuation and damped Newton; reject bad inverses.

    Continuation follows ascending x when supplied. Inverse branches can be
    ambiguous; this chooses the locally continuous branch and returns None if
    Newton cannot verify A(y)=target to tolerance. Callers must then skip this
    warm start (the forward fit remains valid).
    """
    s = np.asarray(g, dtype=float)
    order = np.arange(s.size) if x is None else np.argsort(np.asarray(x))
    h = 1e-30
    for b in reversed(betas):
        target = s.copy()
        y = np.empty_like(target)
        previous = None
        for idx in order:
            goal = float(target[idx])
            guess = goal if previous is None else previous
            converged = False
            for _ in range(iters):
                if not np.isfinite(guess):
                    return None
                f0 = float(np.asarray(amp.eval(np.array([guess]), b))[0])
                residual = f0 - goal
                tol = atol + rtol * max(1.0, abs(goal))
                if abs(residual) <= tol:
                    converged = True
                    break
                fc = np.asarray(amp.eval(np.array([guess + 1j * h]), b))[0]
                deriv = float(fc.imag / h)
                if not np.isfinite(deriv) or abs(deriv) < 1e-14:
                    break
                step = residual / deriv
                step = float(np.clip(step, -0.5 * (1 + abs(guess)), 0.5 * (1 + abs(guess))))
                accepted = False
                damping = 1.0
                for _ in range(12):
                    trial = guess - damping * step
                    ft = float(np.asarray(amp.eval(np.array([trial]), b))[0])
                    if np.isfinite(ft) and abs(ft - goal) < abs(residual):
                        guess = trial
                        accepted = True
                        break
                    damping *= 0.5
                if not accepted:
                    break
            if not converged:
                fcheck = float(np.asarray(amp.eval(np.array([guess]), b))[0])
                converged = np.isfinite(fcheck) and abs(fcheck - goal) <= atol + rtol * max(1.0, abs(goal))
            if not converged:
                return None
            y[idx] = guess
            previous = guess
        s = y
    return s

def _scale(g, kind):
    return 1.0 / np.maximum(np.abs(g), 1e-300) if kind == "rel" else np.ones_like(g)

def lm_fit(core, amp, k, x, g, kind, theta0, betas0, free, weights, iters, fit_betas=True):
    """Levenberg-Marquardt on the (weighted) end-to-end error. Packed vector z = [theta_free, betas]."""
    nt = len(theta0); fi = np.flatnonzero(free)
    nb = 0 if (k == 0 or not fit_betas) else betas0.size
    sc = _scale(g, kind) * np.sqrt(weights)
    th0, b0 = np.array(theta0, float), np.array(betas0, float)

    def unpack(z):
        th = th0.astype(z.dtype); th[fi] = z[:len(fi)]
        bs = b0.astype(z.dtype)
        if nb: bs = z[len(fi):].reshape(b0.shape)
        return th, bs

    def res(z):
        th, bs = unpack(z)
        # Bad trial points can overflow before the non-finite residual
        # fallback below gets a chance to replace them.  Treat those values
        # as invalid residuals without emitting a warning.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            r = (forward(core, amp, th, bs, x) - g) * sc
        return np.where(np.isfinite(r), r, 1e3)

    def jac(z):
        n = len(z); J = np.zeros((len(x), n)); h = 1e-30
        for i in range(n):
            zc = z.astype(complex); zc[i] += 1j * h
            th, bs = unpack(zc)
            # Mutated candidates can overflow while the complex-step
            # derivative is being scaled.  Such a column is not usable by
            # least_squares; keep the existing non-finite-column fallback
            # below, but suppress the expected NumPy warning here.
            with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
                col = (forward(core, amp, th, bs, x) - g).imag / h * sc
            J[:, i] = np.where(np.isfinite(col), col, 0.0)
        return J

    z0 = np.concatenate([th0[fi], b0.ravel() if nb else []])
    if len(z0) == 0 or len(z0) > len(x):
        return th0, b0
    try:
        sol = least_squares(res, z0, jac=jac, method="lm", max_nfev=iters * (len(z0) + 1))
        z = sol.x
    except Exception:
        return th0, b0
    th, bs = unpack(z)
    return th, bs

def max_err(core, amp, th, bs, x, g, kind):
    f = forward(core, amp, th, bs, x)
    denom = np.maximum(np.abs(g), np.finfo(float).tiny) if kind == "rel" else 1.0
    e = np.abs(f - g) / denom
    e = np.where(np.isfinite(e), e, np.inf)
    return float(np.max(e))

def max_ulp_error(core, amp, th, bs, x, tg):
    """Sampled float32 forward error normalized by local target float32 spacing."""
    if tg.kind != "rel":
        return None  # ULP scoring near zeros is not used for absolute-error targets.
    x32 = np.asarray(x, dtype=np.float32)
    th32 = np.asarray(th, dtype=np.float32)
    bs32 = np.asarray(bs, dtype=np.float32)
    with np.errstate(all="ignore"):
        f32 = np.asarray(forward(core, amp, th32, bs32, x32), dtype=np.float32)
    oracle64 = np.asarray(tg.g(np.asarray(x, dtype=np.float64)), dtype=np.float64)
    oracle32 = oracle64.astype(np.float32)
    spacing = np.maximum(np.abs(np.spacing(oracle32)).astype(np.float64),
                         float(np.nextafter(np.float32(0), np.float32(1))))
    ulps = np.abs(f32.astype(np.float64) - oracle64) / spacing
    ulps = np.where(np.isfinite(ulps), ulps, np.inf)
    return float(np.max(ulps))

def fit_minimax(core, amp, k, tg, theta0, betas0, free, n_nodes=400, iters=40, lawson=6,
                fit_betas=True):
    """LM + Lawson reweighting; returns (theta, betas, train_err)."""
    x = tg.nodes(n_nodes); g = tg.g(x)
    th, bs = np.array(theta0, float), np.array(betas0, float)
    w = np.ones(len(x)); best = (max_err(core, amp, th, bs, x, g, tg.kind), th, bs)
    for _ in range(lawson + 1):
        th, bs = lm_fit(core, amp, k, x, g, tg.kind, th, bs, free, w * len(x), iters, fit_betas)
        e = max_err(core, amp, th, bs, x, g, tg.kind)
        if e < best[0]: best = (e, th.copy(), bs.copy())
        if not np.isfinite(e): break
        f = forward(core, amp, th, bs, x)
        r = np.abs(f - g) * _scale(g, tg.kind)
        r = np.where(np.isfinite(r), r, 1.0)
        w = w * (r + 1e-300); w = w / w.sum()
    return best[1], best[2], best[0]

def pullback_warm(core, amp, k, tg, theta0, betas0, free, n_nodes=200, iters=300,
                  stats=None):
    """Fit the core to the pulled-back target A^{-k} g  (no residual amplification)."""
    if stats is not None:
        stats["pullback_calls"] += 1
        # Keep a separate counter for the canonical y*y amplifier.  Import
        # locally to avoid coupling the fitting module's import graph.
        from .dag import is_square_amp
        is_square = is_square_amp(amp)
        stats["pullback_square_calls"] += int(is_square)
    x = tg.nodes(n_nodes); g = tg.g(x)
    t = pullback(amp, betas0, g, x=x)
    if stats is not None:
        ok = t is not None
        stats["pullback_success"] += int(ok)
        stats["pullback_failure"] += int(not ok)
        stats["pullback_square_success"] += int(ok and is_square)
        stats["pullback_square_failure"] += int((not ok) and is_square)
    if t is None or len(theta0) == 0:
        return np.array(theta0, float)
    ident = identity()
    th, _ = lm_fit(core, ident, 0, x, t, tg.kind, theta0, np.zeros((0, 0)), free, np.ones(len(x)), iters)
    return th
