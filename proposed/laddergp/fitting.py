"""Constant fitting, pull-back warm starts, and numerical error metrics."""
import numpy as np
from scipy.optimize import least_squares
from .dag import identity, is_square_amp

_PULLBACK_CACHE = {}


def forward(core, amp, theta, betas, x):
    y = core.eval(x, theta)
    for b in betas:
        y = amp.eval(y, b)
    return y


def forward_checked(core, amp, theta, betas, x, limit=1e300):
    """Forward evaluation that rejects overflow at any Core or Amp node."""
    y = core.eval_checked(x, theta, limit)
    if y is None:
        return None
    for b in betas:
        y = amp.eval_checked(y, b, limit)
        if y is None:
            return None
    return y


def forward_and_jac(core, amp, theta, betas, free_idx, fit_betas, x):
    """Evaluate f(x) and exact forward-mode Jacobian df/dz in a single float64 pass."""
    x_arr = np.asarray(x, dtype=float)
    n_free = len(free_idx)
    k = len(betas)
    n_amp_c = amp.n_consts()
    free_amp = [i for i in range(n_amp_c) if i not in set(amp.fixed_const_indices())] if (k > 0 and fit_betas) else []
    total_cols = n_free + k * len(free_amp)

    core_cols = [-1] * core.n_consts()
    for col, ci in enumerate(free_idx):
        core_cols[int(ci)] = col

    y, dy = core.eval_with_tangents(x_arr, None, theta, core_cols, total_cols)
    for rung_idx, b in enumerate(betas):
        amp_cols = [-1] * n_amp_c
        if free_amp:
            base_col = n_free + rung_idx * len(free_amp)
            for offset, ci in enumerate(free_amp):
                amp_cols[ci] = base_col + offset
        y, dy = amp.eval_with_tangents(y, dy, b, amp_cols, total_cols)
    if dy is None:
        dy = np.zeros((x_arr.shape[0], total_cols), dtype=float)
    return y, dy


def _invert_single_rung(amp, b, target, order, iters=18, rtol=1e-14, atol=1e-15):
    """Invert amp(y; b) = target using coarse anchor continuation + vectorized damped Newton."""
    n = target.size
    n_anchors = min(n, 16)
    anchor_pos = np.unique(np.linspace(0, n - 1, n_anchors, dtype=int))
    anchor_idx = order[anchor_pos]
    anchor_y = np.empty(anchor_idx.size, dtype=float)

    prev = None
    for j, idx in enumerate(anchor_idx):
        goal = float(target[idx])
        guess = goal if prev is None else prev
        for _ in range(iters):
            if not np.isfinite(guess):
                return None
            f_arr, df_arr = amp.eval_and_dx(np.array([guess]), b)
            f0, deriv = float(f_arr[0]), float(df_arr[0])
            res = f0 - goal
            if np.isfinite(res) and abs(res) <= atol + rtol * max(1.0, abs(goal)):
                break
            if not np.isfinite(deriv) or abs(deriv) < 1e-14:
                break
            step = float(np.clip(res / deriv, -0.5 * (1.0 + abs(guess)), 0.5 * (1.0 + abs(guess))))
            accepted = False
            damping = 1.0
            for _ in range(6):
                trial = guess - damping * step
                ft = float(amp.eval(np.array([trial]), b)[0])
                if np.isfinite(ft) and abs(ft - goal) < abs(res):
                    guess = trial
                    accepted = True
                    break
                damping *= 0.5
            if not accepted:
                break
        fcheck = float(amp.eval(np.array([guess]), b)[0])
        if not (np.isfinite(fcheck) and abs(fcheck - goal) <= 1e-6 * max(1.0, abs(goal))):
            return None
        anchor_y[j] = guess
        prev = guess

    # Interpolate smooth initial guess along the ordered grid, then polish all points in parallel.
    ordered_goals = target[order]
    if anchor_pos.size == n:
        y_ord = anchor_y.copy()
    else:
        y_ord = np.interp(np.arange(n, dtype=float), anchor_pos.astype(float), anchor_y)

    tols = atol + rtol * np.maximum(1.0, np.abs(ordered_goals))
    for _ in range(20):
        f_vec, df_vec = amp.eval_and_dx(y_ord, b)
        res_vec = f_vec - ordered_goals
        active = np.abs(res_vec) > tols
        if not np.any(active):
            break
        safe_df = np.where(np.isfinite(df_vec) & (np.abs(df_vec) >= 1e-14), df_vec, np.nan)
        raw_step = np.where(active, res_vec / safe_df, 0.0)
        raw_step = np.where(np.isfinite(raw_step), raw_step, 0.0)
        cap = 0.5 * (1.0 + np.abs(y_ord))
        step = np.clip(raw_step, -cap, cap)
        best_y = y_ord.copy()
        best_err = np.abs(res_vec)
        still = active.copy()
        damping = 1.0
        for _ in range(8):
            if not np.any(still):
                break
            trial = y_ord - damping * step
            ft = amp.eval(trial, b)
            terr = np.abs(ft - ordered_goals)
            improved = still & np.isfinite(terr) & (terr < best_err)
            best_y = np.where(improved, trial, best_y)
            best_err = np.where(improved, terr, best_err)
            still = still & ~improved
            damping *= 0.5
        y_ord = best_y

    f_final = amp.eval(y_ord, b)
    if not (np.all(np.isfinite(y_ord)) and np.all(np.isfinite(f_final))):
        return None
    if not np.all(np.abs(f_final - ordered_goals) <= tols):
        return None
    y_out = np.empty_like(target)
    y_out[order] = y_ord
    return y_out


def pullback(amp, betas, g, iters=60, x=None, rtol=1e-14, atol=1e-15):
    """Invert each rung by continuation and damped Newton; reject bad inverses."""
    s = np.asarray(g, dtype=float)
    k = len(betas)
    if k == 0 or amp.cost() == 0:
        return s.copy()
    if is_square_amp(amp):
        if np.any(~np.isfinite(s)) or np.any(s < 0.0):
            return None
        out = s.copy()
        for _ in range(k):
            out = np.sqrt(out)
        return out

    cache_key = None
    if amp.n_consts() == 0:
        amp_sig = (tuple(tuple(n) for n in amp.nodes), amp.out)
        cache_key = (amp_sig, k, s.shape, float(s[0]), float(s[-1]), float(np.sum(s)))
        if cache_key in _PULLBACK_CACHE:
            cached = _PULLBACK_CACHE[cache_key]
            return None if cached is None else cached.copy()

    order = np.arange(s.size) if x is None else np.argsort(np.asarray(x))
    cur = s.copy()
    for b in reversed(betas):
        cur = _invert_single_rung(amp, b, cur, order, iters=iters, rtol=rtol, atol=atol)
        if cur is None:
            if cache_key is not None and len(_PULLBACK_CACHE) < 512:
                _PULLBACK_CACHE[cache_key] = None
            return None
    if cache_key is not None and len(_PULLBACK_CACHE) < 512:
        _PULLBACK_CACHE[cache_key] = cur.copy()
    return cur


def _scale(g, kind):
    return 1.0 / np.maximum(np.abs(g), 1e-300) if kind == "rel" else np.ones_like(g)


def lm_fit(core, amp, k, x, g, kind, theta0, betas0, free, weights, iters, fit_betas=True, use_lm=True, opt="lm"):
    """Levenberg-Marquardt (or Powell/CMA-ES) on the weighted end-to-end error."""
    if not use_lm and opt == "lm":
        opt = "powell"
    fi = np.flatnonzero(free)
    n_amp_c = amp.n_consts()
    free_amp = ([i for i in range(n_amp_c) if i not in set(amp.fixed_const_indices())]
                if (k > 0 and fit_betas) else [])
    nb = k * len(free_amp)
    sc = _scale(g, kind) * np.sqrt(weights)
    th0, b0 = np.array(theta0, float), np.array(betas0, float)

    def unpack(z):
        th = th0.copy()
        if len(fi):
            th[fi] = z[:len(fi)]
        bs = b0.copy()
        if nb:
            sub = z[len(fi):].reshape(k, len(free_amp))
            for r_idx in range(k):
                for off, ci in enumerate(free_amp):
                    bs[r_idx, ci] = sub[r_idx, off]
        return th, bs

    cache = {"z": None, "r": None, "J": None}

    def _eval_both(z):
        if cache["z"] is not None and np.array_equal(z, cache["z"]):
            return cache["r"], cache["J"]
        th, bs = unpack(z)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            f, dy = forward_and_jac(core, amp, th, bs, fi, bool(nb), x)
            raw_r = (f - g) * sc
            finite_mask = np.isfinite(raw_r) & (np.abs(raw_r) <= 1e120)
            r = np.where(finite_mask, raw_r, 1e3)
            J = dy * sc[:, None]
            J = np.where(finite_mask[:, None] & np.isfinite(J) & (np.abs(J) <= 1e120), J, 0.0)
        cache["z"] = z.copy()
        cache["r"] = r
        cache["J"] = J
        return r, J

    def res(z):
        return _eval_both(z)[0]

    def jac(z):
        return _eval_both(z)[1]

    init_parts = [th0[fi]]
    if nb:
        init_parts.append(np.array([b0[r_idx, ci] for r_idx in range(k) for ci in free_amp], dtype=float))
    z0 = np.concatenate(init_parts)
    if len(z0) == 0 or len(z0) > len(x):
        return th0, b0
    try:
        if opt == "lm":
            # With an analytical `jac` callable, SciPy's MINPACK `lmder` increments `nfev`
            # once per residual evaluation (~1-2 per LM iteration), independent of len(z0).
            sol = least_squares(res, z0, jac=jac, method="lm", x_scale="jac",
                                max_nfev=max(25, iters * 2))
            z = sol.x
        elif opt == "cmaes":
            import cma
            from scipy.optimize import minimize

            def loss_mse(z):
                th, bs = unpack(z)
                f = forward_checked(core, amp, th, bs, x)
                if f is None:
                    return 1e12
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    r = np.where(np.isfinite(f), (f - g) * sc, 1e3)
                    r = np.where(np.isfinite(r) & (np.abs(r) <= 1e60), r, 1e3)
                    return float(np.mean(r * r))

            if len(z0) == 1:
                sol = minimize(loss_mse, z0, method="Powell",
                               options={"maxfev": max(40, iters * 3)})
                z = sol.x if loss_mse(sol.x) < loss_mse(z0) else z0
            else:
                z_scale = np.maximum(0.25 * np.abs(z0), 0.25)
                u0 = np.zeros_like(z0)
                es = cma.CMAEvolutionStrategy(
                    u0.tolist(),
                    1.0,
                    {
                        "verbose": -9,
                        "verb_disp": 0,
                        "verb_log": 0,
                        "maxfevals": max(80, iters * max(6, len(z0))),
                        "tolfun": 1e-11,
                        "tolx": 1e-11,
                    },
                )
                while not es.stop():
                    cand_us = es.ask()
                    vals = [loss_mse(z0 + z_scale * np.asarray(u, dtype=float)) for u in cand_us]
                    es.tell(cand_us, vals)
                z_best = z0 + z_scale * np.asarray(es.result.xbest, dtype=float)
                z = z_best if loss_mse(z_best) < loss_mse(z0) else z0
        else:
            from scipy.optimize import minimize

            def loss_mse(z):
                th, bs = unpack(z)
                f = forward_checked(core, amp, th, bs, x)
                if f is None:
                    return 1e12
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    r = np.where(np.isfinite(f), (f - g) * sc, 1e3)
                    r = np.where(np.isfinite(r) & (np.abs(r) <= 1e60), r, 1e3)
                    return float(np.mean(r * r))

            sol = minimize(loss_mse, z0, method="Powell",
                           options={"maxfev": max(40, iters * max(2, len(z0)))})
            z = sol.x if loss_mse(sol.x) < loss_mse(z0) else z0
    except Exception:
        return th0, b0
    return unpack(z)


def max_err(core, amp, th, bs, x, g, kind):
    f = forward_checked(core, amp, th, bs, x)
    if f is None:
        return float("inf")
    denom = np.maximum(np.abs(g), np.finfo(float).tiny) if kind == "rel" else 1.0
    e = np.abs(f - g) / denom
    e = np.where(np.isfinite(e), e, np.inf)
    return float(np.max(e))


def fitness_score(err, theta, betas, *, constant_weight=0.01, hi=1e6):
    """Score sampled error with a generic soft barrier only on extreme constants (>1e6)."""
    if not np.isfinite(err):
        return float(err)
    vals = np.concatenate([np.asarray(theta, float).ravel(),
                           np.asarray(betas, float).ravel()])
    if vals.size == 0:
        return float(err)
    av = np.maximum(np.abs(vals), np.finfo(float).tiny)
    outside = np.maximum(0.0, np.log(av / hi)) ** 2
    regularizer = float(np.sum(outside))
    return float(err * (1.0 + constant_weight * regularizer))


def fit_minimax(core, amp, k, tg, theta0, betas0, free, n_nodes=400, iters=40, lawson=6,
                fit_betas=True, use_lm=True, opt="lm"):
    """LM (or Powell/CMA-ES) + Lawson reweighting; returns (theta, betas, train_err)."""
    if not use_lm and opt == "lm":
        opt = "powell"
    x = tg.nodes(n_nodes); g = tg.g(x)
    th, bs = np.array(theta0, float), np.array(betas0, float)
    w = np.ones(len(x)); best = (max_err(core, amp, th, bs, x, g, tg.kind), th, bs)
    for step_idx in range(lawson + 1):
        th, bs = lm_fit(core, amp, k, x, g, tg.kind, th, bs, free, w * len(x), iters, fit_betas,
                        use_lm=use_lm, opt=opt)
        e = max_err(core, amp, th, bs, x, g, tg.kind)
        if e < best[0]:
            best = (e, th.copy(), bs.copy())
        if not np.isfinite(e) or step_idx == lawson:
            break
        f = forward(core, amp, th, bs, x)
        r = np.abs(f - g) * _scale(g, tg.kind)
        r = np.where(np.isfinite(r), r, 1.0)
        w = w * (r + 1e-300)
        w_sum = w.sum()
        if not np.isfinite(w_sum) or w_sum <= 0:
            break
        w = w / w_sum
    return best[1], best[2], best[0]


def pullback_warm(core, amp, k, tg, theta0, betas0, free, n_nodes=160, iters=220,
                  stats=None, use_lm=True, opt="lm"):
    """Fit the core to A^{-k} g; skip immediately if Core has no free constants."""
    if len(theta0) == 0 or not np.any(free):
        if stats is not None:
            stats["pullback_warm_unavailable"] = stats.get("pullback_warm_unavailable", 0) + 1
        return None
    if stats is not None:
        stats["pullback_calls"] += 1
    x = tg.nodes(n_nodes); g = tg.g(x)
    t = pullback(amp, betas0, g, x=x)
    if stats is not None:
        ok = t is not None
        stats["pullback_success"] += int(ok)
        stats["pullback_failure"] += int(not ok)
        stats["pullback_fallback"] += int(not ok)
    if t is None:
        return None
    ident = identity()
    th, _ = lm_fit(core, ident, 0, x, t, tg.kind, theta0, np.zeros((0, 0)), free,
                   np.ones(len(x)), iters, use_lm=use_lm, opt=opt)
    return th
