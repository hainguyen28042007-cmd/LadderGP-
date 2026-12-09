"""Straight-line DAG representation, operation accounting, and variation operators."""
import random
import numpy as np

OPS = "+-*/"


class Prog:
    """Straight-line program. node = [uid, op, a, b]; op 'c' => constant with value a.
    uid 0 is the single input. The list order is a topological order."""

    def __init__(self, nodes=None, out=0, fixed_consts=None):
        self.nodes = [list(n) for n in nodes] if nodes else []
        self.out = out
        self.fixed_consts = set(fixed_consts or ())

    def copy(self):
        return Prog(self.nodes, self.out, self.fixed_consts)

    def next_uid(self):
        return 1 + max([0] + [n[0] for n in self.nodes])

    # -- constants
    def consts(self):
        return np.array([n[2] for n in self.nodes if n[1] == "c"], dtype=float)

    def set_consts(self, theta):
        i = 0
        for n in self.nodes:
            if n[1] == "c":
                if n[0] not in self.fixed_consts:
                    n[2] = float(theta[i])
                i += 1

    def fixed_const_indices(self):
        indices = []
        const_index = 0
        for n in self.nodes:
            if n[1] == "c":
                if n[0] in self.fixed_consts:
                    indices.append(const_index)
                const_index += 1
        return indices

    def n_consts(self):
        return sum(1 for n in self.nodes if n[1] == "c")

    # -- structure
    def live(self):
        by = {n[0]: n for n in self.nodes}
        seen, st = set(), [self.out]
        while st:
            u = st.pop()
            if u == 0 or u in seen:
                continue
            seen.add(u)
            n = by[u]
            if n[1] == "sqrt":
                st.append(n[2])
            elif n[1] != "c":
                st += [n[2], n[3]]
        return seen

    def prune(self):
        L = self.live()
        self.nodes = [n for n in self.nodes if n[0] in L]
        self.fixed_consts.intersection_update(L)
        return self

    def simplify(self):
        """Lossless peephole canonicalization: CSE, identity/self-cancel, and chained-constant folding."""
        self.prune()
        for _ in range(5):
            changed = False
            by_id = {}
            const_val = {}
            expr_key_to_uid = {}
            remap = {}

            # Pass 1: remap operands, eliminate u-u / u/u, fold pure-constant ops, and apply CSE.
            new_nodes = []
            for uid, op, a, b in self.nodes:
                if op != "c":
                    a = remap.get(a, a)
                    if op != "sqrt" and b is not None:
                        b = remap.get(b, b)

                if op == "c":
                    new_nodes.append([uid, "c", float(a), None])
                    by_id[uid] = new_nodes[-1]
                    const_val[uid] = float(a)
                    continue

                # Canonicalize division by a non-fixed constant (u / c -> u * (1/c)) so '/' always means variable denominator.
                if (op == "/" and b in const_val and b not in self.fixed_consts and
                        abs(const_val[b]) > 1e-300 and np.isfinite(1.0 / const_val[b]) and a not in const_val):
                    inv_uid = 1 + max([0] + [n[0] for n in self.nodes] + [n[0] for n in new_nodes])
                    inv_val = float(1.0 / const_val[b])
                    inv_node = [inv_uid, "c", inv_val, None]
                    new_nodes.append(inv_node)
                    by_id[inv_uid] = inv_node
                    const_val[inv_uid] = inv_val
                    b = inv_uid
                    op = "*"
                    changed = True

                # Self-cancellation identities on identical non-constant operands (when finite).
                if op == "-" and a == b:
                    new_nodes.append([uid, "c", 0.0, None])
                    by_id[uid] = new_nodes[-1]
                    const_val[uid] = 0.0
                    changed = True
                    continue
                if op == "/" and a == b:
                    new_nodes.append([uid, "c", 1.0, None])
                    by_id[uid] = new_nodes[-1]
                    const_val[uid] = 1.0
                    changed = True
                    continue

                # Constant folding when all operands are non-fixed constants.
                if op == "sqrt" and a in const_val and a not in self.fixed_consts and const_val[a] >= 0.0:
                    val = float(np.sqrt(const_val[a]))
                    new_nodes.append([uid, "c", val, None])
                    by_id[uid] = new_nodes[-1]
                    const_val[uid] = val
                    changed = True
                    continue
                if (op != "sqrt" and a in const_val and b in const_val and
                        a not in self.fixed_consts and b not in self.fixed_consts):
                    va, vb = const_val[a], const_val[b]
                    val = None
                    if op == "+": val = va + vb
                    elif op == "-": val = va - vb
                    elif op == "*": val = va * vb
                    elif op == "/" and abs(vb) > 1e-300: val = va / vb
                    if val is not None and np.isfinite(val):
                        new_nodes.append([uid, "c", float(val), None])
                        by_id[uid] = new_nodes[-1]
                        const_val[uid] = float(val)
                        changed = True
                        continue

                # Commutative canonical key for Common Subexpression Elimination (CSE).
                if op in ("+", "*"):
                    key = (op, min(a, b), max(a, b))
                else:
                    key = (op, a, b)
                existing = expr_key_to_uid.get(key)
                if existing is not None:
                    remap[uid] = existing
                    changed = True
                    continue

                expr_key_to_uid[key] = uid
                node = [uid, op, a, b]
                new_nodes.append(node)
                by_id[uid] = node

            self.out = remap.get(self.out, self.out)
            self.nodes = new_nodes
            self.prune()

            # Pass 2: collapse chained single-use additive/multiplicative constants (e.g. c5 + (c4 + v)).
            use_counts = {0: 0}
            for uid, op, a, b in self.nodes:
                use_counts[uid] = 0
            use_counts[self.out] = use_counts.get(self.out, 0) + 1
            for uid, op, a, b in self.nodes:
                if op == "sqrt":
                    use_counts[a] = use_counts.get(a, 0) + 1
                elif op != "c":
                    use_counts[a] = use_counts.get(a, 0) + 1
                    use_counts[b] = use_counts.get(b, 0) + 1

            by_id = {n[0]: n for n in self.nodes}

            def _is_free_const(u):
                return u in by_id and by_id[u][1] == "c" and u not in self.fixed_consts

            def _as_affine_offset(u):
                """If u is single-use (+/- with one free const), return (sign_w, w_id, c_val)."""
                if u not in by_id or use_counts.get(u, 0) != 1:
                    return None
                _, op_, x_, y_ = by_id[u]
                if op_ == "+":
                    if _is_free_const(x_): return (1, y_, float(by_id[x_][2]))
                    if _is_free_const(y_): return (1, x_, float(by_id[y_][2]))
                elif op_ == "-":
                    if _is_free_const(x_): return (-1, y_, float(by_id[x_][2]))
                    if _is_free_const(y_): return (1, x_, -float(by_id[y_][2]))
                return None

            def _as_scale_factor(u):
                """If u is single-use (* or / with one free const), return (exp_w, w_id, c_val)."""
                if u not in by_id or use_counts.get(u, 0) != 1:
                    return None
                _, op_, x_, y_ = by_id[u]
                if op_ == "*":
                    if _is_free_const(x_): return (1, y_, float(by_id[x_][2]))
                    if _is_free_const(y_): return (1, x_, float(by_id[y_][2]))
                elif op_ == "/":
                    if _is_free_const(x_): return (-1, y_, float(by_id[x_][2]))
                    if _is_free_const(y_) and abs(float(by_id[y_][2])) > 1e-300:
                        return (1, x_, 1.0 / float(by_id[y_][2]))
                return None

            for idx, node in enumerate(self.nodes):
                uid, op, a, b = node
                if op in ("+", "-"):
                    c_node, other, c_first = (
                        (a, b, True) if _is_free_const(a) else
                        (b, a, False) if _is_free_const(b) else
                        (None, None, False)
                    )
                    inner = _as_affine_offset(other) if c_node is not None else None
                    if inner is not None:
                        sign_w, w_id, c_in = inner
                        c_out = float(by_id[c_node][2])
                        if op == "+":
                            new_sign, new_c = sign_w, c_out + c_in
                        elif c_first:  # c_out - (sign_w * w + c_in)
                            new_sign, new_c = -sign_w, c_out - c_in
                        else:          # (sign_w * w + c_in) - c_out
                            new_sign, new_c = sign_w, c_in - c_out
                        if np.isfinite(new_c):
                            by_id[c_node][2] = float(new_c)
                            node[1] = "+" if new_sign > 0 else "-"
                            node[2], node[3] = c_node, w_id
                            changed = True
                            break
                elif op in ("*", "/"):
                    c_node, other, c_first = (
                        (a, b, True) if _is_free_const(a) else
                        (b, a, False) if _is_free_const(b) else
                        (None, None, False)
                    )
                    inner = _as_scale_factor(other) if c_node is not None else None
                    if inner is not None:
                        exp_w, w_id, c_in = inner
                        c_out = float(by_id[c_node][2])
                        new_exp, new_c = None, None
                        if op == "*":
                            new_exp, new_c = exp_w, c_out * c_in
                        elif c_first and abs(c_in) > 1e-300:   # c_out / (c_in * w^exp_w)
                            new_exp, new_c = -exp_w, c_out / c_in
                        elif not c_first and abs(c_out) > 1e-300:  # (c_in * w^exp_w) / c_out
                            new_exp, new_c = exp_w, c_in / c_out
                        if new_c is not None and np.isfinite(new_c):
                            by_id[c_node][2] = float(new_c)
                            node[1] = "*" if new_exp > 0 else "/"
                            node[2], node[3] = c_node, w_id
                            changed = True
                            break
                    # Distribute (c / u +/- u) * u -> u * u +/- c when inner nodes are single-use.
                    if op == "*":
                        for sum_id, mul_u in ((a, b), (b, a)):
                            if sum_id not in by_id or use_counts.get(sum_id, 0) != 1:
                                continue
                            _, sop, sx, sy = by_id[sum_id]
                            if sop not in ("+", "-"):
                                continue
                            div_id, plain_u, div_first = (
                                (sx, sy, True) if (sx in by_id and by_id[sx][1] == "/" and sy == mul_u) else
                                (sy, sx, False) if (sy in by_id and by_id[sy][1] == "/" and sx == mul_u) else
                                (None, None, False)
                            )
                            if div_id is None or use_counts.get(div_id, 0) != 1:
                                continue
                            _, _, num_c, den_u = by_id[div_id]
                            if den_u == mul_u and _is_free_const(num_c):
                                # Reuse sum_id for u * u and current node for +/- with num_c.
                                by_id[sum_id][1], by_id[sum_id][2], by_id[sum_id][3] = "*", mul_u, mul_u
                                if sop == "+":
                                    node[1], node[2], node[3] = "+", sum_id, num_c
                                elif div_first:  # (c/u - u) * u = c - u*u
                                    node[1], node[2], node[3] = "-", num_c, sum_id
                                else:            # (u - c/u) * u = u*u - c
                                    node[1], node[2], node[3] = "-", sum_id, num_c
                                changed = True
                                break
                        if changed:
                            break
            self.prune()
            if not changed:
                break
        return self

    def cost(self):
        L = self.live()
        return sum(1 for n in self.nodes if n[0] in L and n[1] != "c")

    def has_division(self):
        L = self.live()
        return any(n[0] in L and n[1] == "/" for n in self.nodes)

    def is_pole_free(self, x, theta=None, limit=1e150):
        """Check that all denominators stay strictly single-signed and finite across x."""
        v = {0: np.asarray(x, dtype=float)}
        ci = 0
        with np.errstate(all="ignore"):
            for uid, op, a, b in self.nodes:
                if op == "c":
                    val = float(a if theta is None or uid in self.fixed_consts else theta[ci])
                    ci += 1
                    if not np.isfinite(val):
                        return False
                    v[uid] = val
                elif op == "+":
                    v[uid] = v[a] + v[b]
                elif op == "-":
                    v[uid] = v[a] - v[b]
                elif op == "*":
                    v[uid] = v[a] * v[b]
                elif op == "sqrt":
                    va = np.asarray(v[a], dtype=float)
                    if np.any(~np.isfinite(va)) or float(np.min(va)) < 0.0:
                        return False
                    v[uid] = np.sqrt(va)
                else:
                    vb = np.asarray(v[b], dtype=float)
                    if np.any(~np.isfinite(vb)):
                        return False
                    if vb.ndim == 0:
                        if abs(float(vb)) <= 1e-12:
                            return False
                    else:
                        if not (float(np.min(vb)) > 1e-12 or float(np.max(vb)) < -1e-12):
                            return False
                    v[uid] = v[a] / vb
                arr = np.asarray(v[uid], dtype=float)
                if np.any(~np.isfinite(arr)) or float(np.max(np.abs(arr))) > limit:
                    return False
        return True

    def sample_pole_free_thetas(self, x_probe, rng, count):
        """Sample up to `count` random constant vectors whose denominators do not cross zero."""
        n_c = self.n_consts()
        if count <= 0 or n_c == 0:
            return []
        base = self.consts()
        fixed_idx = set(self.fixed_const_indices())
        accepted = []
        max_draws = count * 18
        for draw in range(max_draws):
            hi_exp = 1.6 if draw % 2 == 0 else 3.8
            cand = np.array([
                base[i] if i in fixed_idx else new_const(rng, -2.0, hi_exp)
                for i in range(n_c)
            ], dtype=float)
            if self.is_pole_free(x_probe, cand):
                accepted.append(cand)
                if len(accepted) >= count:
                    break
        while len(accepted) < count:
            hi_exp = 1.6 if len(accepted) % 2 == 0 else 3.8
            accepted.append(np.array([
                base[i] if i in fixed_idx else new_const(rng, -2.0, hi_exp)
                for i in range(n_c)
            ], dtype=float))
        return accepted

    def eval(self, x, theta=None):
        v = {0: x}
        ci = 0
        with np.errstate(all="ignore"):
            for uid, op, a, b in self.nodes:
                if op == "c":
                    v[uid] = (a if theta is None or uid in self.fixed_consts
                              else theta[ci])
                    ci += 1
                elif op == "+": v[uid] = v[a] + v[b]
                elif op == "-": v[uid] = v[a] - v[b]
                elif op == "*": v[uid] = v[a] * v[b]
                elif op == "sqrt":
                    va = np.asarray(v[a])
                    if np.iscomplexobj(va):
                        v[uid] = np.where(np.real(va) > 0, np.sqrt(va), np.nan + 0j)
                    else:
                        v[uid] = np.sqrt(va)
                else:           v[uid] = np.divide(v[a], v[b])
            out = v[self.out]
        # Broadcast constant outputs without multiplying by the input. The old
        # `out + 0*x` idiom emitted invalid-multiply warnings when an upstream
        # candidate produced NaN; non-finite values remain visible to fitness.
        return np.broadcast_to(np.asarray(out), np.shape(x))

    def eval_with_tangents(self, x, dx, theta, param_cols, total_cols):
        """Forward evaluation + exact forward-mode tangent matrix (shape (M, total_cols)).

        x has shape (M,). dx is None or shape (M, total_cols) for input node 0.
        param_cols maps each constant index ci -> column in 0..total_cols-1 (or -1 if fixed).
        """
        m = x.shape[0]
        v = {0: x}
        dv = {0: dx}
        ci = 0
        with np.errstate(all="ignore"):
            for uid, op, a, b in self.nodes:
                if op == "c":
                    col = -1 if uid in self.fixed_consts else param_cols[ci]
                    val = float(a if theta is None or uid in self.fixed_consts else theta[ci])
                    v[uid] = np.full(m, val, dtype=float)
                    if col >= 0:
                        g = np.zeros((m, total_cols), dtype=float)
                        g[:, col] = 1.0
                        dv[uid] = g
                    else:
                        dv[uid] = None
                    ci += 1
                elif op == "+":
                    v[uid] = v[a] + v[b]
                    da, db = dv[a], dv[b]
                    dv[uid] = db if da is None else (da if db is None else da + db)
                elif op == "-":
                    v[uid] = v[a] - v[b]
                    da, db = dv[a], dv[b]
                    dv[uid] = (-db if db is not None else None) if da is None else (da if db is None else da - db)
                elif op == "*":
                    va, vb = v[a], v[b]
                    v[uid] = va * vb
                    da, db = dv[a], dv[b]
                    if da is None and db is None:
                        dv[uid] = None
                    elif db is None:
                        dv[uid] = vb[:, None] * da
                    elif da is None:
                        dv[uid] = va[:, None] * db
                    else:
                        dv[uid] = vb[:, None] * da + va[:, None] * db
                elif op == "sqrt":
                    va = v[a]
                    sr = np.where(va > 0.0, np.sqrt(np.maximum(va, 0.0)), np.nan)
                    v[uid] = sr
                    da = dv[a]
                    dv[uid] = None if da is None else (0.5 / sr)[:, None] * da
                else:
                    va, vb = v[a], v[b]
                    inv_b = 1.0 / vb
                    q = va * inv_b
                    v[uid] = q
                    da, db = dv[a], dv[b]
                    if da is None and db is None:
                        dv[uid] = None
                    elif db is None:
                        dv[uid] = inv_b[:, None] * da
                    elif da is None:
                        dv[uid] = (-q * inv_b)[:, None] * db
                    else:
                        dv[uid] = inv_b[:, None] * (da - q[:, None] * db)
            return v[self.out], dv[self.out]

    def eval_and_dx(self, x, theta=None):
        """Return (f(x), df/dx) as 1D float64 arrays for vectorized Newton inversion."""
        x_arr = np.asarray(x, dtype=float)
        v = {0: x_arr}
        dv = {0: np.ones_like(x_arr)}
        ci = 0
        with np.errstate(all="ignore"):
            for uid, op, a, b in self.nodes:
                if op == "c":
                    val = float(a if theta is None or uid in self.fixed_consts else theta[ci])
                    v[uid] = np.full(x_arr.shape, val, dtype=float)
                    dv[uid] = np.zeros_like(x_arr)
                    ci += 1
                elif op == "+":
                    v[uid] = v[a] + v[b]; dv[uid] = dv[a] + dv[b]
                elif op == "-":
                    v[uid] = v[a] - v[b]; dv[uid] = dv[a] - dv[b]
                elif op == "*":
                    v[uid] = v[a] * v[b]; dv[uid] = dv[a] * v[b] + v[a] * dv[b]
                elif op == "sqrt":
                    sr = np.where(v[a] > 0.0, np.sqrt(np.maximum(v[a], 0.0)), np.nan)
                    v[uid] = sr; dv[uid] = 0.5 * dv[a] / sr
                else:
                    inv_b = np.divide(1.0, v[b])
                    q = v[a] * inv_b
                    v[uid] = q; dv[uid] = (dv[a] - q * dv[b]) * inv_b
            out = np.broadcast_to(np.asarray(v[self.out], dtype=float), x_arr.shape).copy()
            dout = np.broadcast_to(np.asarray(dv[self.out], dtype=float), x_arr.shape).copy()
        return out, dout

    def eval_checked(self, x, theta=None, limit=1e300):
        """Evaluate while rejecting non-finite or explosive intermediates."""
        v = {0: x}
        ci = 0
        with np.errstate(all="ignore"):
            for uid, op, a, b in self.nodes:
                if op == "c":
                    value = (a if theta is None or uid in self.fixed_consts
                             else theta[ci])
                    ci += 1
                elif op == "+": value = v[a] + v[b]
                elif op == "-": value = v[a] - v[b]
                elif op == "*": value = v[a] * v[b]
                elif op == "sqrt": value = np.sqrt(v[a])
                else:           value = np.divide(v[a], v[b])
                value = np.asarray(value)
                if (not np.all(np.isfinite(value)) or
                        np.any(np.abs(value) > limit)):
                    return None
                v[uid] = value
            out = v[self.out]
        return np.broadcast_to(np.asarray(out), np.shape(x))

    def to_code(self, name="f", xname="x"):
        nm = {0: xname}
        lines, ci = [], 0
        for uid, op, a, b in self.nodes:
            if op == "c":
                ci += 1; nm[uid] = f"c{ci}"
                lines.append(f"    c{ci} = {a!r}")
        k = 0
        for uid, op, a, b in self.nodes:
            if op != "c":
                k += 1; nm[uid] = f"v{k}"
                if op == "sqrt":
                    lines.append(f"    v{k} = sqrt({nm[a]})")
                else:
                    lines.append(f"    v{k} = {nm[a]} {op} {nm[b]}")
        return f"def {name}({xname}):\n" + "\n".join(lines) + f"\n    return {nm[self.out]}"

def from_code(src):
    """Parse the straight-line programs printed in the paper ('c1 = 1.5', 'x3 = c1 / x2', 'x1 = sqrt(x)')."""
    ids, nodes, nxt = {"x": 0}, [], 1
    out = 0
    for ln in src.strip().splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("def"):
            continue
        if ln.startswith("return"):
            out = ids[ln.split()[1]]; continue
        lhs, rhs = [s.strip() for s in ln.split("=", 1)]
        if rhs.startswith("sqrt(") and rhs.endswith(")"):
            arg = rhs[5:-1].strip()
            nodes.append([nxt, "sqrt", ids[arg], None])
        else:
            t = rhs.split()
            if len(t) == 1:
                nodes.append([nxt, "c", float(t[0]), None])
            else:
                nodes.append([nxt, t[1], ids[t[0]], ids[t[2]]])
        ids[lhs] = nxt; nxt += 1
    return Prog(nodes, out).prune()

def identity():
    return Prog([], 0)

def square_amp():
    """Canonical one-operation amplifier for a self-product tail found in Core."""
    return Prog([[1, "*", 0, 0]], 1)

def theory_amplifier(target_name):
    """Return a target-identity amplifier used as a weak structural prior.

    The recurrence is exact algebraically; its constants remain fit parameters.
    These are not complete target programs and do not seed a solved candidate.
    """
    if target_name in ("exp2", "exp2_wide"):       # 2**(2x) = (2**x)**2
        return square_amp()
    if target_name in ("cos", "cos_wide"):        # cos(2x) = 2*cos(x)**2 - 1
        return Prog([[1, "c", 2.0, None], [2, "c", 1.0, None],
                     [3, "*", 0, 0], [4, "*", 1, 3],
                     [5, "-", 4, 2]], 5)
    if target_name == "tanh":       # tanh(2x) = 2*tanh(x)/(1+tanh(x)**2)
        return Prog([[1, "c", 2.0, None], [2, "c", 1.0, None],
                     [3, "*", 0, 0], [4, "+", 2, 3],
                     [5, "*", 1, 0], [6, "/", 5, 4]], 6)
    if target_name == "log1p":      # log(1+2x+x**2) = 2*log(1+x)
        return Prog([[1, "c", 2.0, None], [2, "*", 0, 0],
                     [3, "*", 1, 0], [4, "+", 2, 3]], 4)
    raise ValueError(
        f"no theory-guided amplifier prior for control/non-self-similar target {target_name!r}; "
        "use --mode zero-knowledge or --no-amp"
    )

def compose(p, a):
    """a o p  (apply amplifier a to the output of p)."""
    q = p.copy(); m = {0: p.out}; nu = q.next_uid()
    for uid, op, x, y in a.nodes:
        m[uid] = nu
        if op == "c":
            q.nodes.append([nu, "c", x, None])
        elif op == "sqrt":
            q.nodes.append([nu, "sqrt", m[x], None])
        else:
            q.nodes.append([nu, op, m[x], m[y]])
        nu += 1
    q.out = m[a.out]
    return q.prune()

def fold_square_tail(p):
    """Extract repeated output self-products from Core; return (base_core, count)."""
    by = {n[0]: n for n in p.nodes}
    count, node_id = 0, p.out
    while node_id != 0:
        node = by[node_id]
        if node[1] != "*" or node[2] != node[3]:
            break
        count += 1
        node_id = node[2]
    return Prog(p.nodes, node_id, p.fixed_consts).prune(), count

def is_square_amp(p):
    """Whether the amplifier is exactly the canonical one-node y*y program."""
    if p.cost() != 1 or p.out == 0:
        return False
    node = next((n for n in p.nodes if n[0] == p.out), None)
    return (node is not None and node[1] == "*" and
            node[2] == 0 and node[3] == 0)

def is_degenerate_amp(p):
    """True when an amplifier with >0 ops is constant or strictly affine in y.

    Constant or affine post-compositions (a*y + b) cannot increase approximation
    order beyond the rational core itself, so spending rung operations on them
    is strictly suboptimal.
    """
    if p.cost() == 0:
        return False
    probe_y = np.array([0.35, 0.85, 1.35], dtype=float)
    # Test with two deterministic constant assignments to avoid accidental cancellation.
    for fill in (1.7, -2.3):
        th = np.full(p.n_consts(), fill, dtype=float)
        out = p.eval_checked(probe_y, th)
        if out is None:
            continue
        if np.max(np.abs(out - out[0])) < 1e-11:
            continue
        second_diff = abs(out[0] - 2.0 * out[1] + out[2])
        if second_diff > 1e-10 * (1.0 + np.max(np.abs(out))):
            return False
    return True

def _edges(p):
    E = [("out", None)]
    for j, n in enumerate(p.nodes):
        if n[1] == "sqrt":
            E.append((j, 2))
        elif n[1] != "c":
            E += [(j, 2), (j, 3)]
    return E

def _earlier(p, pos):
    return [0] + [n[0] for n in p.nodes[:pos]]

def new_const(rng, lo=-2.0, hi=3.5):
    return rng.choice((-1, 1)) * 10 ** rng.uniform(lo, hi)

def _mutate_once(p, rng, max_ops, allow_sqrt=False, focus_uids=None):
    q = p.copy()
    focus = set(focus_uids or ())
    # An empty program has nothing to delete or rewire; always insert on it.
    r = 0.0 if not q.nodes else rng.random()
    touched = set()
    if r < 0.50:  # insert a vertex on an edge (optionally localized near previous step)
        all_edges = _edges(q)
        if focus and rng.random() < 0.55:
            local_edges = [
                ed for ed in all_edges
                if (ed[0] == "out" and q.out in focus) or
                   (ed[0] != "out" and (q.nodes[ed[0]][0] in focus or q.nodes[ed[0]][ed[1]] in focus))
            ]
            e = rng.choice(local_edges) if local_edges else rng.choice(all_edges)
        else:
            e = rng.choice(all_edges)
        if e[0] == "out": cons, pos, src = None, len(q.nodes), q.out
        else: cons, pos = q.nodes[e[0]], e[0]; src = cons[e[1]]
        nu = q.next_uid()
        if allow_sqrt and rng.random() < 0.2:
            q.nodes.insert(pos, [nu, "sqrt", src, None])
            touched.update((nu, src))
        else:
            if rng.random() < 0.44:
                q.nodes.insert(pos, [nu, "c", new_const(rng), None]); other = nu; nu += 1; pos += 1
            else:
                earlier = _earlier(q, pos)
                local_src = [u for u in earlier if u in focus or u == src]
                non_const = [0] + [n[0] for n in q.nodes[:pos] if n[1] != "c"]
                if local_src and focus and rng.random() < 0.55:
                    other = rng.choice(local_src)
                elif non_const and rng.random() < 0.75:
                    other = rng.choice(non_const)
                else:
                    other = rng.choice(earlier)
            a, b = (src, other) if rng.random() < 0.5 else (other, src)
            op = rng.choice(OPS)
            if a == b and op in ("-", "/"):
                op = "*" if rng.random() < 0.7 else "+"
            q.nodes.insert(pos, [nu, op, a, b])
            touched.update((nu, a, b))
        if cons is None: q.out = nu
        else: cons[e[1]] = nu
    elif r < 0.75:  # delete a vertex (replace its uses by one of its operands)
        cand = [n for n in q.nodes]
        if cand:
            n = rng.choice(cand)
            if n[1] == "c":
                rep = 0
            elif n[1] == "sqrt":
                rep = n[2]
            else:
                rep = rng.choice([n[2], n[3]])
            for m in q.nodes:
                if m is not n and m[1] != "c":
                    if m[2] == n[0]: m[2] = rep
                    if m[1] != "sqrt" and m[3] == n[0]: m[3] = rep
            if q.out == n[0]: q.out = rep
            q.nodes.remove(n)
            touched.add(rep)
    else:  # rewire a random edge
        e = rng.choice(_edges(q))
        pos = len(q.nodes) if e[0] == "out" else e[0]
        u = rng.choice(_earlier(q, pos))
        if e[0] == "out": q.out = u
        else: q.nodes[e[0]][e[1]] = u
        touched.add(u)
    q.prune()
    return (q, touched) if q.cost() <= max_ops else (p.copy(), set())

def mutate(p, rng, max_ops, allow_sqrt=False):
    # 1..3 raw graph edits before peephole simplify so 2-edge rational/polynomial motifs aren't folded mid-step.
    u = rng.random()
    steps = 1 if u < 0.55 else (2 if u < 0.87 else 3)
    q = p.copy()
    focus = set()
    headroom = max_ops + 2
    for _ in range(steps):
        q, focus = _mutate_once(q, rng, headroom, allow_sqrt=allow_sqrt, focus_uids=focus)
    q.simplify()
    return q if q.cost() <= max_ops else p.copy()

def unfold(core, amp, theta_amp=None):
    """Inverse of fold: absorb one amplifier application into the core."""
    a = amp.copy()
    if theta_amp is not None:
        a.set_consts(theta_amp)
    return compose(core, a)
