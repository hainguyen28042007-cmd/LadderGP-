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
            if n[1] != "c":
                st += [n[2], n[3]]
        return seen

    def prune(self):
        L = self.live()
        self.nodes = [n for n in self.nodes if n[0] in L]
        self.fixed_consts.intersection_update(L)
        return self

    def cost(self):
        L = self.live()
        return sum(1 for n in self.nodes if n[0] in L and n[1] != "c")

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
                else:           v[uid] = v[a] / v[b]
            out = v[self.out]
        # Broadcast constant outputs without multiplying by the input. The old
        # `out + 0*x` idiom emitted invalid-multiply warnings when an upstream
        # candidate produced NaN; non-finite values remain visible to fitness.
        return np.broadcast_to(np.asarray(out), np.shape(x))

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
                else:           value = v[a] / v[b]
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
                lines.append(f"    v{k} = {nm[a]} {op} {nm[b]}")
        return f"def {name}({xname}):\n" + "\n".join(lines) + f"\n    return {nm[self.out]}"

def from_code(src):
    """Parse the straight-line programs printed in the paper ('c1 = 1.5', 'x3 = c1 / x2')."""
    ids, nodes, nxt = {"x": 0}, [], 1
    out = 0
    for ln in src.strip().splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("def"):
            continue
        if ln.startswith("return"):
            out = ids[ln.split()[1]]; continue
        lhs, rhs = [s.strip() for s in ln.split("=", 1)]
        t = rhs.split()
        if len(t) == 1:
            nodes.append([nxt, "c", float(t[0]), None])
        else:
            nodes.append([nxt, t[1], ids[t[0]], ids[t[2]]])
        ids[lhs] = nxt; nxt += 1
    return Prog(nodes, out).prune()

def identity():
    return Prog([], 0)

def canonicalize_input_self_division(p):
    """Rewrite literal x/x to a fixed constant 1.

    This is valid only when the caller has proved the input domain excludes
    zero.  The fixed marker prevents the fitter from changing 1 into another
    free constant.
    """
    q = p.copy()
    for n in q.nodes:
        if n[1] == "/" and n[2] == 0 and n[3] == 0:
            n[1], n[2], n[3] = "c", 1.0, None
            q.fixed_consts.add(n[0])
    return q.prune()

def square_amp():
    """y*y  (used only to canonicalise a folded squaring tail, never injected by hand)."""
    return Prog([[1, "*", 0, 0]], 1)

def theory_square_amp():
    """Canonical exp2 rung: A(y) = y*y - beta."""
    return Prog([[1, "*", 0, 0], [2, "c", 0.0, None], [3, "-", 1, 2]], 3)

def is_theory_square_amp(p):
    """Return whether p is exactly the canonical y*y-beta rung."""
    live = p.live()
    if p.cost() != 2 or p.out == 0 or len(live) != 3:
        return False
    by = {n[0]: n for n in p.nodes}
    out = by.get(p.out)
    if out is None or out[1] != "-":
        return False
    sq = by.get(out[2]); const = by.get(out[3])
    return (sq is not None and sq[1] == "*" and sq[2] == 0 and sq[3] == 0
            and const is not None and const[1] == "c")

def mutate_square(p, rng, max_ops):
    """Directed mutation: append a square of the current output."""
    q = p.copy()
    nu = q.next_uid()
    q.nodes.append([nu, "*", q.out, q.out])
    q.out = nu
    q.prune()
    return q if q.cost() <= max_ops else p.copy()

def compose(p, a):
    """a o p  (apply amplifier a to the output of p)."""
    q = p.copy(); m = {0: p.out}; nu = q.next_uid()
    for uid, op, x, y in a.nodes:
        m[uid] = nu
        q.nodes.append([nu, op, x if op == "c" else m[x], y if op == "c" else m[y]]); nu += 1
    q.out = m[a.out]
    return q.prune()

def _edges(p):
    E = [("out", None)]
    for j, n in enumerate(p.nodes):
        if n[1] != "c":
            E += [(j, 2), (j, 3)]
    return E

def _earlier(p, pos):
    return [0] + [n[0] for n in p.nodes[:pos]]

def new_const(rng, lo=-2.0, hi=3.0):
    return rng.choice((-1, 1)) * 10 ** rng.uniform(lo, hi)

def mutate(p, rng, max_ops):
    q = p.copy(); r = rng.random()
    if r < 0.4:  # insert a vertex on a random edge
        e = rng.choice(_edges(q))
        if e[0] == "out": cons, pos, src = None, len(q.nodes), q.out
        else: cons, pos = q.nodes[e[0]], e[0]; src = cons[e[1]]
        nu = q.next_uid()
        if rng.random() < 0.35:
            q.nodes.insert(pos, [nu, "c", new_const(rng), None]); other = nu; nu += 1; pos += 1
        else:
            other = rng.choice(_earlier(q, pos))
        a, b = (src, other) if rng.random() < 0.5 else (other, src)
        q.nodes.insert(pos, [nu, rng.choice(OPS), a, b])
        if cons is None: q.out = nu
        else: cons[e[1]] = nu
    elif r < 0.7:  # delete a vertex (replace its uses by one of its operands)
        cand = [n for n in q.nodes]
        if cand:
            n = rng.choice(cand)
            rep = rng.choice([n[2], n[3]]) if n[1] != "c" else 0
            for m in q.nodes:
                if m is not n and m[1] != "c":
                    if m[2] == n[0]: m[2] = rep
                    if m[3] == n[0]: m[3] = rep
            if q.out == n[0]: q.out = rep
            q.nodes.remove(n)
    else:  # rewire a random edge
        e = rng.choice(_edges(q))
        pos = len(q.nodes) if e[0] == "out" else e[0]
        u = rng.choice(_earlier(q, pos))
        if e[0] == "out": q.out = u
        else: q.nodes[e[0]][e[1]] = u
    q.prune()
    return q if q.cost() <= max_ops else p.copy()

def fold_square_tail(p):
    """Detect a repeated squaring tail  ((g^2)^2)^2 ...  of a core and strip it: returns (C', s)."""
    by = {n[0]: n for n in p.nodes}
    s, u = 0, p.out
    while u != 0 and by[u][1] == "*" and by[u][2] == by[u][3]:
        s += 1; u = by[u][2]
    return Prog(p.nodes, u).prune(), s

def live_square_count(p):
    """Count live self-products in a program (the structural amplifier pattern)."""
    live = p.live()
    return sum(1 for n in p.nodes
               if n[0] in live and n[1] == "*" and n[2] == n[3])

def is_square_amp(p):
    """True only for the canonical single-node y*y amplifier."""
    live = p.live()
    node = next((n for n in p.nodes if n[0] == p.out), None)
    return (p.cost() == 1 and p.out != 0 and len(live) == 1 and node is not None
            and node[1] == "*" and node[2] == 0 and node[3] == 0)

def is_affine_amp(p, tol=1e-10):
    """Numerically reject amplifiers whose second finite difference is zero."""
    if p.cost() == 0:
        return False
    y = np.array([-0.75, 0.0, 0.75])
    try:
        v = np.asarray(p.eval(y, p.consts()), dtype=float)
    except Exception:
        return False
    if not np.all(np.isfinite(v)):
        return False
    second = v[2] - 2.0 * v[1] + v[0]
    return abs(second) <= tol * max(1.0, float(np.max(np.abs(v))))

def unfold(core, amp, theta_amp=None):
    """Inverse of fold: absorb one amplifier application into the core."""
    a = amp.copy()
    if theta_amp is not None:
        a.set_consts(theta_amp)
    return compose(core, a)
