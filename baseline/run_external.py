"""Resumable equal-budget external & classical-search baselines (AN0-CMAES, PyOperon, PySR Float64, eggp).

Evaluates every discovered model as an explicit `laddergp.dag.Prog` on the identical
`unseen_test(100_001)` grid and `HIGH_ACC_CMIN..cmax` window (`float64`), with
per-seed `--resume` and immediate backup mirroring to `backup_external_baselines/`.

Usage:
  python -m baseline.run_external                         # Run both AN0-CMAES & PyOperon (4 targets x 5 seeds x 300s)
  python -m baseline.run_external --methods pyoperon      # Run only PyOperon
  python -m baseline.run_external --methods cmaes         # Run only AN0 (k=0) + CMA-ES
  python -m baseline.run_external --methods pysr          # PySR (SymbolicRegression.jl, precision=64)
  python -m baseline.run_external --methods eggp --eggp-gens N   # eggp via WSL (baseline/repos/eggp/eggp)
"""
import argparse
import ast
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT
for _p in (REPO_ROOT, REPO_ROOT / "proposed"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from experiments.eval_harness import prog_n_consts, prog_tree_ops
from laddergp.benchmarks import discrete_hv_from_points
from laddergp.dag import Prog, identity
from laddergp.fitting import fit_minimax, max_err
from laddergp.plots import save_combined_fronts, save_seed_front
from laddergp.targets import HIGH_ACC_CMIN, TARGETS
from experiments.analyze_10seeds import _cliffs_delta, _cliffs_delta_ci, _fmt_p, holm_bonferroni

PYTHON = sys.executable
RESULTS_DIR = REPO_ROOT / "figs" / "confirm_200_209" / "sota_external"
BACKUP_DIR = WORKSPACE_ROOT / "backups" / "external_baselines"
SUMMARY_OUT = RESULTS_DIR / "EXTERNAL_BASELINES_SUMMARY.md"
DEFAULT_TARGETS = ["exp2", "cos", "erf", "exp2_wide", "tanh"]


def expr_to_prog(expr_str: str) -> Prog:
    """Convert an Operon / infix Python expression string in `X1` into a canonical `Prog` DAG."""
    tree = ast.parse(expr_str.strip(), mode="eval")
    nodes = []
    memo = {}
    next_id = [1]

    def emit(op, a, b):
        key = (op, float(a) if op == "c" else a, b)
        if key in memo:
            return memo[key]
        uid = next_id[0]
        next_id[0] += 1
        nodes.append([uid, op, float(a) if op == "c" else a, b])
        memo[key] = uid
        return uid

    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Name):
            if node.id in ("X1", "x", "x1", "x0"):
                return 0
            raise ValueError(f"Unknown variable {node.id}")
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return emit("c", float(node.value), None)
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.UAdd):
                return visit(node.operand)
            if isinstance(node.op, ast.USub):
                if isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float)):
                    return emit("c", -float(node.operand.value), None)
                zero = emit("c", 0.0, None)
                return emit("-", zero, visit(node.operand))
        if isinstance(node, ast.BinOp):
            op_map = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
            op_sym = op_map.get(type(node.op))
            if op_sym is None:
                raise ValueError(f"Unsupported binary op {type(node.op)}")
            return emit(op_sym, visit(node.left), visit(node.right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sqrt":
            return emit("s", visit(node.args[0]), None)
        raise ValueError(f"Unsupported AST node: {ast.dump(node)}")

    out_uid = visit(tree)
    return Prog(nodes, out_uid).simplify()


def _mirror_file(src: Path, run_dir_name: str, sub: str):
    if not src.exists():
        return
    dst = BACKUP_DIR / run_dir_name / sub / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _hydrate_from_backup(outdir: Path):
    bak_run = BACKUP_DIR / outdir.name
    if not bak_run.exists():
        return
    for sub in ("seed_fronts", "combined"):
        src_dir = bak_run / sub
        if not src_dir.exists():
            continue
        dst_dir = outdir / sub
        dst_dir.mkdir(parents=True, exist_ok=True)
        for fp in src_dir.iterdir():
            dst = dst_dir / fp.name
            if fp.is_file() and not dst.exists():
                shutil.copy2(fp, dst)


def run_cmaes_suite(targets, seed0: int, seeds: int, budget: int, workers: int, cmax: int, outbase: Path):
    env = os.environ.copy()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[var] = "1"
    env["PYTHONPATH"] = f"{REPO_ROOT / 'proposed'}{os.pathsep}{REPO_ROOT}"
    for idx, tgt in enumerate(targets, 1):
        outdir = outbase / f"{tgt}_an0_cmaes_{budget}s"
        for i in range(seeds):
            s = seed0 + i
            sf = outdir / "seed_fronts" / f"{tgt}_seed_{s:03d}_front.json"
            if sf.exists() and sf.stat().st_size > 200:
                print(f"[CMA-ES {idx}/{len(targets)} SKIP s{s}] {tgt}", flush=True)
                continue
            cmd = [
                PYTHON, "-m", "laddergp", "search",
                "--target", tgt,
                "--no-amp",
                "--opt", "cmaes",
                "--workers", str(workers),
                "--budget", str(budget),
                "--seeds", "1",
                "--seed", str(s),
                "--cmax", str(cmax),
                "--outdir", str(outdir),
                "--plot-seeds",
                "--resume",
            ]
            print(f"[CMA-ES {idx}/{len(targets)} RUN s{s}] {tgt} ({budget}s x {workers})", flush=True)
            subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)
        refresh_summary(targets, seed0, seeds, budget, cmax, outbase)


def _out_dirs(outbase: Path, tgt: str, method: str, budget: int):
    return outbase / f"{tgt}_{method}_raw_{budget}s", outbase / f"{tgt}_{method}_polish_{budget}s"


def _seed_done(outbase: Path, tgt: str, method: str, budget: int, s: int) -> bool:
    return all(
        (d / "seed_fronts" / f"{tgt}_seed_{s:03d}_front.json").exists()
        and (d / "seed_fronts" / f"{tgt}_seed_{s:03d}_front.json").stat().st_size > 200
        for d in _out_dirs(outbase, tgt, method, budget)
    )


def _train_data(tg):
    x_train = tg.nodes(300).reshape(-1, 1)
    return x_train, tg.g(x_train.ravel())


def _score_and_save(tgt: str, s: int, exprs, method: str, budget: int, cmax: int, outbase: Path, stats: dict):
    """Score infix model strings (variable `x`/`x0`/`X1`) raw and after f64 L_inf polish on the unseen grid; save both fronts."""
    tg = TARGETS[tgt]
    cmin_hi = HIGH_ACC_CMIN.get(tgt, 7)
    outdir_raw, outdir_pol = _out_dirs(outbase, tgt, method, budget)
    xu = tg.unseen_test(100_001)
    yu = tg.g(xu)
    ident = identity()

    raw_best = {}
    pol_best = {}
    by_cost_cands = {}
    for expr in exprs:
        try:
            prog = expr_to_prog(expr)
        except Exception:
            continue
        c = prog.cost()
        if c > cmax:
            continue
        th0 = prog.consts()
        eu_raw = max_err(prog, ident, th0, np.zeros((0, 0)), xu, yu, tg.kind)
        if np.isfinite(eu_raw):
            if c not in raw_best or eu_raw < raw_best[c][0]:
                raw_best[c] = (eu_raw, prog.copy(), th0.copy(), expr)
            sig = (tuple((n[1], None if n[1] == "c" else n[2], None if n[1] == "c" else n[3]) for n in prog.nodes), prog.out)
            bucket = by_cost_cands.setdefault(c, {})
            if sig not in bucket or eu_raw < bucket[sig][0]:
                bucket[sig] = (eu_raw, prog.copy(), th0.copy(), expr)

    seen_structs = 0
    for c, sig_map in sorted(by_cost_cands.items()):
        # Polish up to top 5 distinct structures per operation cost in float64
        for eu_raw, prog, th0, expr in sorted(sig_map.values(), key=lambda z: z[0])[:5]:
            seen_structs += 1
            free = np.ones(prog.n_consts(), dtype=bool)
            th_p, _, _ = fit_minimax(prog, ident, 0, tg, th0, np.zeros((0, 0)), free, n_nodes=300, iters=45, lawson=6)
            eu_pol = max_err(prog, ident, th_p, np.zeros((0, 0)), xu, yu, tg.kind)
            if np.isfinite(eu_pol) and (c not in pol_best or eu_pol < pol_best[c][0]):
                pol_best[c] = (eu_pol, prog.copy(), th_p.copy(), expr)
            if np.isfinite(eu_raw) and (c not in pol_best or eu_raw < pol_best[c][0]):
                pol_best[c] = (eu_raw, prog.copy(), th0.copy(), expr)

    for label_run, best_map, outd in (
        (f"{method}-raw", raw_best, outdir_raw),
        (f"{method}-f64-polish", pol_best, outdir_pol),
    ):
        archive = [(c, v[0]) for c, v in sorted(best_map.items())]
        front, cur = [], np.inf
        for c, e in archive:
            if e < cur:
                front.append((c, e))
                cur = e
        hv_full = discrete_hv_from_points(archive, cmax, cmin=1)
        hv_high = discrete_hv_from_points(archive, cmax, cmin=cmin_hi)
        front_structures = []
        for c_pt, e_pt in front:
            _, p_pt, th_pt, expr_pt = best_map[c_pt]
            p_copy = p_pt.copy()
            p_copy.set_consts(th_pt)
            front_structures.append({
                "ops": int(c_pt),
                "tree_ops": prog_tree_ops(p_copy),
                "n_consts": prog_n_consts(p_copy),
                "error": float(e_pt),
                "core_ops": int(c_pt),
                "amp_ops": 0,
                "k": 0,
                "core_code": p_copy.to_code("core"),
                "source_expr": expr_pt,
            })
        bp = None
        if front:
            cb, eb = front[-1]
            _, bprog, bth, bexpr = best_map[cb]
            bprog.set_consts(bth)
            bp = {
                "ops": int(cb), "tree_ops": prog_tree_ops(bprog),
                "n_consts": prog_n_consts(bprog),
                "error": float(eb), "core_ops": int(cb),
                "amp_ops": 0, "k": 0, "precision": "f64",
                "theta": [float(v) for v in bth],
                "source_expr": bexpr,
                "core_code": bprog.to_code("core"),
            }
        save_seed_front(
            str(outd), tgt, s, front, hv_full, archive,
            mode=label_run, budget_s=budget, hv_high=hv_high,
            cmin_high=cmin_hi, cmax=cmax,
            front_structures=front_structures,
            stats={**stats, "unique_structs": seen_structs},
            best_program=bp,
        )
        print(f"  {label_run:20s} s{s}: HV({cmin_hi}..{cmax})={hv_high:.2f} | wall={stats.get('wall_seconds', 0):.1f}s | structs={seen_structs}", flush=True)


def run_pyoperon_suite(targets, seed0: int, seeds: int, budget: int, workers: int, cmax: int, outbase: Path):
    from pyoperon.sklearn import SymbolicRegressor

    for idx, tgt in enumerate(targets, 1):
        tg = TARGETS[tgt]
        x_train, y_train = _train_data(tg)
        allowed = "add,sub,mul,div,constant,variable" + (",sqrt" if tg.allow_sqrt else "")
        unc = np.maximum(np.abs(y_train), 1e-12).tolist() if tg.kind == "rel" else None

        for i in range(seeds):
            s = seed0 + i
            if _seed_done(outbase, tgt, "pyoperon", budget, s):
                print(f"[PyOperon {idx}/{len(targets)} SKIP s{s}] {tgt}", flush=True)
                continue

            print(f"[PyOperon {idx}/{len(targets)} RUN s{s}] {tgt} ({budget}s x {workers} threads)", flush=True)
            t0 = time.perf_counter()
            reg = SymbolicRegressor(
                allowed_symbols=allowed,
                objectives=["rmse", "length"],
                optimizer="lm",
                optimizer_iterations=25,
                local_search_probability=1.0,
                lamarckian_probability=1.0,
                uncertainty=unc,
                max_length=40,
                max_depth=12,
                population_size=1000,
                generations=1_000_000,
                max_evaluations=100_000_000,
                n_threads=workers,
                max_time=budget,
                random_state=s,
            )
            reg.fit(x_train, y_train)
            wall_s = time.perf_counter() - t0
            exprs = [reg.get_model_string(item["tree"], precision=17) for item in reg.pareto_front_]
            _score_and_save(tgt, s, exprs, "pyoperon", budget, cmax, outbase,
                            {"wall_seconds": wall_s, "pareto_raw_count": len(exprs)})

        refresh_summary(targets, seed0, seeds, budget, cmax, outbase)


def run_pysr_suite(targets, seed0: int, seeds: int, budget: int, workers: int, cmax: int, outbase: Path):
    # juliacall reads the thread count only at first import
    os.environ.setdefault("PYTHON_JULIACALL_THREADS", str(workers))
    os.environ.setdefault("PYTHON_JULIACALL_HANDLE_SIGNALS", "yes")
    from pysr import PySRRegressor

    for idx, tgt in enumerate(targets, 1):
        tg = TARGETS[tgt]
        x_train, y_train = _train_data(tg)
        # Weighted L2 = relative error for rel targets (same intent as Operon's `uncertainty`)
        w = 1.0 / np.maximum(np.abs(y_train), 1e-12) ** 2 if tg.kind == "rel" else None

        for i in range(seeds):
            s = seed0 + i
            if _seed_done(outbase, tgt, "pysr", budget, s):
                print(f"[PySR {idx}/{len(targets)} SKIP s{s}] {tgt}", flush=True)
                continue

            print(f"[PySR {idx}/{len(targets)} RUN s{s}] {tgt} ({budget}s x {workers} threads, Float64)", flush=True)
            t0 = time.perf_counter()
            reg = PySRRegressor(
                binary_operators=["+", "-", "*", "/"],
                unary_operators=["sqrt"] if tg.allow_sqrt else [],
                precision=64,
                maxsize=35,
                niterations=1_000_000,
                timeout_in_seconds=budget,
                parallelism="multithreading",
                random_state=s,
                temp_equation_file=True,
                progress=False,
                verbosity=0,
            )
            reg.fit(x_train, y_train, weights=w)
            wall_s = time.perf_counter() - t0
            exprs = [str(e) for e in reg.equations_["equation"]]
            _score_and_save(tgt, s, exprs, "pysr", budget, cmax, outbase,
                            {"wall_seconds": wall_s, "pareto_raw_count": len(exprs)})

        refresh_summary(targets, seed0, seeds, budget, cmax, outbase)


EGGP_BIN = REPO_ROOT / "baseline" / "repos" / "eggp" / "eggp"  # srtree v2.0.1.2 Linux build, run via WSL


def _wsl_path(p: Path) -> str:
    p = p.resolve()
    return f"/mnt/{p.drive[0].lower()}{p.as_posix()[2:]}"


def _parse_eggp_csv(text: str):
    """eggp `--print-pareto --to-numpy` CSV -> infix strings with fitted constants substituted."""
    import csv
    import io
    import re
    exprs = []
    # eggp does not quote fields, so the comma in `x[:, 0]` must go before CSV parsing
    for row in csv.DictReader(io.StringIO(text.replace("x[:, 0]", "x"))):
        theta = [float(v) for v in row["theta"].split(";") if v.strip()]
        exprs.append(re.sub(r"t\[(\d+)\]", lambda m: f"({theta[int(m.group(1))]!r})", row["Expression"]))
    return exprs


def run_eggp_suite(targets, seed0: int, seeds: int, budget: int, workers: int, cmax: int, outbase: Path, gens: int):
    """eggp has no time limit or seed flag: each 'seed' = `workers` independent eggp processes with
    `gens` generations calibrated to ~`budget` seconds; Pareto fronts are pooled."""
    for idx, tgt in enumerate(targets, 1):
        tg = TARGETS[tgt]
        x_train, y_train = _train_data(tg)
        data_dir = outbase / "eggp_data"
        data_dir.mkdir(parents=True, exist_ok=True)
        csv_path = data_dir / f"{tgt}_train.csv"
        np.savetxt(csv_path, np.c_[x_train.ravel(), y_train], delimiter=",", header="x0,y", comments="", fmt="%.17g")
        non_terms = "Add,Sub,Mul,Div" + (",Sqrt" if tg.allow_sqrt else "")

        for i in range(seeds):
            s = seed0 + i
            if _seed_done(outbase, tgt, "eggp", budget, s):
                print(f"[eggp {idx}/{len(targets)} SKIP s{s}] {tgt}", flush=True)
                continue
            print(f"[eggp {idx}/{len(targets)} RUN s{s}] {tgt} ({workers} procs x {gens} gens)", flush=True)
            # eggp splits the -d argument on spaces, so pass a bare file name and run from its folder
            cmd = ["wsl", "-d", "Ubuntu-24.04", "--", _wsl_path(EGGP_BIN),
                   "-d", csv_path.name, "-g", str(gens), "-s", "35",
                   "--non-terminals", non_terms, "--print-pareto", "--to-numpy", "--opt-iter", "50"]
            t0 = time.perf_counter()
            procs = [subprocess.Popen(cmd, cwd=str(data_dir), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                     for _ in range(workers)]
            outs = [p.communicate() for p in procs]
            wall_s = time.perf_counter() - t0
            exprs = []
            for p, (out, err) in zip(procs, outs):
                if p.returncode != 0:
                    raise RuntimeError(f"eggp failed ({p.returncode}): {err[-500:]}")
                exprs += _parse_eggp_csv(out)
            _score_and_save(tgt, s, exprs, "eggp", budget, cmax, outbase,
                            {"wall_seconds": wall_s, "pareto_raw_count": len(exprs), "generations": gens, "procs": workers})

        refresh_summary(targets, seed0, seeds, budget, cmax, outbase)


def _load_hvs(folder: Path, tgt: str, seed0: int, seeds: int):
    vals = []
    for i in range(seeds):
        s = seed0 + i
        sf = folder / "seed_fronts" / f"{tgt}_seed_{s:03d}_front.json"
        if not sf.exists():
            return None
        vals.append(float(json.loads(sf.read_text(encoding="utf-8"))["hypervolume_high"]))
    return vals


def refresh_summary(targets, seed0: int, seeds: int, budget: int, cmax: int, outbase: Path):
    lines = [
        f"# External SOTA Baselines (`{budget}s x 8 workers`, seeds `{seed0}..{seed0 + seeds - 1}`, `N={seeds}`, Updated {time.strftime('%Y-%m-%d %H:%M:%S')})",
        "",
        f"| Target (`cmin..{cmax}`) | `AN0-CMAES` (k=0) | `PyOperon` raw / +polish | `PySR f64` raw / +polish | `eggp` raw / +polish |",
        "|---|---:|---:|---:|---:|",
    ]

    def fmt(arr):
        if arr is None:
            return "-"
        a = np.asarray(arr, float)
        return f"**{np.median(a):.2f}** ({np.percentile(a,25):.2f}-{np.percentile(a,75):.2f})"

    for tgt in targets:
        cmin = HIGH_ACC_CMIN.get(tgt, 7)
        cells = [fmt(_load_hvs(outbase / f"{tgt}_an0_cmaes_{budget}s", tgt, seed0, seeds))]
        for m in ("pyoperon", "pysr", "eggp"):
            raw_d, pol_d = _out_dirs(outbase, tgt, m, budget)
            cells.append(f"{fmt(_load_hvs(raw_d, tgt, seed0, seeds))} / {fmt(_load_hvs(pol_d, tgt, seed0, seeds))}")
        lines.append(f"| `{tgt}` (`{cmin}..{cmax}`) | " + " | ".join(cells) + " |")

    out_md = outbase / "EXTERNAL_BASELINES_SUMMARY.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[summary] updated {out_md}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", choices=["cmaes", "pyoperon", "pysr", "eggp"], default=["cmaes", "pyoperon"])
    ap.add_argument("--eggp-gens", type=int, default=0, help="eggp generations per process, calibrated to ~--budget seconds (required for eggp)")
    ap.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS)
    ap.add_argument("--seed0", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--budget", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cmax", type=int, default=16)
    ap.add_argument("--outbase", default="figs/confirm_200_209/sota_external")
    a = ap.parse_args()

    outbase = REPO_ROOT / a.outbase
    outbase.mkdir(parents=True, exist_ok=True)
    if "cmaes" in a.methods:
        run_cmaes_suite(a.targets, a.seed0, a.seeds, a.budget, a.workers, a.cmax, outbase)
    if "pyoperon" in a.methods:
        run_pyoperon_suite(a.targets, a.seed0, a.seeds, a.budget, a.workers, a.cmax, outbase)
    if "pysr" in a.methods:
        run_pysr_suite(a.targets, a.seed0, a.seeds, a.budget, a.workers, a.cmax, outbase)
    if "eggp" in a.methods:
        if a.eggp_gens <= 0:
            ap.error("--eggp-gens is required for eggp (no time limit in eggp; calibrate to --budget)")
        run_eggp_suite(a.targets, a.seed0, a.seeds, a.budget, a.workers, a.cmax, outbase, a.eggp_gens)


if __name__ == "__main__":
    main()
