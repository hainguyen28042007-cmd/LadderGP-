"""Resumable equal-budget external & classical-search baselines (AN0-CMAES & PyOperon).

Evaluates every discovered model as an explicit `laddergp.dag.Prog` on the identical
`unseen_test(100_001)` grid and `HIGH_ACC_CMIN..cmax` window (`float64`), with
per-seed `--resume` and immediate backup mirroring to `backup_external_baselines/`.

Usage:
  python -m baseline.run_external                         # Run both AN0-CMAES & PyOperon (4 targets x 5 seeds x 300s)
  python -m baseline.run_external --methods pyoperon      # Run only PyOperon
  python -m baseline.run_external --methods cmaes         # Run only AN0 (k=0) + CMA-ES
"""
import argparse
import ast
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from laddergp.benchmarks import discrete_hv_from_points
from laddergp.dag import Prog, identity
from laddergp.fitting import fit_minimax, max_err
from laddergp.plots import save_combined_fronts, save_seed_front
from laddergp.targets import HIGH_ACC_CMIN, TARGETS
from experiments.analyze_10seeds import _cliffs_delta, _cliffs_delta_ci, _fmt_p, holm_bonferroni

PYTHON = sys.executable
RESULTS_DIR = REPO_ROOT / "results"
BACKUP_DIR = WORKSPACE_ROOT / "backups" / "external_baselines"
SUMMARY_OUT = REPO_ROOT / "results" / "baselines" / "EXTERNAL_BASELINES_SUMMARY.md"
DEFAULT_TARGETS = ["exp2", "cos", "erf", "exp2_wide"]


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
            if node.id in ("X1", "x", "x1"):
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


def run_cmaes_suite(targets, seeds: int, budget: int, workers: int, cmax: int):
    for idx, tgt in enumerate(targets, 1):
        outdir = RESULTS_DIR / f"{tgt}_an0_cmaes_{budget}s_{seeds}s"
        _hydrate_from_backup(outdir)
        for s in range(seeds):
            sf = outdir / "seed_fronts" / f"{tgt}_seed_{s:03d}_front.json"
            if sf.exists():
                _mirror_file(sf, outdir.name, "seed_fronts")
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
            print(f"[CMA-ES {idx}/{len(targets)} seed {s}/{seeds - 1}] {tgt}", flush=True)
            subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
            comb_dir = outdir / "combined"
            if comb_dir.exists():
                for fp in comb_dir.glob(f"{tgt}_1seeds_*"):
                    fp.unlink(missing_ok=True)
            for fp in (outdir / "seed_fronts").glob(f"{tgt}_seed_{s:03d}_*"):
                _mirror_file(fp, outdir.name, "seed_fronts")

        comb_cmd = [
            PYTHON, "-m", "laddergp", "search",
            "--target", tgt, "--no-amp", "--opt", "cmaes",
            "--workers", str(workers), "--budget", str(budget),
            "--seeds", str(seeds), "--seed", "0", "--cmax", str(cmax),
            "--outdir", str(outdir), "--plot-seeds", "--resume",
        ]
        subprocess.run(comb_cmd, cwd=str(REPO_ROOT), check=True)
        if (outdir / "combined").exists():
            for fp in (outdir / "combined").iterdir():
                if fp.is_file():
                    _mirror_file(fp, outdir.name, "combined")
        refresh_summary(targets, seeds, budget, cmax)


def run_pyoperon_suite(targets, seeds: int, budget: int, workers: int, cmax: int):
    from pyoperon.sklearn import SymbolicRegressor

    for idx, tgt in enumerate(targets, 1):
        tg = TARGETS[tgt]
        cmin_hi = HIGH_ACC_CMIN.get(tgt, 7)
        outdir_raw = RESULTS_DIR / f"{tgt}_pyoperon_{budget}s_{seeds}s"
        outdir_pol = RESULTS_DIR / f"{tgt}_pyoperon_polish_{budget}s_{seeds}s"
        _hydrate_from_backup(outdir_raw)
        _hydrate_from_backup(outdir_pol)

        x_train = tg.nodes(300).reshape(-1, 1)
        y_train = tg.g(x_train.ravel())
        xu = tg.unseen_test(100_001)
        yu = tg.g(xu)
        ident = identity()
        allowed = "add,sub,mul,div,constant,variable" + (",sqrt" if tg.allow_sqrt else "")
        unc = np.maximum(np.abs(y_train), 1e-12).tolist() if tg.kind == "rel" else None

        raw_seed_runs, pol_seed_runs = [], []
        for s in range(seeds):
            sf_raw = outdir_raw / "seed_fronts" / f"{tgt}_seed_{s:03d}_front.json"
            sf_pol = outdir_pol / "seed_fronts" / f"{tgt}_seed_{s:03d}_front.json"
            if sf_raw.exists() and sf_pol.exists():
                for rec_runs, sf_p in ((raw_seed_runs, sf_raw), (pol_seed_runs, sf_pol)):
                    rec = json.loads(sf_p.read_text(encoding="utf-8"))
                    rec_runs.append({
                        "seed": s,
                        "hypervolume": float(rec["hypervolume"]),
                        "hypervolume_high": float(rec["hypervolume_high"]),
                        "front": [tuple(pt) for pt in rec["front"]],
                        "archive": [tuple(pt) for pt in rec["archive"]],
                    })
                print(f"[PyOperon {idx}/{len(targets)} SKIP seed {s}] {tgt}", flush=True)
                continue

            print(f"[PyOperon {idx}/{len(targets)} RUN seed {s}/{seeds - 1}] {tgt} ({budget}s x {workers} threads)", flush=True)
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

            raw_best = {}
            pol_best = {}
            by_cost_cands = {}
            for item in reg.pareto_front_:
                expr = reg.get_model_string(item["tree"], precision=17)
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

            for label_run, best_map, outd, seed_acc in (
                ("pyoperon-raw", raw_best, outdir_raw, raw_seed_runs),
                ("pyoperon-f64-polish", pol_best, outdir_pol, pol_seed_runs),
            ):
                archive = [(c, v[0]) for c, v in sorted(best_map.items())]
                front, cur = [], np.inf
                for c, e in archive:
                    if e < cur:
                        front.append((c, e))
                        cur = e
                hv_full = discrete_hv_from_points(archive, cmax, cmin=1)
                hv_high = discrete_hv_from_points(archive, cmax, cmin=cmin_hi)
                seed_acc.append({
                    "seed": s, "hypervolume": hv_full, "hypervolume_high": hv_high,
                    "front": front, "archive": archive,
                })
                bp = None
                if front:
                    cb, eb = front[-1]
                    _, bprog, bth, bexpr = best_map[cb]
                    bprog.set_consts(bth)
                    bp = {
                        "ops": int(cb), "error": float(eb), "core_ops": int(cb),
                        "amp_ops": 0, "k": 0, "precision": "f64",
                        "theta": [float(v) for v in bth],
                        "operon_expr": bexpr,
                        "core_code": bprog.to_code("core"),
                    }
                save_seed_front(
                    str(outd), tgt, s, front, hv_full, archive,
                    mode=label_run, budget_s=budget, hv_high=hv_high,
                    cmin_high=cmin_hi, cmax=cmax,
                    stats={"wall_seconds": wall_s, "pareto_raw_count": len(reg.pareto_front_), "unique_structs": seen_structs},
                    best_program=bp,
                )
                for fp in (outd / "seed_fronts").glob(f"{tgt}_seed_{s:03d}_*"):
                    _mirror_file(fp, outd.name, "seed_fronts")
                print(f"  {label_run:20s} seed {s}: HV({cmin_hi}..{cmax})={hv_high:.2f} | wall={wall_s:.1f}s | structs={seen_structs}", flush=True)

        for label_run, outd, seed_acc in (
            ("pyoperon-raw", outdir_raw, raw_seed_runs),
            ("pyoperon-f64-polish", outdir_pol, pol_seed_runs),
        ):
            save_combined_fronts(str(outd), tgt, seed_acc, mode=label_run, budget_s=budget, cmin_high=cmin_hi, cmax=cmax)
            if (outd / "combined").exists():
                for fp in (outd / "combined").iterdir():
                    if fp.is_file():
                        _mirror_file(fp, outd.name, "combined")
        refresh_summary(targets, seeds, budget, cmax)


def _load_hvs(folder: Path, tgt: str, seeds: int):
    comb = folder / "combined" / f"{tgt}_{seeds}seeds_front.json"
    if comb.exists():
        return json.loads(comb.read_text(encoding="utf-8"))["hypervolumes_high"][:seeds]
    vals = []
    for s in range(seeds):
        sf = folder / "seed_fronts" / f"{tgt}_seed_{s:03d}_front.json"
        if not sf.exists():
            return None
        vals.append(float(json.loads(sf.read_text(encoding="utf-8"))["hypervolume_high"]))
    return vals


def refresh_summary(targets, seeds: int, budget: int, cmax: int):
    lines = [
        f"# Tổng hợp External & Classical Search Baselines (`{budget}s × 8 workers`, `N={seeds}`, Updated {time.strftime('%Y-%m-%d %H:%M:%S')})",
        "",
        f"> **Giao thức công bằng:** Cả `AN0-style reimplementation (CMA-ES, k=0)`, `PyOperon (raw, float32 cây biểu thức)` và `PyOperon (+f64 LM polish)` đều chạy đúng ngân sách `{budget}s × 8` luồng/nhân (`f64` dùng `Lawson`; `PyOperon` dùng mục tiêu bình phương/MSE nội bộ rồi quy đổi), chuyển cây/DAG về cùng `laddergp.dag.Prog` (`cmax={cmax}`), và đánh giá `HV(cmin..{cmax})` trên đúng `unseen_test(100_001)` (`seeds 0..{seeds-1}`).",
        "",
        f"| Target (`cmin..{cmax}`) | `LadderGP-evolved` (N={seeds}) | `FlatGP (no-amp)` (N={seeds}) | `AN0-reimpl (CMA-ES, k=0)` | `PyOperon (raw)` | `PyOperon (+f64 polish)` |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for tgt in targets:
        cmin = HIGH_ACC_CMIN.get(tgt, 7)
        zk_f = RESULTS_DIR / f"{tgt}_zk_300s_10s" / "combined" / f"{tgt}_10seeds_front.json"
        na_f = RESULTS_DIR / f"{tgt}_noamp_300s_10s" / "combined" / f"{tgt}_10seeds_front.json"
        zk_v = json.loads(zk_f.read_text(encoding="utf-8"))["hypervolumes_high"][:seeds] if zk_f.exists() else None
        na_v = json.loads(na_f.read_text(encoding="utf-8"))["hypervolumes_high"][:seeds] if na_f.exists() else None
        cm_v = _load_hvs(RESULTS_DIR / f"{tgt}_an0_cmaes_{budget}s_{seeds}s", tgt, seeds)
        pr_v = _load_hvs(RESULTS_DIR / f"{tgt}_pyoperon_{budget}s_{seeds}s", tgt, seeds)
        pp_v = _load_hvs(RESULTS_DIR / f"{tgt}_pyoperon_polish_{budget}s_{seeds}s", tgt, seeds)

        def fmt(arr):
            if arr is None:
                return "-"
            a = np.asarray(arr, float)
            return f"**{np.median(a):.2f}** ({np.percentile(a,25):.2f}–{np.percentile(a,75):.2f})"

        lines.append(f"| `{tgt}` (`{cmin}..{cmax}`) | {fmt(zk_v)} | {fmt(na_v)} | {fmt(cm_v)} | {fmt(pr_v)} | {fmt(pp_v)} |")

    SUMMARY_OUT.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    bak_md = BACKUP_DIR / "EXTERNAL_BASELINES_SUMMARY.md"
    bak_md.parent.mkdir(parents=True, exist_ok=True)
    bak_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[summary] updated {SUMMARY_OUT}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", choices=["cmaes", "pyoperon"], default=["cmaes", "pyoperon"])
    ap.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--budget", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cmax", type=int, default=16)
    a = ap.parse_args()

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    if "cmaes" in a.methods:
        run_cmaes_suite(a.targets, a.seeds, a.budget, a.workers, a.cmax)
    if "pyoperon" in a.methods:
        run_pyoperon_suite(a.targets, a.seeds, a.budget, a.workers, a.cmax)


if __name__ == "__main__":
    main()
