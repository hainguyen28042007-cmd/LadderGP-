"""Reproducible native float64 PyOperon 0.6.1 benchmark runner (Linux / WSL2)
with Full-Front TaylorModel (DEG=10, dps=60) certification.

Why this script exists
----------------------
The prebuilt PyPI wheel of `pyoperon 0.6.1` is compiled with `-DUSE_SINGLE_PRECISION=ON`
(`float32` + AsmJit). To test whether the gap between Operon and numerical-approximation GP
is an arithmetic precision artifact, we compile official `heal-research/operon`
(commit `d4b53a63e94b628b3fc89ca117aef46c3a7a443a`) and `heal-research/pyoperon` (`0.6.1`)
from source in native double precision (`float64`):

  1. Build C++23 dependencies via `pyoperon/script/dependencies.py` with:
       -DUSE_SINGLE_PRECISION=OFF -DUSE_ASMJIT=OFF -DCMAKE_CXX_COMPILER=g++-14
     (Operon's CMakeLists.txt:312 restricts USE_ASMJIT to USE_SINGLE_PRECISION=ON;
      disabling AsmJit selects the Eve SIMD double-precision backend.)
  2. Build and install `pyoperon` into the same venv using `pip install --no-build-isolation .`.
  3. Run this script inside that venv; `verify_float64()` asserts
     `np.asarray(pyoperon.Dataset(X).Values).dtype == np.float64` before starting.

Uses identical hyperparameters (`pop=1000, LM=25, max_length=40, max_depth=12,
objectives=['rmse', 'length'], uncertainty=|y| for relative-error targets, 300s x 8 threads`),
identical `unseen_test(100_001)` grid, DAG conversion (`expr_to_prog`), and L_inf minimax polish
as `baseline/run_external.py`.

Usage (inside Linux / WSL2 venv with native float64 pyoperon):
  python3 baseline/run_operon_f64_wsl.py --targets exp2 cos erf exp2_wide tanh --seed0 200 --seeds 5 --budget 300 --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "proposed"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pyoperon as op
from pyoperon.sklearn import SymbolicRegressor

from baseline.run_external import expr_to_prog
from experiments.certify_programs import certify_program
from experiments.eval_harness import prog_n_consts, prog_tree_ops
from laddergp.benchmarks import discrete_hv_from_points
from laddergp.dag import identity
from laddergp.fitting import fit_minimax, max_err
from laddergp.plots import save_seed_front
from laddergp.targets import HIGH_ACC_CMIN, TARGETS


def verify_float64() -> None:
    """Fail fast unless the loaded pyoperon module uses native 64-bit doubles."""
    x_chk = np.linspace(0.0, 1.0, 8, dtype=np.float64).reshape(-1, 1)
    vals = np.asarray(op.Dataset(x_chk).Values)
    assert vals.dtype == np.float64 and vals.itemsize == 8, (
        f"Expected native float64 Operon build (-DUSE_SINGLE_PRECISION=OFF), got {vals.dtype}"
    )


def _certify_front_file(item: tuple[str, str]) -> dict:
    folder, jf_str = item
    jf = Path(jf_str)
    d = json.loads(jf.read_text(encoding="utf-8"))
    tgt = d["target"]
    cmin = HIGH_ACC_CMIN.get(tgt, 7)
    cmax = 20 if tgt == "airy" else 16
    raw_hv = float(d.get("hypervolume_high", 0.0))

    passed_pts, failed_costs = [], []
    n_checked = 0
    for fs in (d.get("front_structures") or []):
        c = int(fs["ops"])
        if c > cmax or "core_code" not in fs:
            continue
        n_checked += 1
        res = certify_program(
            tgt,
            fs["core_code"],
            None,
            None,
            dps=60,
            n_iv=48,
            max_boxes=160,
            n_ulp=51,
            rel_tol=0.05,
        )
        if res["iv_pole_free"]:
            passed_pts.append((c, float(fs["error"])))
        else:
            failed_costs.append(c)
    cert_hv = discrete_hv_from_points(passed_pts, cmax, cmin=cmin)
    return {
        "folder": folder,
        "file": jf.name,
        "target": tgt,
        "seed": int(d.get("seed", -1)),
        "raw_hv": round(raw_hv, 4),
        "cert_hv": round(float(cert_hv), 4),
        "n_front_checked": n_checked,
        "n_front_pass": len(passed_pts),
        "n_front_fail": len(failed_costs),
        "failed_costs": failed_costs,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Native float64 PyOperon 0.6.1 equal-budget benchmark")
    ap.add_argument("--targets", nargs="+", default=["exp2", "cos", "erf", "exp2_wide", "tanh"])
    ap.add_argument("--seed0", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--budget", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cmax", type=int, default=16)
    ap.add_argument(
        "--outbase",
        type=str,
        default=str(REPO_ROOT / "figs" / "confirm_200_209" / "sota_external"),
    )
    ap.add_argument("--skip-certify", action="store_true")
    args = ap.parse_args()

    verify_float64()
    outbase = Path(args.outbase)
    ident = identity()

    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(var, "1")

    all_saved: list[tuple[str, str]] = []
    for idx, tgt in enumerate(args.targets, 1):
        tg = TARGETS[tgt]
        cmin_hi = HIGH_ACC_CMIN.get(tgt, 7)
        outdir_raw = outbase / f"{tgt}_pyoperon_f64_raw_{args.budget}s"
        outdir_pol = outbase / f"{tgt}_pyoperon_f64_polish_{args.budget}s"

        x_train = tg.nodes(300).astype(np.float64).reshape(-1, 1)
        y_train = tg.g(x_train.ravel()).astype(np.float64)
        xu = tg.unseen_test(100_001).astype(np.float64)
        yu = tg.g(xu).astype(np.float64)
        allowed = "add,sub,mul,div,constant,variable" + (",sqrt" if tg.allow_sqrt else "")
        unc = np.maximum(np.abs(y_train), 1e-12).tolist() if tg.kind == "rel" else None

        for i in range(args.seeds):
            s = args.seed0 + i
            sf_raw = outdir_raw / "seed_fronts" / f"{tgt}_seed_{s:03d}_front.json"
            sf_pol = outdir_pol / "seed_fronts" / f"{tgt}_seed_{s:03d}_front.json"
            if sf_raw.exists() and sf_pol.exists() and sf_raw.stat().st_size > 200 and sf_pol.stat().st_size > 200:
                d_r = json.loads(sf_raw.read_text(encoding="utf-8"))
                d_p = json.loads(sf_pol.read_text(encoding="utf-8"))
                print(
                    f"[Operon-f64 {idx}/{len(args.targets)} SKIP s{s}] {tgt} "
                    f"raw={d_r['hypervolume_high']:.2f} pol={d_p['hypervolume_high']:.2f}",
                    flush=True,
                )
                all_saved.append((outdir_raw.name, str(sf_raw)))
                all_saved.append((outdir_pol.name, str(sf_pol)))
                continue

            print(
                f"[Operon-f64 {idx}/{len(args.targets)} RUN s{s}] {tgt} ({args.budget}s x {args.workers} threads)",
                flush=True,
            )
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
                n_threads=args.workers,
                max_time=args.budget,
                random_state=s,
            )
            reg.fit(x_train, y_train)
            wall_s = time.perf_counter() - t0

            raw_best, pol_best, by_cost_cands = {}, {}, {}
            for item in reg.pareto_front_:
                expr = reg.get_model_string(item["tree"], precision=17)
                try:
                    prog = expr_to_prog(expr)
                except Exception:
                    continue
                c = prog.cost()
                if c > args.cmax:
                    continue
                th0 = prog.consts()
                eu_raw = max_err(prog, ident, th0, np.zeros((0, 0)), xu, yu, tg.kind)
                if np.isfinite(eu_raw):
                    if c not in raw_best or eu_raw < raw_best[c][0]:
                        raw_best[c] = (eu_raw, prog.copy(), th0.copy(), expr)
                    sig = (
                        tuple((n[1], None if n[1] == "c" else n[2], None if n[1] == "c" else n[3]) for n in prog.nodes),
                        prog.out,
                    )
                    bucket = by_cost_cands.setdefault(c, {})
                    if sig not in bucket or eu_raw < bucket[sig][0]:
                        bucket[sig] = (eu_raw, prog.copy(), th0.copy(), expr)

            for c, sig_map in sorted(by_cost_cands.items()):
                for eu_raw, prog, th0, expr in sorted(sig_map.values(), key=lambda z: z[0])[:5]:
                    free = np.ones(prog.n_consts(), dtype=bool)
                    th_p, _, _ = fit_minimax(
                        prog, ident, 0, tg, th0, np.zeros((0, 0)), free, n_nodes=300, iters=45, lawson=6
                    )
                    eu_pol = max_err(prog, ident, th_p, np.zeros((0, 0)), xu, yu, tg.kind)
                    if np.isfinite(eu_pol) and (c not in pol_best or eu_pol < pol_best[c][0]):
                        pol_best[c] = (eu_pol, prog.copy(), th_p.copy(), expr)
                    if np.isfinite(eu_raw) and (c not in pol_best or eu_raw < pol_best[c][0]):
                        pol_best[c] = (eu_raw, prog.copy(), th0.copy(), expr)

            res_hvs = {}
            for label_run, best_map, outd in (
                ("pyoperon-f64-raw", raw_best, outdir_raw),
                ("pyoperon-f64-polish", pol_best, outdir_pol),
            ):
                archive = [(c, v[0]) for c, v in sorted(best_map.items())]
                front, cur = [], np.inf
                for c, e in archive:
                    if e < cur:
                        front.append((c, e))
                        cur = e
                hv_full = discrete_hv_from_points(archive, args.cmax, cmin=1)
                hv_high = discrete_hv_from_points(archive, args.cmax, cmin=cmin_hi)
                fstructs = []
                for c, e in front:
                    _, prog, th, expr = best_map[c]
                    pc = prog.copy()
                    pc.set_consts(th)
                    fstructs.append(
                        {
                            "ops": int(c),
                            "tree_ops": int(prog_tree_ops(pc)),
                            "n_consts": int(prog_n_consts(pc)),
                            "error": float(e),
                            "core_ops": int(c),
                            "amp_ops": 0,
                            "k": 0,
                            "core_code": pc.to_code("core", "x"),
                            "operon_expr": expr,
                        }
                    )
                save_seed_front(
                    str(outd),
                    tgt,
                    s,
                    front,
                    hv_full,
                    archive,
                    mode=label_run,
                    budget_s=float(args.budget),
                    hv_high=hv_high,
                    cmin_high=cmin_hi,
                    cmax=args.cmax,
                    front_structures=fstructs,
                )
                sf_path = outd / "seed_fronts" / f"{tgt}_seed_{s:03d}_front.json"
                all_saved.append((outd.name, str(sf_path)))
                res_hvs[label_run] = hv_high
            print(
                f"  -> {tgt} s{s} DONE ({wall_s:.1f}s): raw_HV={res_hvs['pyoperon-f64-raw']:.2f} | "
                f"pol_HV={res_hvs['pyoperon-f64-polish']:.2f} | front_cands={len(reg.pareto_front_)}",
                flush=True,
            )

    if not args.skip_certify and all_saved:
        print(f"\n=== Certifying {len(all_saved)} native float64 Operon front JSONs (4 workers) ===", flush=True)
        t_c = time.perf_counter()
        rows = []
        with ProcessPoolExecutor(max_workers=4) as ex:
            for r in ex.map(_certify_front_file, all_saved):
                rows.append(r)
        by_f: dict[str, list[dict]] = {}
        for r in rows:
            by_f.setdefault(r["folder"], []).append(r)
        print(f"\nCertified in {time.perf_counter() - t_c:.1f}s:")
        print(f"{'Folder':<36} | {'N':>2} | {'RawMed':>7} | {'CertMed':>8} | {'Pass/Chk':>8} | Failed")
        print("-" * 92)
        for fld, rs in sorted(by_f.items()):
            rm = statistics.median([x["raw_hv"] for x in rs])
            cm = statistics.median([x["cert_hv"] for x in rs])
            np_s = sum(x["n_front_pass"] for x in rs)
            nc_s = sum(x["n_front_checked"] for x in rs)
            fc = [x["failed_costs"] for x in rs if x["failed_costs"]]
            print(f"{fld:<36} | {len(rs):>2} | {rm:7.2f} | {cm:8.2f} | {np_s:>3}/{nc_s:<4} | {fc[:3]}")
        out_cert = outbase / f"CERTIFIED_HV_OPERON_F64_{args.seed0}_{args.seed0 + args.seeds - 1}.json"
        out_cert.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"\nSaved -> {out_cert}")


if __name__ == "__main__":
    main()
