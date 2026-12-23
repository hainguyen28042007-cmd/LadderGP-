"""Official AutoNumerics-Zero (ICML 2026, commit 8acf6c8) equal-budget runner.

Runs the unmodified Google DeepMind binary compiled in WSL2 Ubuntu-24.04
(/home/an0/autonumerics_zero/bazel-bin/evolution/projects/graphs/joy/run_worker)
via a pure read-only Python observer (zero edits to autonumerics_zero source),
converts every evolved AN0 graph directly into laddergp.dag.Prog, and scores it
through experiments/eval_harness.py (100k unseen grid, TaylorModel pole audit,
raw L_inf + L_inf minimax polish, dag_ops, tree_ops, n_consts).

Supported native open-source AN0 ground truths:
  - exp2      : exp2_float80 on [0, 1]
  - exp2_wide : exp2_float80 on [0, 8]
  - erf       : erf_float80  on [0, 3]
(cos and tanh are not present in open-source autonumerics_zero 8acf6c8.)

Usage:
  python baseline/run_an0_official.py --targets exp2 --seed0 200 --seeds 1 --budget 30 --workers 2
  python baseline/run_an0_official.py --targets exp2 exp2_wide erf --seed0 200 --seeds 5 --budget 300 --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "proposed"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from experiments.eval_harness import rescore_sr_program
from laddergp.benchmarks import discrete_hv_from_points
from laddergp.dag import Prog
from laddergp.targets import HIGH_ACC_CMIN, TARGETS


AN0_GT_SPEC = {
    "exp2": "exp2_float80 {}",
    "exp2_wide": "exp2_float80 {}",
    "erf": "erf_float80 {}",
}


def build_an0_textproto(target: str, cmax: int = 16, profile: str = "default") -> str:
    tg = TARGETS[target]
    gt_spec = AN0_GT_SPEC[target]
    max_v = max(24, cmax + 8)
    is_tuned = (profile == "tuned")
    var_scale = "Scale8" if is_tuned else "Scale16"
    parent_pop = 32 if is_tuned else 5
    child_pop = 32 if is_tuned else 10
    init_pop = 32 if is_tuned else 10
    elitism = "true" if is_tuned else "false"
    w_ins = 3.0 if is_tuned else 1.0
    w_rem = 1.5 if is_tuned else 2.0
    w_edge = 2.0 if is_tuned else 3.0
    w_vid = 1.5 if is_tuned else 3.0
    ops_list = f"""[
          "Positive{var_scale}NonAnchoredVariableOp",
          "Negative{var_scale}NonAnchoredVariableOp",
          "AddOp",
          "SubOp",
          "MultOp",
          "DivOp"
        ]"""
    return f"""client_manager {{
  elements: {{
    client_spec: {{
      connect_to_server_id: "pop"
      rpc_deadline_secs: 1
      min_delay_secs: 1
      max_delay_secs: 2
      max_retries: 1
    }}
    local_server_spec: {{
      server_id: "pop"
      max_inactive_secs: 5
      monitor_every_secs: 1
      num_threads: 1
      algorithm {{
        nsga2 {{
          stages {{ parent_population_size: {parent_pop} }}
          child_population_size: {child_pop}
          use_elitism: {elitism}
        }}
      }}
    }}
    weight: 1.0
  }}
}}

[brain.evolution.graphs.joy.JoyWorkerSpec.ext] {{
  simple_hasher {{}}
  evaluator {{
    trainers {{
      cma {{
        jax_dataset {{
          general {{
            inputs_min: {tg.lo}
            inputs_max: {tg.hi}
            num_inputs: 512
            inputs_min_inclusive: true
            inputs_max_inclusive: true
            inputs_dtype: FLOAT64
            ground_truth {{ {gt_spec} }}
            measure_ulp: false
            relative_error_epsilon: 0.0
          }}
        }}
        quality_fitness {{ minus_error {{}} }}
        init_scale: 1.0e-1
        population_size: 64
        generations: 2000
        early_stopping {{
          required_fractional_improvement: 1.0e-100
          min_iters: 60
          max_no_improvement_iters_fraction: 0.5
          asymptotic_value: 0.0
          from_above: false
        }}
      }}
    }}
    validator {{
      standard {{
        dataset {{
          fixed {{
            inputs_min: {tg.lo}
            inputs_max: {tg.hi}
            num_inputs: 4001
            inputs_min_inclusive: true
            inputs_max_inclusive: true
            inputs_dtype: FLOAT64
            ground_truth {{ {gt_spec} }}
            measure_ulp: false
            relative_error_epsilon: 0.0
          }}
        }}
        quality_fitness {{ minus_error {{}} }}
      }}
    }}
    cost_estimator {{ num_interactions {{ min_weighted_interactions: 1.0 }} }}
    no_objective_postprocessing {{}}
  }}
  evolver {{
    init_population_size: {init_pop}
    generator {{
      random_generator {{
        required_input_vertex_op_ids: ["ProduceXOp"]
        required_output_vertex_op_ids: ["ConsumeFOp"]
        allowed_op_ids: {ops_list}
        num_vertices: 2
        single_graph: true
        exact_size: true
        max_attempts: 1000000
        connected_only: true
      }}
    }}
    identity_rate: 0.5
    experiment_size: 1000000000000
    report_every_secs: 60
    report_over_last: 10
    verbose: false
  }}
  custom_mutator {{
    retry_until_functional_change_mutator {{
      accumulate_mutations: true
      max_retries: 1000000
      mutator {{
        [brain.evolution.graphs.joy.CustomMutatorSpec.ext] {{
          size_dependent_mutator {{
            rules {{
              condition {{ first_max_size: 3 }}
              mutator {{
                [brain.evolution.graphs.joy.CustomMutatorSpec.ext] {{
                  insert_vertex_mutator {{
                    allowed_op_ids: {ops_list}
                    max_num_vertices: {max_v}
                    random_new_ids: true
                  }}
                }}
              }}
            }}
            rules {{
              condition {{ first_min_size: 3 first_max_size: {max_v} }}
              mutator {{
                random_choice_mutator {{
                  elements {{
                    mutator {{
                      [brain.evolution.graphs.joy.CustomMutatorSpec.ext] {{
                        insert_vertex_mutator {{
                          allowed_op_ids: {ops_list}
                          max_num_vertices: {max_v}
                          random_new_ids: true
                        }}
                      }}
                    }}
                    weight: {w_ins}
                  }}
                  elements {{
                    mutator {{
                      [brain.evolution.graphs.joy.CustomMutatorSpec.ext] {{
                        remove_vertex_mutator {{ min_num_vertices: 2 }}
                      }}
                    }}
                    weight: {w_rem}
                  }}
                  elements {{
                    mutator {{
                      edge_mutator {{ num_edges_to_replace: 1 connected_only: true }}
                    }}
                    weight: {w_edge}
                  }}
                  elements {{
                    mutator {{
                      [brain.evolution.graphs.joy.CustomMutatorSpec.ext] {{
                        vertex_id_mutator {{}}
                      }}
                    }}
                    weight: {w_vid}
                  }}
                }}
              }}
            }}
            rules {{
              condition {{ first_min_size: {max_v} }}
              mutator {{
                random_choice_mutator {{
                  elements {{
                    mutator {{
                      [brain.evolution.graphs.joy.CustomMutatorSpec.ext] {{
                        remove_vertex_mutator {{ min_num_vertices: 2 }}
                      }}
                    }}
                    weight: 1.0
                  }}
                  elements {{
                    mutator {{
                      edge_mutator {{ num_edges_to_replace: 1 connected_only: true }}
                    }}
                    weight: 1.0
                  }}
                  elements {{
                    mutator {{
                      [brain.evolution.graphs.joy.CustomMutatorSpec.ext] {{
                        vertex_id_mutator {{}}
                      }}
                    }}
                    weight: 1.0
                  }}
                }}
              }}
            }}
            fallback_mutator {{ fail_mutator {{}} }}
          }}
        }}
      }}
    }}
  }}
}}
"""


WSL_OBSERVER_PY = r'''import json
import os
import sys
import time

RUNFILES = "/home/an0/autonumerics_zero/bazel-bin/evolution/projects/graphs/joy/run_worker.runfiles"
sys.path.insert(0, os.path.join(RUNFILES, "_main"))
for entry in os.listdir(RUNFILES):
    sp = os.path.join(RUNFILES, entry, "site-packages")
    if os.path.isdir(sp):
        sys.path.insert(0, sp)
    if entry.startswith("abseil-py") or entry.startswith("protobuf"):
        p2 = os.path.join(RUNFILES, entry)
        if os.path.isdir(p2):
            sys.path.insert(0, p2)

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"

import jax
import numpy as np
from evolution.lib.python import experiment_spec_util
from evolution.lib.python import rng as rng_lib
from evolution.projects.graphs import graph_evolver
from evolution.projects.graphs.joy import custom_mutators
from evolution.projects.graphs.joy import evaluator as evaluator_lib
from evolution.projects.graphs.joy import joy_worker_spec_pb2  # noqa
from evolution.projects.graphs.joy import search_space  # noqa
from evolution.projects.graphs.joy import simple_hasher


def serialize_graph(graph, learnable_params):
    verts = {}
    for vid, v in graph.vertices.items():
        op_name = type(v.op).__name__
        cval = None
        if getattr(v.op, "cls_has_learnable_params", False) and learnable_params and vid in learnable_params:
            try:
                out = v.op.execute([], learnable_params[vid], np.float64)
                if isinstance(out, (list, tuple)):
                    out = out[0]
                cval = float(np.asarray(out).reshape(-1)[0])
            except Exception:
                try:
                    cval = float(np.asarray(learnable_params[vid]).reshape(-1)[0])
                except Exception:
                    cval = None
        in_edges = []
        for eid in v.in_edge_ids:
            e = graph.edges[eid]
            in_edges.append({"src": str(e.src_vertex_id), "idx": int(e.dest_vertex_in_index)})
        in_edges.sort(key=lambda d: d["idx"])
        verts[str(vid)] = {
            "op": op_name,
            "inputs": [d["src"] for d in in_edges],
            "const_val": cval,
        }
    in_ids = [vid for vid, d in verts.items() if d["op"] == "ProduceXOp"]
    out_ids = [vid for vid, d in verts.items() if d["op"] == "ConsumeFOp"]
    return {
        "in_ids": in_ids,
        "out_ids": out_ids,
        "vertices": verts,
    }


def main():
    cfg_path = sys.argv[1]
    seed = int(sys.argv[2])
    budget_s = float(sys.argv[3])
    out_path = sys.argv[4]

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg_str = f.read().replace("\r", "")

    spec, pop_spec, _ = experiment_spec_util.unpack_worker_spec(cfg_str)
    jax.config.update("jax_enable_x64", True)

    rng = rng_lib.RNG(seed)
    np_rng = np.random.RandomState(rng.UniformRNGSeed())
    evaluator = evaluator_lib.JoyEvaluator(spec.evaluator, rng.UniformRNGSeed())
    hasher = simple_hasher.SimpleHasher(spec.simple_hasher) if spec.HasField("simple_hasher") else None
    custom_mutator = (
        custom_mutators.build_custom_mutator(
            spec=spec.custom_mutator, rng=np_rng, hasher=hasher, saver=None, op_init_params=None
        )
        if spec.HasField("custom_mutator")
        else None
    )

    t0 = time.perf_counter()
    # Keep best per (op_count_bucket) + all good candidates to bound JSON size
    best_by_ops = {}
    n_evals = 0
    orig_eval = evaluator.evaluate

    class BudgetReached(Exception):
        pass

    def observed_eval(graph, serialized_eval_metadata=None, serialized_eval_transient_metadata=None):
        nonlocal n_evals
        if time.perf_counter() - t0 >= budget_s:
            raise BudgetReached()
        res = orig_eval(graph, serialized_eval_metadata, serialized_eval_transient_metadata)
        n_evals += 1
        fit0 = float(res.fitnesses[0]) if res.fitnesses else float("-inf")
        if np.isfinite(fit0):
            sg = serialize_graph(graph, res.learnable_params)
            n_ops = sum(1 for v in sg["vertices"].values() if v["op"] in ("AddOp", "SubOp", "MultOp", "DivOp"))
            prev = best_by_ops.get(n_ops)
            if prev is None or fit0 > prev["fit0"]:
                best_by_ops[n_ops] = {
                    "t": round(time.perf_counter() - t0, 2),
                    "fit0": fit0,
                    "fitnesses": [float(x) for x in res.fitnesses],
                    "graph": sg,
                }
        return res

    evaluator.evaluate = observed_eval
    evolver = graph_evolver.GraphEvolver(
        spec=spec.evolver,
        population_client_manager_spec=pop_spec,
        worker_id=0,
        evaluator=evaluator,
        hasher=hasher,
        rng_seed=rng.UniformRNGSeed(),
        op_init_params=None,
        custom_mutator=custom_mutator,
    )
    try:
        evolver.evolve()
    except BudgetReached:
        pass

    elapsed = time.perf_counter() - t0
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "seed": seed,
            "elapsed_s": round(elapsed, 2),
            "n_evals": n_evals,
            "best_by_ops": best_by_ops,
        }, f, indent=2)


if __name__ == "__main__":
    main()
'''


OP_MAP = {"AddOp": "+", "SubOp": "-", "MultOp": "*", "DivOp": "/"}


def an0_graph_to_prog(sg: dict[str, Any]) -> Prog | None:
    """Convert serialized AN0 graph dict into laddergp.dag.Prog."""
    verts = sg["vertices"]
    out_ids = sg["out_ids"]
    if not out_ids or out_ids[0] not in verts:
        return None
    out_v = verts[out_ids[0]]
    if not out_v["inputs"]:
        return None
    root_vid = out_v["inputs"][0]

    # Topological post-order DFS from root_vid
    nodes: list[tuple] = []
    memo: dict[str, int] = {}
    visiting: set[str] = set()

    def build(vid: str) -> int | None:
        if vid in memo:
            return memo[vid]
        if vid in visiting or vid not in verts:
            return None
        visiting.add(vid)
        v = verts[vid]
        op = v["op"]
        if op == "ProduceXOp":
            idx = 0
        elif op in OP_MAP:
            if len(v["inputs"]) != 2:
                return None
            a = build(v["inputs"][0])
            b = build(v["inputs"][1])
            if a is None or b is None:
                return None
            idx = len(nodes) + 1
            nodes.append([idx, OP_MAP[op], a, b])
        elif "VariableOp" in op:
            cval = v.get("const_val")
            if cval is None or not np.isfinite(cval):
                return None
            idx = len(nodes) + 1
            nodes.append([idx, "c", float(cval), 0])
        else:
            return None
        visiting.remove(vid)
        memo[vid] = idx
        return idx

    out_idx = build(root_vid)
    if out_idx is None:
        return None
    return Prog(nodes, out_idx)


def run_an0_seed(
    target: str,
    seed: int,
    budget_s: float = 300.0,
    workers: int = 8,
    outdir: Path | None = None,
    profile: str = "default",
) -> dict[str, Any]:
    tg = TARGETS[target]
    cmin = HIGH_ACC_CMIN.get(target, 7)
    cmax = 20 if target == "airy" else 16

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="an0_run_") as tmpdir:
        tmp = Path(tmpdir)
        cfg_file = tmp / "config.textproto"
        obs_file = tmp / "observer.py"
        sh_file = tmp / "launch.sh"

        cfg_file.write_text(build_an0_textproto(target, cmax=cmax, profile=profile), encoding="utf-8", newline="\n")
        obs_file.write_text(WSL_OBSERVER_PY, encoding="utf-8", newline="\n")

        # Convert Windows paths to /mnt/<drive>/...
        def to_wsl(p: Path) -> str:
            s = str(p.resolve())
            drive = s[0].lower()
            rest = s[2:].replace("\\", "/")
            return f"/mnt/{drive}{rest}"

        wsl_tmp = to_wsl(tmp)
        launch_lines = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            "cd /home/an0/autonumerics_zero",
            'PY="$(find bazel-bin/evolution/projects/graphs/joy/run_worker.runfiles -name python3 | head -n 1)"',
            f'mkdir -p /tmp/an0_s{seed}_{target}',
            f'cp "{wsl_tmp}/config.textproto" /tmp/an0_s{seed}_{target}/config.textproto',
            f'cp "{wsl_tmp}/observer.py" /tmp/an0_s{seed}_{target}/observer.py',
            "pids=()",
            f"for w in $(seq 0 {workers - 1}); do",
            f"  wseed=$(( {seed} * 100 + w ))",
            f'  "$PY" /tmp/an0_s{seed}_{target}/observer.py /tmp/an0_s{seed}_{target}/config.textproto "$wseed" {budget_s} "/tmp/an0_s{seed}_{target}/w_${{w}}.json" > "/tmp/an0_s{seed}_{target}/w_${{w}}.log" 2>&1 &',
            "  pids+=($!)",
            "done",
            'for pid in "${pids[@]}"; do wait "$pid" || true; done',
            f'cp /tmp/an0_s{seed}_{target}/w_*.json /tmp/an0_s{seed}_{target}/w_*.log "{wsl_tmp}/" 2>/dev/null || true',
            f'rm -rf /tmp/an0_s{seed}_{target}',
        ]
        sh_file.write_text("\n".join(launch_lines) + "\n", encoding="utf-8", newline="\n")

        wsl_sh = to_wsl(sh_file)
        subprocess.run(
            ["wsl", "-d", "Ubuntu-24.04", "-u", "an0", "--", "bash", wsl_sh],
            check=False,
        )

        # Collect all worker JSONs and score through eval_harness
        total_evals = 0
        raw_by_cost: dict[int, tuple[float, dict]] = {}
        pol_by_cost: dict[int, tuple[float, dict]] = {}

        for wf in sorted(tmp.glob("w_*.json")):
            wdata = json.loads(wf.read_text(encoding="utf-8"))
            total_evals += int(wdata.get("n_evals", 0))
            for _, rec in (wdata.get("best_by_ops") or {}).items():
                prog = an0_graph_to_prog(rec["graph"])
                if prog is None or prog.cost() > cmax:
                    continue
                scored = rescore_sr_program(prog, target, do_polish=True)
                raw = scored["raw"]
                pol = scored["polished"] or raw
                c = int(raw.get("dag_ops", prog.cost()))
                if c > cmax:
                    continue
                if raw.get("pole_free", True) and np.isfinite(raw["error"]):
                    prev = raw_by_cost.get(c)
                    if prev is None or raw["error"] < prev[0]:
                        raw_by_cost[c] = (float(raw["error"]), raw)
                if pol.get("pole_free", True) and np.isfinite(pol["error"]):
                    prev = pol_by_cost.get(c)
                    if prev is None or pol["error"] < prev[0]:
                        pol_by_cost[c] = (float(pol["error"]), pol)

        if total_evals == 0:
            for lf in sorted(tmp.glob("w_*.log")):
                print(f"--- {lf.name} ---\n" + lf.read_text(encoding="utf-8", errors="replace")[-1500:], flush=True)
                break

    elapsed = time.perf_counter() - t0
    raw_hv = discrete_hv_from_points([(c, v[0]) for c, v in raw_by_cost.items()], cmax, cmin=cmin)
    pol_hv = discrete_hv_from_points([(c, v[0]) for c, v in pol_by_cost.items()], cmax, cmin=cmin)

    result = {
        "method": f"an0_official_8acf6c8_{profile}",
        "target": target,
        "seed": seed,
        "budget_s": budget_s,
        "workers": workers,
        "elapsed_s": round(elapsed, 2),
        "total_evals": total_evals,
        "cmin": cmin,
        "cmax": cmax,
        "raw_hv": round(float(raw_hv), 4),
        "polished_hv": round(float(pol_hv), 4),
        "raw_by_cost": {str(c): {"err": v[0], "dig": round(float(-np.log10(max(v[0], 1e-35))), 4), "tree_ops": v[1].get("tree_ops"), "n_consts": v[1].get("n_consts")} for c, v in sorted(raw_by_cost.items())},
        "polished_by_cost": {str(c): {"err": v[0], "dig": round(float(-np.log10(max(v[0], 1e-35))), 4), "tree_ops": v[1].get("tree_ops"), "n_consts": v[1].get("n_consts")} for c, v in sorted(pol_by_cost.items())},
    }
    if outdir is not None:
        outdir.mkdir(parents=True, exist_ok=True)
        out_file = outdir / f"{target}_seed_{seed}.json"
        out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[AN0-official] {target} s{seed}: raw_HV={raw_hv:.2f} | pol_HV={pol_hv:.2f} | evals={total_evals} | time={elapsed:.1f}s", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=["exp2", "exp2_wide", "erf"], choices=list(AN0_GT_SPEC.keys()))
    ap.add_argument("--seed0", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--budget", type=float, default=300.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--profile", choices=["default", "tuned"], default="default")
    ap.add_argument("--outdir", type=str, default=str(REPO_ROOT / "figs" / "confirm_200_209" / "sota_external" / "an0_official"))
    args = ap.parse_args()

    out = Path(args.outdir)
    for t in args.targets:
        for s in range(args.seed0, args.seed0 + args.seeds):
            out_file = out / f"{t}_seed_{s}.json"
            if out_file.exists() and out_file.stat().st_size > 100:
                print(f"[skip] {out_file.name}", flush=True)
                continue
            run_an0_seed(t, s, budget_s=args.budget, workers=args.workers, outdir=out, profile=args.profile)


if __name__ == "__main__":
    main()
