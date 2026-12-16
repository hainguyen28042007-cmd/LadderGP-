"""Parallel pole-free / Taylor Model interval audit across all saved best_program ASTs and 5-seed dd AST table."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.certify_programs import certify_program

RESULTS_DIR = REPO_ROOT / "results"


def _cert_worker(item):
    folder, fname, idx = item
    jf = RESULTS_DIR / folder / "seed_fronts" / fname
    d = json.loads(jf.read_text(encoding="utf-8"))
    bp = d["best_program"]
    res = certify_program(
        d["target"],
        bp["core_code"],
        bp.get("amp_code"),
        bp.get("betas"),
        theta=bp.get("theta"),
        theta_lo=bp.get("theta_lo"),
        betas_lo=bp.get("betas_lo"),
        dps=60,
        n_iv=48,
        max_boxes=160,
        n_ulp=201,
        rel_tol=0.05,
    )
    res["folder"] = folder
    res["seed"] = int(d["seed"])
    res["hv_high"] = float(d.get("hypervolume_high", d.get("hypervolume", 0.0)))
    res["ops"] = int(bp["ops"])
    res["core_ops"] = int(bp["core_ops"])
    res["amp_ops"] = int(bp["amp_ops"])
    res["k"] = int(bp["k"])
    res["dd_unseen_err"] = float(bp["error"])
    res["core_code"] = bp["core_code"]
    res["amp_code"] = bp.get("amp_code", "")
    return idx, res


def _dd_job(item):
    folder, s, idx = item
    jf = RESULTS_DIR / folder / "seed_fronts" / f"exp2_seed_{s:03d}_front.json"
    d = json.loads(jf.read_text(encoding="utf-8"))
    bp = d["best_program"]
    r = certify_program(
        "exp2", bp["core_code"], bp.get("amp_code"), bp.get("betas"),
        theta=bp.get("theta"), theta_lo=bp.get("theta_lo"), betas_lo=bp.get("betas_lo"),
        dps=60, n_iv=128, max_boxes=450, n_ulp=301, rel_tol=0.02,
    )
    return idx, folder, s, float(d["hypervolume_high"]), bp, r


def tighten_dd_section(out_md: Path):
    """Tighten degree-10 Taylor Model bounds (n_iv=128, max_boxes=450) for the 10 exp2 dd champions."""
    jobs = [(f, s, i) for i, (f, s) in enumerate(
        [(fd, sd) for fd in ("exp2_zk_dd_300s_5s", "exp2_zk_dd_1200s_5s") for sd in range(5)]
    )]

    rows = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=8) as ex:
        for idx, folder, s, hv, bp, r in ex.map(_dd_job, jobs):
            rows[idx] = (folder, s, hv, bp, r)

    sec2 = [
        "## 2. Chi tiết từng seed & 5 AST độc lập của `exp2` `106-bit dd` (`300s K=6` & `1200s K=7`) — Đối chiếu `dd` vs `float64`",
        "",
        "| Chạy / Seed | `HV(7..16)` | `ops` (`|C|,|A|,k`) | Lỗi `dd` mẫu (`dig`) | Lỗi `f64` (`dig`) | Max `ULP(f64)` | `IV` Bound (`dig`, ô) | Core + Amp AST |",
        "|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for folder, s, hv, bp, r in rows:
        c_lines = [ln.strip() for ln in bp["core_code"].splitlines() if ln.strip() and not ln.strip().startswith("def ") and not ln.strip().startswith("c")]
        a_lines = [ln.strip() for ln in bp.get("amp_code", "").splitlines() if ln.strip() and not ln.strip().startswith("def ")]
        c_expr = "; ".join(c_lines).replace("return ", "out=")
        a_expr = "; ".join(a_lines).replace("return ", "amp=")
        dd_d = -math.log10(bp["error"]) if bp["error"] > 0 else 0.0
        iv_s = f"`{r['iv_bound_err']:.3e}` (**`{r['iv_bound_digits']:.2f}`**, `{r['iv_boxes']}`)" if r["iv_pole_free"] else "`POLE/FAIL`"
        sec2.append(
            f"| `{folder}` s`{s}` | `{hv:.2f}` | `{bp['ops']}` (`{bp['core_ops']},{bp['amp_ops']},{bp['k']}`) "
            f"| `{bp['error']:.2e}` (**`{dd_d:.2f}`**) | `{r['f64_unseen_err']:.2e}` (`{r['f64_digits']:.2f}`) "
            f"| `{r['f64_max_ulp']:.2e}` | {iv_s} | `{c_expr}` \\| `{a_expr}` |"
        )
    txt = out_md.read_text(encoding="utf-8")
    marker = "## 2. Chi tiết từng seed"
    head = txt.split(marker)[0].rstrip()
    out_md.write_text(head + "\n\n" + "\n".join(sec2) + "\n", encoding="utf-8")
    print(f"Updated Section 2 with tightened bounds in {out_md}", flush=True)


def audit_step3_section(out_md: Path):
    """Audit poles & interval bounds for Step 3 N=10/held-out runs (60 seeds) and append Section 3."""
    step3_folders = [
        "exp2_zk_dd_1200s_10s",
        "exp2_noamp_dd_1200s_10s",
        "exp2_zk_dd_300s_h10s",
        "exp2_noamp_dd_300s_h10s",
        "exp2_wide_zk_300s_h10s",
        "exp2_wide_noamp_300s_h10s",
    ]
    jobs = []
    for folder in step3_folders:
        for jf in sorted((RESULTS_DIR / folder / "seed_fronts").glob("*_front.json")):
            jobs.append((folder, jf.name, len(jobs)))

    print(f"Auditing {len(jobs)} Step 3 ASTs with 8 workers...", flush=True)
    res_list = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=8) as ex:
        for idx, res in ex.map(_cert_worker, jobs):
            res_list[idx] = res

    by_f = {}
    for r in res_list:
        by_f.setdefault(r["folder"], []).append(r)

    sec3 = [
        "## 3. Kiểm tra cực điểm trên bộ Bước 3 (`1200s N=10` & Held-out `100..109`, `60` ASTs)",
        "",
        "| Bộ thí nghiệm (`folder`) | Target | Số seed | Không cực điểm (`IV`) | `POLE/FAIL` | Cận `IV digits` (Min – Max) | Cận `f64 digits` (Min – Max) | Ghi chú |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    t_all = t_pf = t_fl = 0
    for folder in step3_folders:
        rows = by_f.get(folder, [])
        if not rows:
            continue
        tgt = rows[0]["target"]
        n = len(rows)
        pf = [r for r in rows if r["iv_pole_free"]]
        fails = [r for r in rows if r["iv_pole_free"] is False]
        t_all += n; t_pf += len(pf); t_fl += len(fails)
        iv_rng = f"`{min(r['iv_bound_digits'] for r in pf):.2f} – {max(r['iv_bound_digits'] for r in pf):.2f}`" if pf else "-"
        f64_rng = f"`{min(r['f64_digits'] for r in rows if math.isfinite(r['f64_digits'])):.2f} – {max(r['f64_digits'] for r in rows if math.isfinite(r['f64_digits'])):.2f}`"
        fail_s = ", ".join(f"s{r['seed']}({r['ops']}op)" for r in fails) if fails else "-"
        sec3.append(f"| `{folder}` | `{tgt}` | `{n}` | `{len(pf)}/{n}` | `{len(fails)}/{n}` | {iv_rng} | {f64_rng} | {fail_s} |")

    sec3.append("")
    sec3.append(f"**Tổng hợp Bước 3 (`60` ASTs, trong đó `50` seed mới `5..9` & `100..109`):** **`{t_pf}/{t_all}` (`{100*t_pf/t_all:.1f}%`) không cực điểm**, **`{t_fl}/{t_all}` `POLE/FAIL`**.")

    # Tighten top held-out representatives (exp2 dd h10s best + exp2_wide h10s best)
    rep_jobs = [
        ("exp2_zk_dd_300s_h10s", "exp2_seed_102_front.json"),
        ("exp2_zk_dd_300s_h10s", "exp2_seed_104_front.json"),
        ("exp2_wide_zk_300s_h10s", "exp2_wide_seed_104_front.json"),
        ("exp2_wide_zk_300s_h10s", "exp2_wide_seed_105_front.json"),
    ]
    sec3.extend([
        "",
        "### Cận chứng minh siết chặt (`max_boxes=450`) cho đại diện Held-out `100..109`",
        "",
        "| Run / Seed | `ops` (`|C|,|A|,k`) | Lỗi thực / `dd` (`dig`) | Lỗi `f64` (`dig`) | Max `ULP(f64)` | `IV` Bound (`dig`, ô) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for folder, fname in rep_jobs:
        jf = RESULTS_DIR / folder / "seed_fronts" / fname
        if not jf.exists():
            continue
        d = json.loads(jf.read_text(encoding="utf-8"))
        bp = d["best_program"]
        r = certify_program(
            d["target"], bp["core_code"], bp.get("amp_code"), bp.get("betas"),
            theta=bp.get("theta"), theta_lo=bp.get("theta_lo"), betas_lo=bp.get("betas_lo"),
            dps=60, n_iv=128, max_boxes=450, n_ulp=301, rel_tol=0.02,
        )
        dd_d = -math.log10(bp["error"]) if bp["error"] > 0 else 0.0
        iv_s = f"`{r['iv_bound_err']:.3e}` (**`{r['iv_bound_digits']:.2f}`**, `{r['iv_boxes']}`)" if r["iv_pole_free"] else "`POLE/FAIL`"
        sec3.append(
            f"| `{folder}` s`{d['seed']}` | `{bp['ops']}` (`{bp['core_ops']},{bp['amp_ops']},{bp['k']}`) "
            f"| `{bp['error']:.2e}` (`{dd_d:.2f}`) | `{r['f64_unseen_err']:.2e}` (`{r['f64_digits']:.2f}`) "
            f"| `{r['f64_max_ulp']:.2e}` | {iv_s} |"
        )

    txt = out_md.read_text(encoding="utf-8")
    marker = "## 3. Kiểm tra cực điểm trên bộ Bước 3"
    head = txt.split(marker)[0].rstrip()
    out_md.write_text(head + "\n\n" + "\n".join(sec3) + "\n", encoding="utf-8")
    print(f"Updated Section 3 in {out_md}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dd-only", action="store_true")
    ap.add_argument("--step3-only", action="store_true")
    args = ap.parse_args()
    out_md = RESULTS_DIR / "AUDIT_POLES_AND_DD.md"
    if args.dd_only:
        tighten_dd_section(out_md)
        return
    if args.step3_only:
        audit_step3_section(out_md)
        return
    audit_folders = [
        "exp2_abl_nolawson_300s_10s",
        "exp2_abl_nofp_300s_10s",
        "exp2_abl_norace_300s_10s",
        "exp2_abl_nopullback_300s_10s",
        "cos_abl_nolawson_300s_10s",
        "cos_abl_nofp_300s_10s",
        "cos_abl_norace_300s_10s",
        "cos_abl_nopullback_300s_10s",
        "erf_abl_nolawson_300s_10s",
        "erf_abl_nofp_300s_10s",
        "erf_abl_norace_300s_10s",
        "exp2_wide_abl_nolawson_300s_10s",
        "exp2_wide_abl_nofp_300s_10s",
        "exp2_wide_abl_norace_300s_10s",
        "exp2_wide_abl_nopullback_300s_10s",
        "exp2_zk_dd_300s_5s",
        "exp2_noamp_dd_300s_5s",
        "exp2_zk_dd_1200s_5s",
        "exp2_noamp_dd_1200s_5s",
        "cos_zk_dd_300s_5s",
        "cos_noamp_dd_300s_5s",
        "exp2_an0_cmaes_300s_5s",
        "exp2_pyoperon_polish_300s_5s",
        "cos_an0_cmaes_300s_5s",
        "cos_pyoperon_polish_300s_5s",
        "erf_an0_cmaes_300s_5s",
        "erf_pyoperon_polish_300s_5s",
        "exp2_wide_an0_cmaes_300s_5s",
        "exp2_wide_pyoperon_polish_300s_5s",
    ]

    jobs = []
    for folder in audit_folders:
        sdir = RESULTS_DIR / folder / "seed_fronts"
        if not sdir.exists():
            continue
        for jf in sorted(sdir.glob("*_front.json")):
            d = json.loads(jf.read_text(encoding="utf-8"))
            if d.get("best_program") is not None:
                jobs.append((folder, jf.name, len(jobs)))

    print(f"Auditing {len(jobs)} saved best_program ASTs across {len(audit_folders)} runs with 8 workers...", flush=True)
    results = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=8) as ex:
        for idx, res in ex.map(_cert_worker, jobs):
            results[idx] = res

    by_folder = {}
    for r in results:
        by_folder.setdefault(r["folder"], []).append(r)

    lines = [
        "# Kiểm tra cực điểm & Chứng minh Interval Taylor Model bậc 10 trên toàn bộ `best_program` hiện có",
        "",
        "> **Thiết kế kiểm tra:** Dùng `TaylorModel(DEG=10, dps=60)` trong `mpmath.iv` (`n_iv=48`, `max_boxes=160`) trên toàn bộ `best_program` có lưu mã AST trong `results/` (gồm `150` runs `N=10` ablation `f64`, `30` runs `106-bit dd`, và `40` runs external baselines). Lưu ý các bộ `f64` cũ (`*_zk_300s_10s`, `tanh`, `log1p`, `bessel`, `airy`) từ `v0.1` chưa serialize `best_program`.",
        "",
        "## 1. Tỷ lệ không cực điểm vs `POLE/FAIL` theo từng bộ thí nghiệm",
        "",
        "| Bộ thí nghiệm (`folder`) | Target | Số seed | Không cực điểm (`IV`) | `POLE/FAIL` | Cận `IV digits` (Min – Max) | Cận `f64 digits` (Min – Max) | Ghi chú seed có cực điểm |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]

    tot_all = tot_pf = tot_fail = 0
    by_target = {}
    for folder in audit_folders:
        rows = by_folder.get(folder, [])
        if not rows:
            continue
        tgt = rows[0]["target"]
        n = len(rows)
        pf = [r for r in rows if r["iv_pole_free"]]
        fails = [r for r in rows if r["iv_pole_free"] is False]
        tot_all += n; tot_pf += len(pf); tot_fail += len(fails)
        bt = by_target.setdefault(tgt, [0, 0, 0])
        bt[0] += n; bt[1] += len(pf); bt[2] += len(fails)
        iv_rng = f"`{min(r['iv_bound_digits'] for r in pf):.2f} – {max(r['iv_bound_digits'] for r in pf):.2f}`" if pf else "-"
        f64_rng = f"`{min(r['f64_digits'] for r in rows if math.isfinite(r['f64_digits'])):.2f} – {max(r['f64_digits'] for r in rows if math.isfinite(r['f64_digits'])):.2f}`"
        fail_s = ", ".join(f"s{r['seed']}({r['ops']}op)" for r in fails) if fails else "-"
        lines.append(
            f"| `{folder}` | `{tgt}` | `{n}` | `{len(pf)}/{n}` | `{len(fails)}/{n}` | {iv_rng} | {f64_rng} | {fail_s} |"
        )

    lines.extend([
        "",
        f"**Tổng hợp trên toàn bộ `{tot_all}` đỉnh `best_program` kiểm chứng:** **`{tot_pf}/{tot_all}` (`{100*tot_pf/tot_all:.1f}%`) không cực điểm**, **`{tot_fail}/{tot_all}` (`{100*tot_fail/tot_all:.1f}%`) `POLE/FAIL`**.",
        "",
        "| Target (tổng hợp mọi run có AST) | Tổng mẫu | Không cực điểm (`IV`) | Tỷ lệ `POLE/FAIL` |",
        "|---|---:|---:|---:|",
    ])
    for tgt, (n, pf_c, fl_c) in by_target.items():
        lines.append(f"| **`{tgt}`** | `{n}` | `{pf_c}/{n}` (`{100*pf_c/n:.1f}%`) | `{fl_c}/{n}` (`{100*fl_c/n:.1f}%`) |")

    lines.extend([
        "",
        "## 2. Chi tiết từng seed & 5 AST độc lập của `exp2` `106-bit dd` (`300s K=6` & `1200s K=7`) — Đối chiếu `dd` vs `float64`",
        "",
        "| Chạy / Seed | `HV(7..16)` | `ops` (`|C|,|A|,k`) | Lỗi `dd` mẫu (`dig`) | Lỗi `f64` (`dig`) | Max `ULP(f64)` | `IV` Bound (`dig`) | Core + Amp AST |",
        "|---|---:|---|---:|---:|---:|---:|---|",
    ])
    for folder in ("exp2_zk_dd_300s_5s", "exp2_zk_dd_1200s_5s"):
        for r in sorted(by_folder.get(folder, []), key=lambda x: x["seed"]):
            c_lines = [ln.strip() for ln in r["core_code"].splitlines() if ln.strip() and not ln.strip().startswith("def ") and not ln.strip().startswith("c")]
            a_lines = [ln.strip() for ln in r["amp_code"].splitlines() if ln.strip() and not ln.strip().startswith("def ")]
            c_expr = "; ".join(c_lines).replace("return ", "out=")
            a_expr = "; ".join(a_lines).replace("return ", "amp=")
            iv_s = f"`{r['iv_bound_err']:.2e}` (`{r['iv_bound_digits']:.2f}`)" if r["iv_pole_free"] else "`POLE/FAIL`"
            dd_d = -math.log10(r["dd_unseen_err"]) if r["dd_unseen_err"] > 0 else 0.0
            lines.append(
                f"| `{folder}` s`{r['seed']}` | `{r['hv_high']:.2f}` | `{r['ops']}` (`{r['core_ops']},{r['amp_ops']},{r['k']}`) "
                f"| `{r['dd_unseen_err']:.2e}` (**`{dd_d:.2f}`**) | `{r['f64_unseen_err']:.2e}` (`{r['f64_digits']:.2f}`) "
                f"| `{r['f64_max_ulp']:.2e}` | {iv_s} | `{c_expr}` \\| `{a_expr}` |"
            )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tighten_dd_section(out_md)
    print(f"Saved full pole/interval & 5-AST dd audit to {out_md}", flush=True)


if __name__ == "__main__":
    main()
