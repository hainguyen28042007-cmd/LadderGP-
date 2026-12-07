"""Summarize 10-seed 600s LadderGP experiments with median, IQR, Mann-Whitney U, and Pareto tables."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu

from laddergp.benchmarks import discrete_hv_from_points, paper_front
from laddergp.targets import HIGH_ACC_CMIN, TARGETS


DEFAULT_TARGETS = ["exp2", "cos", "erf", "tanh"]


def _fmt_num(x, digits=2):
    if x is None or not np.isfinite(x):
        return "-"
    return f"{x:.{digits}f}"


def _fmt_p(p):
    if p is None or not np.isfinite(p):
        return "-"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _cliffs_delta(x, y):
    """Compute Cliff's delta in [-1, 1]; >0 means x tends to be larger than y."""
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return float("nan")
    wins = sum(1 if xi > yi else (-1 if xi < yi else 0) for xi in x for yi in y)
    return wins / (nx * ny)


def _stats_summary(vals):
    arr = np.asarray(vals, dtype=float)
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "n": int(arr.size),
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _load_combined(folder: Path, target: str, seeds: int):
    path = folder / "combined" / f"{target}_{seeds}seeds_front.json"
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _sig_label(p, delta):
    if p is None or not np.isfinite(p) or p >= 0.05:
        return "ns (p >= 0.05)"
    winner = "zk > no-amp" if delta > 0 else "no-amp > zk"
    stars = "***" if p < 0.001 else ("**" if p < 0.01 else "*")
    return f"{winner} ({stars})"


def build_report(results_dir: Path, out_path: Path, targets=None, seeds=10, suffix="600s_10s", cmax=16):
    targets = targets or DEFAULT_TARGETS
    budget_label = suffix.split("_")[0] if "_" in suffix else "600s"
    lines = [
        f"# Tổng hợp kết quả thực nghiệm LadderGP ({seeds} seeds, budget {budget_label}, workers=8, cmax={cmax})",
        "",
        "> **Quy ước đánh giá:** Mọi giá trị `HV` và `digits = -log10(E_U)` đều được tính trên tập kiểm tra độc lập `unseen_test(100_001)` (`100,001` điểm). "
        "Kiểm định thống kê dùng **Mann-Whitney U test (two-sided)** trên tập `HV(cmin..cmax)` qua các seed, kèm **Cliff's delta** ($\\delta > 0$ nghĩa là `zero-knowledge` có xu hướng cao hơn `--no-amp`).",
        "",
        "## 1. Bảng tổng hợp HV(cmin..cmax) & Kiểm định Mann-Whitney U",
        "",
        "| Target | Loại sai số | Cửa sổ `cmin..cmax` | `zero-knowledge` Median (IQR) | `--no-amp` Median (IQR) | Paper Ref HV | Mann-Whitney U `p` (2-sided) | Cliff's $\\delta$ | Kết luận ($\\alpha=0.05$) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]

    detail_sections = []

    for tgt in targets:
        tg = TARGETS[tgt]
        cmin = HIGH_ACC_CMIN.get(tgt, 7)
        zk_dir = results_dir / f"{tgt}_zk_{suffix}"
        na_dir = results_dir / f"{tgt}_noamp_{suffix}"
        zk_data = _load_combined(zk_dir, tgt, seeds)
        na_data = _load_combined(na_dir, tgt, seeds)
        default_tgt_cmax = 20 if tgt == "airy" else cmax
        tgt_cmax = int((zk_data or na_data or {}).get("cmax", default_tgt_cmax))
        cmax_hi = max(tgt_cmax, cmin)

        ref_pts = paper_front(tgt, n_test=100_001, unseen=True)
        paper_hv_hi = discrete_hv_from_points(ref_pts, cmax_hi, cmin=cmin) if ref_pts else None
        paper_hv_full = discrete_hv_from_points(ref_pts, tgt_cmax, cmin=1) if ref_pts else None

        zk_hi_s = _stats_summary(zk_data["hypervolumes_high"]) if zk_data else None
        na_hi_s = _stats_summary(na_data["hypervolumes_high"]) if na_data else None
        zk_full_s = _stats_summary(zk_data["hypervolumes"]) if zk_data else None
        na_full_s = _stats_summary(na_data["hypervolumes"]) if na_data else None

        p_val, delta = None, None
        if zk_data and na_data:
            res = mannwhitneyu(zk_data["hypervolumes_high"], na_data["hypervolumes_high"], alternative="two-sided")
            p_val = float(res.pvalue)
            delta = _cliffs_delta(zk_data["hypervolumes_high"], na_data["hypervolumes_high"])

        zk_cell = f"**{zk_hi_s['median']:.2f}** ({zk_hi_s['q25']:.2f}–{zk_hi_s['q75']:.2f})" if zk_hi_s else "*Chưa có*"
        na_cell = f"**{na_hi_s['median']:.2f}** ({na_hi_s['q25']:.2f}–{na_hi_s['q75']:.2f})" if na_hi_s else "*Chưa có*"
        sig_cell = _sig_label(p_val, delta) if p_val is not None else "*Chờ đủ 2 chế độ*"

        lines.append(
            f"| `{tgt}` | `{tg.kind}` | `{cmin}..{cmax_hi}` | {zk_cell} | {na_cell} | "
            f"{_fmt_num(paper_hv_hi)} | {_fmt_p(p_val)} | {_fmt_num(delta, 3)} | {sig_cell} |"
        )

        # Build per-target detailed section
        sec = [f"### Target `{tgt}` (`{tg.kind}` error, cửa sổ chuẩn `{cmin}..{cmax_hi}`)", ""]
        if zk_hi_s or na_hi_s:
            sec.extend([
                "#### Thống kê đầy đủ qua các seed",
                "",
                "| Chế độ | `N` | `HV(cmin..cmax)` Median | IQR (Q25–Q75) | Mean ± SD | Min–Max | `HV(1..cmax)` Median |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ])
            if zk_hi_s:
                sec.append(
                    f"| `zero-knowledge` | {zk_hi_s['n']} | **{zk_hi_s['median']:.2f}** | "
                    f"{zk_hi_s['q25']:.2f}–{zk_hi_s['q75']:.2f} | {zk_hi_s['mean']:.2f} ± {zk_hi_s['sd']:.2f} | "
                    f"{zk_hi_s['min']:.2f}–{zk_hi_s['max']:.2f} | {zk_full_s['median']:.2f} |"
                )
            if na_hi_s:
                sec.append(
                    f"| `--no-amp` | {na_hi_s['n']} | **{na_hi_s['median']:.2f}** | "
                    f"{na_hi_s['q25']:.2f}–{na_hi_s['q75']:.2f} | {na_hi_s['mean']:.2f} ± {na_hi_s['sd']:.2f} | "
                    f"{na_hi_s['min']:.2f}–{na_hi_s['max']:.2f} | {na_full_s['median']:.2f} |"
                )
            if paper_hv_hi is not None:
                sec.append(f"| `Paper (ref)` | - | {paper_hv_hi:.2f} | - | - | - | {paper_hv_full:.2f}* |")
            sec.append("")

            # Per-seed breakdown
            sec.extend([
                "#### Chi tiết `HV(cmin..cmax)` từng seed",
                "",
                "| Seed | `zero-knowledge` | `--no-amp` | Chênh lệch (`zk - no-amp`) |",
                "|---:|---:|---:|---:|",
            ])
            n_rows = max(len(zk_data["hypervolumes_high"]) if zk_data else 0,
                         len(na_data["hypervolumes_high"]) if na_data else 0)
            for idx in range(n_rows):
                zv = zk_data["hypervolumes_high"][idx] if (zk_data and idx < len(zk_data["hypervolumes_high"])) else None
                nv = na_data["hypervolumes_high"][idx] if (na_data and idx < len(na_data["hypervolumes_high"])) else None
                diff = (zv - nv) if (zv is not None and nv is not None) else None
                diff_s = f"{diff:+.2f}" if diff is not None else "-"
                sec.append(f"| {idx} | {_fmt_num(zv)} | {_fmt_num(nv)} | {diff_s} |")
            sec.append("")

            # Combined Pareto front comparison
            zk_front = dict(zk_data["front"]) if zk_data else {}
            na_front = dict(na_data["front"]) if na_data else {}
            ref_by_cost = dict(ref_pts) if ref_pts else {}
            all_costs = sorted(set(zk_front) | set(na_front) | {c for c in ref_by_cost if c <= tgt_cmax})
            sec.extend([
                f"#### Combined Pareto Front gộp {seeds} seeds (độ chính xác `digits = -log10(E_U)`)",
                "",
                "| Ops | `zk` Err (`digits`) | `--no-amp` Err (`digits`) | Paper Err (`digits`) | `zk - no-amp` (digits) |",
                "|---:|---:|---:|---:|---:|",
            ])
            for c in all_costs:
                ze = zk_front.get(c)
                ne = na_front.get(c)
                pe = ref_by_cost.get(c)
                zd = -math.log10(ze) if (ze is not None and ze > 0) else None
                nd = -math.log10(ne) if (ne is not None and ne > 0) else None
                pd = -math.log10(pe) if (pe is not None and pe > 0) else None
                z_str = f"{ze:.2e} ({zd:.2f})" if ze is not None else "-"
                n_str = f"{ne:.2e} ({nd:.2f})" if ne is not None else "-"
                p_str = f"{pe:.2e} ({pd:.2f})" if pe is not None else "-"
                delta_d = f"{(zd - nd):+.2f}" if (zd is not None and nd is not None) else "-"
                sec.append(f"| {c} | {z_str} | {n_str} | {p_str} | {delta_d} |")
            sec.append("")
        else:
            sec.extend(["*Chưa có dữ liệu chạy cho target này.*", ""])

        detail_sections.extend(sec)

    lines.extend([
        "",
        "## 2. Chi tiết từng Target",
        "",
        *detail_sections,
    ])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved summary report to {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out", default="results/SUMMARY_10SEEDS_600S.md")
    ap.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--suffix", default="600s_10s")
    ap.add_argument("--cmax", type=int, default=16)
    a = ap.parse_args()
    build_report(Path(a.results_dir), Path(a.out), a.targets, a.seeds, a.suffix, a.cmax)


if __name__ == "__main__":
    main()
