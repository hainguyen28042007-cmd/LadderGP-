"""Summarize LadderGP multi-seed experiments with Holm-Bonferroni correction, Bootstrap 95% CI Cliff's delta, and Pareto tables."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu

from laddergp.benchmarks import discrete_hv_from_points, paper_front
from laddergp.targets import HIGH_ACC_CMIN, TARGETS


DEFAULT_TARGETS = ["exp2", "cos", "erf", "tanh"]
DEFAULT_TG_SPECS = [
    ("exp2", 3, 16),
    ("cos", 3, 16),
    ("tanh", 4, 16),
    ("log1p", 3, 16),
    ("exp2_wide", 3, 16),
]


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


def _cliffs_delta_ci(x, y, n_boot=4000, seed=42):
    """Deterministic percentile Bootstrap 95% CI for Cliff's delta."""
    ax = np.asarray(x, dtype=float)
    ay = np.asarray(y, dtype=float)
    if ax.size == 0 or ay.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx_x = rng.integers(0, ax.size, size=(n_boot, ax.size))
    idx_y = rng.integers(0, ay.size, size=(n_boot, ay.size))
    bx = ax[idx_x][:, :, None]
    by = ay[idx_y][:, None, :]
    deltas = np.sign(bx - by).mean(axis=(1, 2))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(lo), float(hi)


def holm_bonferroni(p_values):
    """Apply step-down Holm-Bonferroni adjustment to a list of p-values (None preserved)."""
    valid = [(i, float(p)) for i, p in enumerate(p_values) if p is not None and np.isfinite(p)]
    m = len(valid)
    adjusted = [None] * len(p_values)
    if m == 0:
        return adjusted
    valid.sort(key=lambda item: item[1])
    running_max = 0.0
    for rank, (idx, p) in enumerate(valid):
        cand = min(1.0, p * (m - rank))
        running_max = max(running_max, cand)
        adjusted[idx] = running_max
    return adjusted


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


def _sig_label(p_holm, delta, win_label="LadderGP-evolved", lose_label="FlatGP (no-amp)"):
    if p_holm is None or not np.isfinite(p_holm):
        return "*Chưa đủ dữ liệu*"
    if p_holm >= 0.05:
        return "ns (p_Holm >= 0.05)"
    winner = win_label if delta > 0 else lose_label
    stars = "***" if p_holm < 0.001 else ("**" if p_holm < 0.01 else "*")
    return f"{winner} ({stars})"


def build_report(results_dir: Path, out_path: Path, targets=None, seeds=10, suffix="300s_10s", cmax=16):
    targets = targets or DEFAULT_TARGETS
    budget_label = suffix.split("_")[0] if "_" in suffix else "300s"
    m_tests = len(targets)

    # First pass: load all records and run raw tests so Holm adjustment covers all targets in table
    records = []
    raw_p_list = []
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
        # Paper HV is meaningful only when Paper prints a multi-point Pareto front (>= 2 points).
        has_multi_paper_front = bool(ref_pts and len(ref_pts) >= 2)
        paper_hv_hi = discrete_hv_from_points(ref_pts, cmax_hi, cmin=cmin) if has_multi_paper_front else None
        paper_hv_full = discrete_hv_from_points(ref_pts, tgt_cmax, cmin=1) if has_multi_paper_front else None

        zk_hi_s = _stats_summary(zk_data["hypervolumes_high"]) if zk_data else None
        na_hi_s = _stats_summary(na_data["hypervolumes_high"]) if na_data else None
        zk_full_s = _stats_summary(zk_data["hypervolumes"]) if zk_data else None
        na_full_s = _stats_summary(na_data["hypervolumes"]) if na_data else None

        p_val, delta, ci_lo, ci_hi = None, None, None, None
        if zk_data and na_data:
            res = mannwhitneyu(zk_data["hypervolumes_high"], na_data["hypervolumes_high"], alternative="two-sided")
            p_val = float(res.pvalue)
            delta = _cliffs_delta(zk_data["hypervolumes_high"], na_data["hypervolumes_high"])
            ci_lo, ci_hi = _cliffs_delta_ci(zk_data["hypervolumes_high"], na_data["hypervolumes_high"])

        raw_p_list.append(p_val)
        records.append({
            "tgt": tgt, "tg": tg, "cmin": cmin, "tgt_cmax": tgt_cmax, "cmax_hi": cmax_hi,
            "zk_data": zk_data, "na_data": na_data,
            "zk_hi_s": zk_hi_s, "na_hi_s": na_hi_s,
            "zk_full_s": zk_full_s, "na_full_s": na_full_s,
            "ref_pts": ref_pts, "has_multi_paper_front": has_multi_paper_front,
            "paper_hv_hi": paper_hv_hi, "paper_hv_full": paper_hv_full,
            "p_val": p_val, "delta": delta, "ci_lo": ci_lo, "ci_hi": ci_hi,
        })

    p_holm_list = holm_bonferroni(raw_p_list)

    lines = [
        f"# Tổng hợp kết quả thực nghiệm LadderGP ({seeds} seeds, budget {budget_label}, workers=8, cmax={cmax})",
        "",
        "> **Quy ước đánh giá & Thuật ngữ:**",
        "> - **`LadderGP-evolved`** (CLI `--mode zero-knowledge`): kiến trúc LadderGP đầy đủ với amplifier tiến hóa $A$ (khác với baseline *zero-knowledge* trong AutoNumerics-Zero).",
        "> - **`FlatGP (no-amp)`** (CLI `--no-amp`): baseline chỉ chạy lõi $C$ ($k=0$, tắt hoàn toàn amplifier).",
        "> - Mọi giá trị `HV` và `digits = -log10(E_U)` đều tính trên tập kiểm tra độc lập `unseen_test(100_001)`. "
        f"Kiểm định dùng **Mann-Whitney U (two-sided)**, hiệu chỉnh đa kiểm định **Holm-Bonferroni** ($m={sum(1 for p in raw_p_list if p is not None)}$), "
        "kèm **Cliff's $\\delta$** và khoảng tin cậy **Bootstrap 95% CI** ($B=4000$, $\\delta > 0 \\Rightarrow$ `LadderGP-evolved` cao hơn).",
        "> - **Paper Ref HV:** Chỉ tính trên các hàm paper công bố Pareto front đa điểm (`exp2`, `cos`, `bessel`). "
        "`erf` và `airy` paper chỉ công bố 1 chương trình duy nhất (`5 ops` và `19 ops`), nên bảng tổng hợp để `-` cho Paper HV để tránh kéo dài 1 điểm qua cả cửa sổ.",
        "",
        "## 1. Bảng tổng hợp HV(cmin..cmax) & Kiểm định Holm-Bonferroni",
        "",
        "| Target | Sai số | Cửa sổ | `LadderGP-evolved` Median (IQR) | `FlatGP (no-amp)` Median (IQR) | Paper HV* | `p_raw` | `p_Holm` | Cliff's $\\delta$ [95% CI] | Kết luận ($\\alpha=0.05$, Holm) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    detail_sections = []
    for rec, p_holm in zip(records, p_holm_list):
        tgt = rec["tgt"]
        tg = rec["tg"]
        cmin, cmax_hi, tgt_cmax = rec["cmin"], rec["cmax_hi"], rec["tgt_cmax"]
        zk_hi_s, na_hi_s = rec["zk_hi_s"], rec["na_hi_s"]
        zk_full_s, na_full_s = rec["zk_full_s"], rec["na_full_s"]
        zk_data, na_data = rec["zk_data"], rec["na_data"]
        ref_pts = rec["ref_pts"]

        zk_cell = f"**{zk_hi_s['median']:.2f}** ({zk_hi_s['q25']:.2f}–{zk_hi_s['q75']:.2f})" if zk_hi_s else "*Chưa có*"
        na_cell = f"**{na_hi_s['median']:.2f}** ({na_hi_s['q25']:.2f}–{na_hi_s['q75']:.2f})" if na_hi_s else "*Chưa có*"
        paper_cell = _fmt_num(rec["paper_hv_hi"]) if rec["has_multi_paper_front"] else "-"
        delta_cell = f"{rec['delta']:+.3f} [{rec['ci_lo']:+.2f}, {rec['ci_hi']:+.2f}]" if rec["delta"] is not None else "-"
        sig_cell = _sig_label(p_holm, rec["delta"])

        lines.append(
            f"| `{tgt}` | `{tg.kind}` | `{cmin}..{cmax_hi}` | {zk_cell} | {na_cell} | "
            f"{paper_cell} | {_fmt_p(rec['p_val'])} | {_fmt_p(p_holm)} | {delta_cell} | {sig_cell} |"
        )

        sec = [f"### Target `{tgt}` (`{tg.kind}` error, cửa sổ `{cmin}..{cmax_hi}`)", ""]
        if zk_hi_s or na_hi_s:
            sec.extend([
                "#### Thống kê đầy đủ qua các seed",
                "",
                "| Chế độ | `N` | `HV(cmin..cmax)` Median | IQR (Q25–Q75) | Mean ± SD | Min–Max | `HV(1..cmax)` Median |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ])
            if zk_hi_s:
                sec.append(
                    f"| `LadderGP-evolved` | {zk_hi_s['n']} | **{zk_hi_s['median']:.2f}** | "
                    f"{zk_hi_s['q25']:.2f}–{zk_hi_s['q75']:.2f} | {zk_hi_s['mean']:.2f} ± {zk_hi_s['sd']:.2f} | "
                    f"{zk_hi_s['min']:.2f}–{zk_hi_s['max']:.2f} | {zk_full_s['median']:.2f} |"
                )
            if na_hi_s:
                sec.append(
                    f"| `FlatGP (no-amp)` | {na_hi_s['n']} | **{na_hi_s['median']:.2f}** | "
                    f"{na_hi_s['q25']:.2f}–{na_hi_s['q75']:.2f} | {na_hi_s['mean']:.2f} ± {na_hi_s['sd']:.2f} | "
                    f"{na_hi_s['min']:.2f}–{na_hi_s['max']:.2f} | {na_full_s['median']:.2f} |"
                )
            if rec["has_multi_paper_front"]:
                sec.append(f"| `Paper (ref, multi-point)` | - | {rec['paper_hv_hi']:.2f} | - | - | - | {rec['paper_hv_full']:.2f}* |")
            elif ref_pts:
                c0, e0 = ref_pts[0]
                d0 = -math.log10(e0) if e0 > 0 else 0.0
                sec.append(f"| `Paper (single point @ {c0} ops)` | - | `- (1 điểm: {d0:.2f} digits)` | - | - | - | - |")
            sec.append("")

            sec.extend([
                "#### Chi tiết `HV(cmin..cmax)` từng seed",
                "",
                "| Seed | `LadderGP-evolved` | `FlatGP (no-amp)` | Chênh lệch (`evolved - no-amp`) |",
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

            zk_front = dict(zk_data["front"]) if zk_data else {}
            na_front = dict(na_data["front"]) if na_data else {}
            ref_by_cost = dict(ref_pts) if ref_pts else {}
            all_costs = sorted(set(zk_front) | set(na_front) | {c for c in ref_by_cost if c <= tgt_cmax})
            sec.extend([
                f"#### Combined Pareto Front gộp {seeds} seeds (`digits = -log10(E_U)` trên 100k mẫu; Paper là cận proof/Appendix D)",
                "",
                "| Ops | `LadderGP-evolved` Err (`digits`) | `FlatGP (no-amp)` Err (`digits`) | Paper Ref Err (`digits`) | `evolved - no-amp` (digits) |",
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
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved summary report to {out_path}")


def build_tg_report(results_dir: Path, out_path: Path, specs=None):
    specs = specs or DEFAULT_TG_SPECS
    rows = []
    raw_p_matched = []
    for tgt, la, cmax in specs:
        tg_file = results_dir / f"{tgt}_tg_300s_5s" / "combined" / f"{tgt}_5seeds_front.json"
        zk_file = results_dir / f"{tgt}_zk_300s_10s" / "combined" / f"{tgt}_10seeds_front.json"
        na_file = results_dir / f"{tgt}_noamp_300s_10s" / "combined" / f"{tgt}_10seeds_front.json"

        tg_vals = json.loads(tg_file.read_text(encoding="utf-8"))["hypervolumes_high"] if tg_file.exists() else None
        zk_vals_all = json.loads(zk_file.read_text(encoding="utf-8"))["hypervolumes_high"] if zk_file.exists() else None
        na_vals_all = json.loads(na_file.read_text(encoding="utf-8"))["hypervolumes_high"] if na_file.exists() else None

        n_tg = len(tg_vals) if tg_vals else 0
        zk_matched = zk_vals_all[:n_tg] if (zk_vals_all and n_tg > 0) else None
        na_matched = na_vals_all[:n_tg] if (na_vals_all and n_tg > 0) else None

        p_match, delta_match, ci_lo, ci_hi = None, None, None, None
        if tg_vals and zk_matched:
            p_match = float(mannwhitneyu(tg_vals, zk_matched, alternative="two-sided").pvalue)
            delta_match = _cliffs_delta(tg_vals, zk_matched)
            ci_lo, ci_hi = _cliffs_delta_ci(tg_vals, zk_matched)
        raw_p_matched.append(p_match)
        rows.append({
            "tgt": tgt, "la": la, "cmax": cmax,
            "tg_vals": tg_vals, "zk_matched": zk_matched, "na_matched": na_matched,
            "zk_vals_all": zk_vals_all, "na_vals_all": na_vals_all,
            "p_match": p_match, "delta_match": delta_match, "ci_lo": ci_lo, "ci_hi": ci_hi,
        })

    p_holm_list = holm_bonferroni(raw_p_matched)
    lines = [
        "# Tổng hợp Ablation `LadderGP-seeded` (`--mode theory-guided`, 5 seeds, budget 300s, workers=8)",
        "",
        "> **So sánh ghép cặp công bằng (`N=5 vs N=5`, seeds `0..4`):** Mọi kiểm định `Mann-Whitney U` và `Cliff's delta` dưới đây đều đối chiếu trực tiếp "
        "`LadderGP-seeded` (`seeds 0..4`) với đúng 5 seed đầu (`seeds 0..4`) của `LadderGP-evolved`, hiệu chỉnh **Holm-Bonferroni** ($m=5$). "
        "Với `N=5 vs N=5`, giá trị $p$ nhỏ nhất có thể của Mann-Whitney U hai phía là `0.0079` (`U=0` hoặc `U=25`), nên kết quả chỉ mang tính **gợi ý xu hướng** chứ chưa đủ lực thống kê để khẳng định rào cản.",
        "",
        "| Target | Cửa sổ | `LadderGP-seeded` (N=5) | `LadderGP-evolved` (N=5, seeds 0..4) | `FlatGP (no-amp)` (N=5, seeds 0..4) | `p_raw` (seeded vs evolved) | `p_Holm` | Cliff's $\\delta$ [95% CI] | `evolved` (N=10 ref) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r, p_holm in zip(rows, p_holm_list):
        tg_s = _stats_summary(r["tg_vals"]) if r["tg_vals"] else None
        zkm_s = _stats_summary(r["zk_matched"]) if r["zk_matched"] else None
        nam_s = _stats_summary(r["na_matched"]) if r["na_matched"] else None
        zka_s = _stats_summary(r["zk_vals_all"]) if r["zk_vals_all"] else None
        tg_cell = f"**{tg_s['median']:.2f}** ({tg_s['q25']:.2f}–{tg_s['q75']:.2f})" if tg_s else "*Chưa có*"
        zkm_cell = f"**{zkm_s['median']:.2f}** ({zkm_s['q25']:.2f}–{zkm_s['q75']:.2f})" if zkm_s else "-"
        nam_cell = f"**{nam_s['median']:.2f}** ({nam_s['q25']:.2f}–{nam_s['q75']:.2f})" if nam_s else "-"
        zka_cell = f"{zka_s['median']:.2f} ({zka_s['q25']:.2f}–{zka_s['q75']:.2f})" if zka_s else "-"
        delta_cell = f"{r['delta_match']:+.3f} [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]" if r["delta_match"] is not None else "-"
        lines.append(
            f"| `{r['tgt']}` (`LA={r['la']}`) | `7..{r['cmax']}` | {tg_cell} | {zkm_cell} | {nam_cell} | "
            f"{_fmt_p(r['p_match'])} | {_fmt_p(p_holm)} | {delta_cell} | {zka_cell} |"
        )
    tanh_p_holm = next((_fmt_p(ph) for r, ph in zip(rows, p_holm_list) if r["tgt"] == "tanh"), "-")
    lines.extend([
        "",
        f"> **Ghi chú:** Trên `tanh`, mặc dù `LadderGP-seeded` (`LA=4`) nhỉnh hơn `LadderGP-evolved` (`83.99` so với `76.60`, `p_raw=0.2222`, `p_Holm={tanh_p_holm}` ở `N=5`), mức này vẫn thấp hơn `FlatGP (no-amp)` (`89.38` ở `N=5` hoặc `87.50` ở `N=10`). Do đó giả thuyết rào cản cấu trúc `|A| >= 4` hiện chỉ ở mức **giả thuyết gợi ý**, cần kiểm chứng thêm với `N=10` hoặc thêm seed.",
    ])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved matched-N tg summary report to {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out", default="results/SUMMARY_10SEEDS_600S.md")
    ap.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--suffix", default="300s_10s")
    ap.add_argument("--cmax", type=int, default=16)
    ap.add_argument("--tg-out", default=None, help="If set, also write matched N=5 LadderGP-seeded summary.")
    a = ap.parse_args()
    build_report(Path(a.results_dir), Path(a.out), a.targets, a.seeds, a.suffix, a.cmax)
    if a.tg_out:
        build_tg_report(Path(a.results_dir), Path(a.tg_out))


if __name__ == "__main__":
    main()
