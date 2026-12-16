"""Evaluate all human-crafted baselines under LadderGP's exact protocol and compare against GP/Paper."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

from laddergp.benchmarks import discrete_hv_from_points, paper_front
from laddergp.targets import HIGH_ACC_CMIN, TARGETS
from .human_crafted import build_all_human_baselines

ALL9_TARGETS = ["exp2", "cos", "erf", "tanh", "log1p", "bessel", "airy", "exp2_wide", "cos_wide"]
FAMILIES = ["poly_minimax", "pade", "rational_minimax", "continued_fraction", "ss_pade", "ss_minimax"]
FAMILY_LABELS = {
    "poly_minimax": "Poly Minimax",
    "pade": "Padé [L/M]",
    "rational_minimax": "Rational Minimax",
    "continued_fraction": "Continued Fraction",
    "ss_pade": "Scaling+Squaring (Padé)",
    "ss_minimax": "Scaling+Squaring (Minimax)",
}


def _load_gp_stats(results_dir: Path, tgt: str, mode_tag: str, seeds: int = 10):
    p = results_dir / f"{tgt}_{mode_tag}_300s_{seeds}s" / "combined" / f"{tgt}_{seeds}seeds_front.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    med_hi = float(np.median(d["hypervolumes_high"])) if d.get("hypervolumes_high") else None
    front = [(int(c), float(e)) for c, e in d["front"]]
    cmin = HIGH_ACC_CMIN.get(tgt, 7)
    cmax = int(d.get("cmax", 20 if tgt == "airy" else 16))
    comb_hi = discrete_hv_from_points(front, max(cmax, cmin), cmin=cmin)
    return {"median_hi": med_hi, "combined_hi": comb_hi, "front": front}


def _save_target_plot(out_png: Path, tgt: str, fam_rows: dict, gp_zk, gp_na, paper_pts, cmax: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7.6, 4.8))
    colors = {
        "poly_minimax": "#64748b",
        "pade": "#f59e0b",
        "rational_minimax": "#8b5cf6",
        "continued_fraction": "#06b6d4",
        "ss_pade": "#ec4899",
        "ss_minimax": "#10b981",
    }
    markers = {
        "poly_minimax": "s",
        "pade": "^",
        "rational_minimax": "D",
        "continued_fraction": "v",
        "ss_pade": "<",
        "ss_minimax": "P",
    }

    for fam in FAMILIES:
        pts = fam_rows.get(fam, [])
        if not pts:
            continue
        # Lower envelope (best accuracy seen up to ops)
        xs, ys = [], []
        best_e = float("inf")
        for r in sorted(pts, key=lambda x: x["cost"]):
            if r["cost"] <= cmax and r["error"] < best_e:
                best_e = r["error"]
                xs.append(r["cost"])
                ys.append(-math.log10(best_e) if best_e > 0 else 16.0)
        if xs:
            lbl = FAMILY_LABELS[fam]
            if any(r["uses_sqrt"] for r in pts) and not TARGETS[tgt].allow_sqrt:
                lbl += " [uses sqrt]"
            plt.plot(xs, ys, marker=markers[fam], markersize=4.5, linewidth=1.4,
                     color=colors[fam], label=lbl, alpha=0.88)

    if gp_zk:
        xs = [c for c, _ in gp_zk["front"] if c <= cmax]
        ys = [-math.log10(e) for c, e in gp_zk["front"] if c <= cmax and e > 0]
        plt.plot(xs, ys, "o-", linewidth=2.0, markersize=5, color="#dc2626", label="LadderGP-evolved (10s union)")
    if gp_na:
        xs = [c for c, _ in gp_na["front"] if c <= cmax]
        ys = [-math.log10(e) for c, e in gp_na["front"] if c <= cmax and e > 0]
        plt.plot(xs, ys, "x--", linewidth=1.7, markersize=5, color="#1d4ed8", label="FlatGP no-amp (10s union)")
    if paper_pts:
        xs = [c for c, _ in paper_pts if c <= cmax]
        ys = [-math.log10(e) for c, e in paper_pts if c <= cmax and e > 0]
        plt.plot(xs, ys, "k^:", linewidth=1.5, markersize=5.5, label="AutoNumerics-Zero (published)")

    plt.title(f"{tgt}: Human-Crafted Baselines vs LadderGP & FlatGP (unseen 100k U)")
    plt.xlabel("number of operations")
    plt.ylabel(f"accuracy (-log10 max {TARGETS[tgt].kind} error)")
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend(fontsize=7.3, loc="best", ncol=2)
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=ALL9_TARGETS)
    ap.add_argument("--methods", nargs="+", default=None)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out-dir", default="results/baselines")
    a = ap.parse_args()

    res_dir = Path(a.results_dir)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_lines = [
        "# Tổng hợp Baseline Người Làm (*Human-Crafted Numerical Baselines*)",
        "",
        "> **Quy ước công bằng tuyệt đối:** Mọi baseline người làm đều được dựng thành DAG `laddergp.dag.Prog` tường minh "
        "(`{+, -, *, /, sqrt}`), đếm đúng số phép toán nguyên `prog.cost()`, và đánh giá trong `float64` trên đúng lưới kiểm tra "
        "`unseen_test(100_001)` (`100,001` điểm) như LadderGP. Riêng `HV` của `LadderGP-evolved` và `FlatGP` hiển thị cả "
        "**Median (10 seeds)** lẫn **Combined Front (gộp 10 seeds)** để so sánh ngang hàng với phương pháp tất định.",
        "",
        "## 1. Bảng tổng hợp `HV(cmin..cmax)` trên 9 hàm mục tiêu",
        "",
        "| Target (cửa sổ) | Poly Minimax | Padé `[L/M]` | Rational Minimax | Continued Frac | S&S (Padé) | S&S (Minimax) | `LadderGP-evolved` Med / Union | `FlatGP (no-amp)` Med / Union | Paper HV* |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    all_json = {}
    detail_lines = []

    for tgt in a.targets:
        tg = TARGETS[tgt]
        cmax = 20 if tgt == "airy" else 16
        cmin = HIGH_ACC_CMIN.get(tgt, 7)
        cmax_hi = max(cmax, cmin)

        rows = build_all_human_baselines(tgt, cmax=cmax, methods=a.methods)
        by_fam = {fam: [] for fam in FAMILIES}
        for r in rows:
            by_fam[r["family"]].append(r)

        gp_zk = _load_gp_stats(res_dir, tgt, "zk", 10)
        gp_na = _load_gp_stats(res_dir, tgt, "noamp", 10)
        paper_pts = paper_front(tgt, n_test=100_001, unseen=True)
        paper_hv_hi = discrete_hv_from_points(paper_pts, cmax_hi, cmin=cmin) if (paper_pts and len(paper_pts) >= 2) else None

        fam_hvs = {}
        fam_cells = []
        for fam in FAMILIES:
            pts = [(r["cost"], r["error"]) for r in by_fam[fam]]
            if not pts:
                fam_hvs[fam] = None
                fam_cells.append("-")
                continue
            hv_hi = discrete_hv_from_points(pts, cmax_hi, cmin=cmin)
            uses_extra_sqrt = any(r["uses_sqrt"] for r in by_fam[fam]) and not tg.allow_sqrt
            fam_hvs[fam] = hv_hi
            tag = "†" if uses_extra_sqrt else ""
            fam_cells.append(f"{hv_hi:.2f}{tag}")

        zk_cell = f"{gp_zk['median_hi']:.2f} / {gp_zk['combined_hi']:.2f}" if gp_zk else "-"
        na_cell = f"{gp_na['median_hi']:.2f} / {gp_na['combined_hi']:.2f}" if gp_na else "-"
        pap_cell = f"{paper_hv_hi:.2f}" if paper_hv_hi is not None else "-"

        summary_lines.append(
            f"| `{tgt}` (`{cmin}..{cmax_hi}`) | " + " | ".join(fam_cells) + f" | {zk_cell} | {na_cell} | {pap_cell} |"
        )

        # Save plot
        _save_target_plot(out_dir / "plots" / f"{tgt}_baselines.png", tgt, by_fam, gp_zk, gp_na, paper_pts, cmax_hi)

        # Per-target summary & best points per family
        detail_lines.extend([
            f"### Target `{tgt}` (`{tg.kind}` error, miền `{'(' if tg.open_left else '['}{tg.lo:.4g}, {tg.hi:.4g}]`, cửa sổ `{cmin}..{cmax_hi}`)",
            "",
            "| Phương pháp | `HV(cmin..cmax)` | `HV(1..cmax)` | Điểm chính xác nhất (`ops`, `err`, `digits`) | Cấu trúc tiêu biểu |",
            "|---|---:|---:|---|---|",
        ])
        for fam in FAMILIES:
            frows = by_fam[fam]
            if not frows:
                detail_lines.append(f"| {FAMILY_LABELS[fam]} | - | - | *Không áp dụng* | - |")
                continue
            pts = [(r["cost"], r["error"]) for r in frows]
            hv_hi = discrete_hv_from_points(pts, cmax_hi, cmin=cmin)
            hv_full = discrete_hv_from_points(pts, cmax, cmin=1)
            best_r = min(frows, key=lambda r: (r["error"], r["cost"]))
            sqrt_note = " *(dùng `sqrt`)*" if (best_r["uses_sqrt"] and not tg.allow_sqrt) else ""
            detail_lines.append(
                f"| {FAMILY_LABELS[fam]}{sqrt_note} | **{hv_hi:.2f}** | {hv_full:.2f} | "
                f"`{best_r['cost']} ops`: `{best_r['error']:.2e}` (`{best_r['digits']:.2f}` dig) | `{best_r['note']}` |"
            )
        detail_lines.append("")

        all_json[tgt] = {
            "window": [cmin, cmax_hi],
            "families": {
                fam: [
                    {k: v for k, v in r.items() if k != "prog"}
                    for r in by_fam[fam]
                ]
                for fam in FAMILIES
            },
            "family_hv_high": fam_hvs,
            "laddergp_evolved_hv_high": gp_zk["median_hi"] if gp_zk else None,
            "flatgp_noamp_hv_high": gp_na["median_hi"] if gp_na else None,
        }

        print(
            f"[{tgt:9s}] poly={fam_cells[0]:>6s} pade={fam_cells[1]:>6s} rat={fam_cells[2]:>6s} "
            f"cf={fam_cells[3]:>6s} ss_p={fam_cells[4]:>6s} ss_m={fam_cells[5]:>6s} | "
            f"evolved={zk_cell} | flat={na_cell}",
            flush=True,
        )

    summary_lines.extend([
        "",
        "> † Lưu ý `log1p`: phép rút gọn nửa đối số giải tích $\\ln(1+x) = 2\\ln(1 + (\\sqrt{1+x}-1))$ sử dụng `sqrt` (nằm ngoài tập toán tử `{+, -, *, /}` mặc định của LadderGP trên `log1p`).",
        "> * `Paper HV` chỉ hiển thị cho các hàm có Pareto front đa điểm (`exp2`, `cos`, `bessel`).",
        "",
        "## 2. Chi tiết từng hàm & Điểm tối ưu theo phương pháp",
        "",
        *detail_lines,
    ])

    (out_dir / "HUMAN_BASELINES_SUMMARY.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    (out_dir / "human_baselines.json").write_text(json.dumps(all_json, indent=2), encoding="utf-8")
    print(f"Saved human baseline report to {out_dir / 'HUMAN_BASELINES_SUMMARY.md'}")


if __name__ == "__main__":
    main()
