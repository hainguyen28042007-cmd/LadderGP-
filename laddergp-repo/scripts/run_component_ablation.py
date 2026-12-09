"""Overnight resumable Component Ablation runner (exp2, cos, erf, exp2_wide; 5 seeds x 300s).

Runs matched-seed (0..4) component ablations on top of `LadderGP-evolved`:
  - nolm       (--no-lm):       Replace analytical-Jacobian LM with derivative-free Powell
  - nolawson   (--no-lawson):   Disable Lawson minimax reweighting (LM least-squares only)
  - norace     (--no-race):     Disable 2-stage racing filter (full evaluation for all)
  - nofp       (--no-fp):       Disable finite-field canonical fingerprint deduplication
  - nopullback (--no-pullback): Disable pull-back warm starts on algebraic targets (exp2, cos, exp2_wide)

Usage:
  python scripts/run_component_ablation.py           # Full 19-run overnight suite (~8.0h)
  python scripts/run_component_ablation.py --fast    # Skip nopullback (16 runs, ~6.8h)
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analyze_10seeds import _cliffs_delta, _cliffs_delta_ci, _fmt_num, _fmt_p, holm_bonferroni
from laddergp.targets import HIGH_ACC_CMIN

PYTHON = sys.executable
RESULTS_DIR = REPO_ROOT / "results"

CORE_TARGETS = ["exp2", "cos", "erf", "exp2_wide"]
ALG_TARGETS = ["exp2", "cos", "exp2_wide"]

FULL_ABLATIONS = [
    ("nolm", "Powell (no-LM)", ["--no-lm"], CORE_TARGETS),
    ("nolawson", "No Lawson", ["--no-lawson"], CORE_TARGETS),
    ("norace", "No Racing", ["--no-race"], CORE_TARGETS),
    ("nofp", "No Fingerprint", ["--no-fp"], CORE_TARGETS),
    ("nopullback", "No Pull-back", ["--no-pullback"], ALG_TARGETS),
]


def refresh_ablation_summary(seeds: int = 5, budget: int = 300):
    rows = []
    raw_ps = []
    for tag, label, _, tgts in FULL_ABLATIONS:
        for tgt in tgts:
            cmin = HIGH_ACC_CMIN.get(tgt, 7)
            base_file = RESULTS_DIR / f"{tgt}_zk_300s_10s" / "combined" / f"{tgt}_10seeds_front.json"
            abl_dir = RESULTS_DIR / f"{tgt}_abl_{tag}_{budget}s_{seeds}s"
            abl_file = abl_dir / "combined" / f"{tgt}_{seeds}seeds_front.json"

            base_all = json.loads(base_file.read_text(encoding="utf-8"))["hypervolumes_high"] if base_file.exists() else None
            base_matched = base_all[:seeds] if base_all else None
            abl_vals = json.loads(abl_file.read_text(encoding="utf-8"))["hypervolumes_high"] if abl_file.exists() else None

            p_val, delta, ci_lo, ci_hi = None, None, None, None
            if base_matched and abl_vals:
                p_val = float(mannwhitneyu(abl_vals, base_matched, alternative="two-sided").pvalue)
                delta = _cliffs_delta(abl_vals, base_matched)
                ci_lo, ci_hi = _cliffs_delta_ci(abl_vals, base_matched)
            raw_ps.append(p_val)
            rows.append({
                "tag": tag, "label": label, "tgt": tgt, "cmin": cmin,
                "base_matched": base_matched, "abl_vals": abl_vals,
                "p_val": p_val, "delta": delta, "ci_lo": ci_lo, "ci_hi": ci_hi,
            })

    p_holms = holm_bonferroni(raw_ps)
    lines = [
        f"# Tổng hợp Component Ablation trên `LadderGP-evolved` ({seeds} seeds, budget {budget}s, workers=8)",
        "",
        f"> **So sánh ghép cặp công bằng (`N={seeds} vs N={seeds}`, seeds `0..{seeds - 1}`):** "
        "Mỗi biến thể ablation tắt đúng 1 thành phần của `LadderGP-evolved` và đối chiếu trực tiếp với "
        f"`{seeds}` seed đầu của `LadderGP-evolved` đầy đủ (`300s`). $\\delta < 0$ nghĩa là tắt thành phần làm **giảm** HV.",
        "",
        f"| Ablation | Target | Cửa sổ | Full `LadderGP-evolved` (N={seeds}) | Ablation Median (IQR) | Delta Median | `p_raw` | `p_Holm` | Cliff's $\\delta$ [95% CI] |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r, ph in zip(rows, p_holms):
        bm = np.asarray(r["base_matched"], float) if r["base_matched"] else None
        av = np.asarray(r["abl_vals"], float) if r["abl_vals"] else None
        bm_cell = f"**{np.median(bm):.2f}** ({np.percentile(bm,25):.2f}–{np.percentile(bm,75):.2f})" if bm is not None else "-"
        if av is not None:
            av_cell = f"**{np.median(av):.2f}** ({np.percentile(av,25):.2f}–{np.percentile(av,75):.2f})"
            diff_cell = f"{np.median(av) - np.median(bm):+.2f}" if bm is not None else "-"
        else:
            av_cell, diff_cell = "*Chưa chạy*", "-"
        delta_cell = f"{r['delta']:+.3f} [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]" if r["delta"] is not None else "-"
        lines.append(
            f"| **{r['label']}** (`{r['tag']}`) | `{r['tgt']}` | `{r['cmin']}..16` | "
            f"{bm_cell} | {av_cell} | {diff_cell} | {_fmt_p(r['p_val'])} | {_fmt_p(ph)} | {delta_cell} |"
        )

    out = RESULTS_DIR / "SUMMARY_ABLATION_300S.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Updated {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--budget", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--fast", action="store_true", help="Skip nopullback (16 runs, ~6.8h)")
    ap.add_argument("--only", nargs="+", default=None, help="Run only specific ablation tags (e.g. nolm nolawson)")
    a = ap.parse_args()

    suite = [s for s in FULL_ABLATIONS if not (a.fast and s[0] == "nopullback")]
    if a.only:
        suite = [s for s in suite if s[0] in set(a.only)]

    total_runs = sum(len(s[3]) for s in suite)
    done_cnt = 0
    for tag, label, flags, tgts in suite:
        for tgt in tgts:
            done_cnt += 1
            outdir = RESULTS_DIR / f"{tgt}_abl_{tag}_{a.budget}s_{a.seeds}s"
            marker = outdir / "combined" / f"{tgt}_{a.seeds}seeds_front.json"
            if marker.exists():
                print(f"[{done_cnt}/{total_runs} SKIP] {outdir.name}", flush=True)
                continue
            cmd = [
                PYTHON, "-m", "laddergp", "search",
                "--target", tgt,
                "--mode", "zero-knowledge",
                *flags,
                "--workers", str(a.workers),
                "--budget", str(a.budget),
                "--seeds", str(a.seeds),
                "--seed", "0",
                "--K", "4",
                "--LA", "3",
                "--cmax", "16",
                "--outdir", str(outdir),
                "--plot-seeds",
                "--resume",
            ]
            print(f"[{done_cnt}/{total_runs} RUN] {label} on {tgt}: {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
            refresh_ablation_summary(seeds=a.seeds, budget=a.budget)


if __name__ == "__main__":
    main()
