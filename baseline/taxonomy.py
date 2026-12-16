"""Structured taxonomy of all baselines in the LadderGP GECCO 2027 study."""

BASELINE_CATALOG = [
    # Category A: Internal Search Baselines
    {
        "id": "flatgp_noamp",
        "name": "FlatGP (no-amp)",
        "category": "Search Baseline (Internal)",
        "cli": "python -m laddergp search --target <T> --no-amp --workers 8 --budget 300 --seeds 10",
        "status": "Completed (7/7 standard + 2 wide @ 300s×10s; exp2 600s×5s; cos 600s×3s)",
        "notes": "Single-DAG core space (K=0) sharing the exact same analytical-Jacobian LM/Lawson, racing, and fingerprint engine.",
    },
    {
        "id": "laddergp_seeded",
        "name": "LadderGP-seeded (theory-guided)",
        "category": "Search Baseline (Internal)",
        "cli": "python -m laddergp search --target <T> --mode theory-guided --workers 8 --budget 300 --seeds 5",
        "status": "Completed (exp2, cos, tanh[LA=4], log1p, exp2_wide @ 300s×5s)",
        "notes": "Seeds algebraic recurrence into Amplifier A with free constants; isolates searchability vs expressivity.",
    },
    # Category B: AutoNumerics-Zero Published & Refit References
    {
        "id": "an0_published",
        "name": "AutoNumerics-Zero (Appendix D programs)",
        "category": "Literature Reference",
        "cli": "python -m laddergp paper",
        "status": "Evaluated in float64 & mp60 on all 23 published programs",
        "notes": "Re-evaluates published printed programs (~144k core-hours origin) on identical 100k unseen grid U.",
    },
    {
        "id": "table1_exp2_refit",
        "name": "Fixed-Structure exp2 Refit & Closed Form",
        "category": "Literature Reference",
        "cli": "python -m laddergp table1 --kmax 5",
        "status": "Available on demand",
        "notes": "Evaluates closed_form(k) and 60-digit mpmath+HiGHS SLP minimax refits on g(x)^(2^k) for 7..12 ops.",
    },
    {
        "id": "table2_cos_ladder",
        "name": "Hand-Constructed Cosine Ladder vs Poly-Only",
        "category": "Literature Reference",
        "cli": "python -m laddergp table2",
        "status": "Available on demand",
        "notes": "Compares Horner-even core + y^2 - beta (k=1) against degree-(m+k) even polynomial at 7, 9, 11, 13 ops.",
    },
    # Category C: Classical Human-Crafted Numerical Baselines (implemented in baseline/human_crafted.py)
    {
        "id": "poly_minimax",
        "name": "Polynomial Minimax (LP/Remez)",
        "category": "Human-Crafted Baseline",
        "cli": "python -m baseline.run_baselines --methods poly_minimax",
        "status": "Implemented & Evaluated across all 9 targets",
        "notes": "Exact L_inf minimax polynomial on [lo, hi] via Chebyshev-basis HiGHS LP + peak-point Remez refinement (incl. x^2/sqrt symmetries).",
    },
    {
        "id": "pade",
        "name": "Padé Approximants [L/M]",
        "category": "Human-Crafted Baseline",
        "cli": "python -m baseline.run_baselines --methods pade",
        "status": "Implemented & Evaluated across all 9 targets",
        "notes": "80-digit mpmath Taylor-series Padé [L/M] around origin/midpoint (incl. even/odd/sqrt symmetry reductions).",
    },
    {
        "id": "rational_minimax",
        "name": "Rational Minimax (Diff-Correction / Loeb LP + LM)",
        "category": "Human-Crafted Baseline",
        "cli": "python -m baseline.run_baselines --methods rational_minimax",
        "status": "Implemented & Evaluated across all 9 targets",
        "notes": "Pole-free rational P(z)/Q(z) minimax via Differential Correction LP bisection + LM/Lawson polish.",
    },
    {
        "id": "continued_fraction",
        "name": "Continued Fractions (Analytic CF + Thiele CF)",
        "category": "Human-Crafted Baseline",
        "cli": "python -m baseline.run_baselines --methods continued_fraction",
        "status": "Implemented & Evaluated across all 9 targets",
        "notes": "Classic analytic C-fractions (Lambert tanh, Gauss log1p, Euler exp2) + 60-digit Thiele Chebyshev rational interpolation CFs.",
    },
    {
        "id": "scaling_squaring",
        "name": "Scaling-and-Squaring (Padé-core & Minimax-core)",
        "category": "Human-Crafted Baseline",
        "cli": "python -m baseline.run_baselines --methods scaling_squaring",
        "status": "Implemented & Evaluated on algebraically reducible targets",
        "notes": "Exact range-reduction ladders (2^(x/2^k), cos(x/2^k) via v^2-2, tanh(x/2^k) doubling, optional log1p sqrt) paired with Padé and Minimax cores.",
    },
    # Category D: Engine Ablations & Planned External Baselines
    {
        "id": "component_ablations",
        "name": "Engine Component Ablations (--no-lm, --no-lawson, --no-race, --no-fp, --no-pullback)",
        "category": "Search Ablation (Internal)",
        "cli": "python experiments/run_component_ablation.py --seeds 10",
        "status": "Completed (19 runs across exp2, cos, erf, exp2_wide @ 300s×10s)",
        "notes": "With N=10, Powell (no-LM) collapses significantly across all 4 targets (p_Holm=0.0035, delta=-1.000); --no-lawson significantly improves 300s exp2 HV (p_Holm=0.0256, +22.64).",
    },
    {
        "id": "external_sr",
        "name": "External SR / AN0-style Reimplementation (CMA-ES k=0, PyOperon raw & +f64 polish)",
        "category": "External Baseline (Completed)",
        "cli": "python -m baseline.run_external --methods cmaes pyoperon --budget 300 --seeds 5 --workers 8",
        "status": "Completed (exp2, cos, erf, exp2_wide @ 300s×5s, 8 workers)",
        "notes": "Matched-budget (300s×8) comparison: both LadderGP-evolved and FlatGP outperform the AN0-style CMA-ES reimplementation (10.27–29.25, no analytical Jacobian) and float32 tree-based PyOperon (9.85–65.10) across 4 targets (p_raw=0.0079, Cliff's delta=+1.000; p_Holm=0.0317 per m=4 suite / 0.0952 pooled m=12 at N=5).",
    },
]


def get_catalog_markdown() -> str:
    """Format the full baseline taxonomy as a Markdown table."""
    lines = [
        "| ID | Tên baseline | Phân loại | Trạng thái | Ghi chú kỹ thuật |",
        "|---|---|---|---|---|",
    ]
    for item in BASELINE_CATALOG:
        lines.append(
            f"| `{item['id']}` | **{item['name']}** | {item['category']} | {item['status']} | {item['notes']} |"
        )
    return "\n".join(lines)
