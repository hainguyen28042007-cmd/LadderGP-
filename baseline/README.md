# Baselines Directory (`baseline/`)

Thư mục này phân loại toàn bộ các baseline hiện có trong dự án LadderGP (GECCO 2027) và triển khai bộ **Baseline người làm (*Human-Crafted Numerical Baselines*)** dưới dạng DAG `laddergp.dag.Prog` để so sánh công bằng theo đúng số phép toán và lưới kiểm tra `unseen_test(100_001)` (`float64`).

Chạy từ workspace gốc sau khi cài `python -m pip install -e ".[all]"`.
Mã thuật toán đề xuất nằm trong `proposed/laddergp/`; kết quả baseline được lưu
riêng tại `results/baselines/`.

## Phân loại toàn bộ các Baseline trong dự án

| ID | Tên baseline | Phân loại | Trạng thái | Ghi chú kỹ thuật |
|---|---|---|---|---|
| `flatgp_noamp` | **FlatGP (no-amp)** | Search Baseline (Internal) | Completed (7/7 standard + 2 wide @ 300s×10s; exp2 600s×5s; cos 600s×3s) | Single-DAG core space (K=0) sharing the exact same analytical-Jacobian LM/Lawson, racing, and fingerprint engine. |
| `laddergp_seeded` | **LadderGP-seeded (theory-guided)** | Search Baseline (Internal) | Completed (exp2, cos, tanh[LA=4], log1p, exp2_wide @ 300s×5s) | Seeds algebraic recurrence into Amplifier A with free constants; isolates searchability vs expressivity. |
| `an0_published` | **AutoNumerics-Zero (Appendix D programs)** | Literature Reference | Evaluated in float64 & mp60 on all 23 published programs | Re-evaluates published printed programs (~144k core-hours origin) on identical 100k unseen grid U. |
| `table1_exp2_refit` | **Fixed-Structure exp2 Refit & Closed Form** | Literature Reference | Available on demand | Evaluates closed_form(k) and 60-digit mpmath+HiGHS SLP minimax refits on g(x)^(2^k) for 7..12 ops. |
| `table2_cos_ladder` | **Hand-Constructed Cosine Ladder vs Poly-Only** | Literature Reference | Available on demand | Compares Horner-even core + y^2 - beta (k=1) against degree-(m+k) even polynomial at 7, 9, 11, 13 ops. |
| `poly_minimax` | **Polynomial Minimax (LP/Remez)** | Human-Crafted Baseline | Implemented & Evaluated across all 9 targets | Exact L_inf minimax polynomial on [lo, hi] via Chebyshev-basis HiGHS LP + peak-point Remez refinement (incl. x^2/sqrt symmetries). |
| `pade` | **Padé Approximants [L/M]** | Human-Crafted Baseline | Implemented & Evaluated across all 9 targets | 80-digit mpmath Taylor-series Padé [L/M] around origin/midpoint (incl. even/odd/sqrt symmetry reductions). |
| `rational_minimax` | **Rational Minimax (Diff-Correction / Loeb LP + LM)** | Human-Crafted Baseline | Implemented & Evaluated across all 9 targets | Pole-free rational P(z)/Q(z) minimax via Differential Correction LP bisection + LM/Lawson polish. |
| `continued_fraction` | **Continued Fractions (Analytic CF + Thiele CF)** | Human-Crafted Baseline | Implemented & Evaluated across all 9 targets | Classic analytic C-fractions (Lambert tanh, Gauss log1p, Euler exp2) + 60-digit Thiele Chebyshev rational interpolation CFs. |
| `scaling_squaring` | **Scaling-and-Squaring (Padé-core & Minimax-core)** | Human-Crafted Baseline | Implemented & Evaluated on algebraically reducible targets | Exact range-reduction ladders (2^(x/2^k), cos(x/2^k) via v^2-2, tanh(x/2^k) doubling, optional log1p sqrt) paired with Padé and Minimax cores. |
| `component_ablations` | **Engine Component Ablations (--no-lm, --no-lawson, --no-race, --no-fp, --no-pullback)** | Search Ablation (Internal) | Completed (19 runs across exp2, cos, erf, exp2_wide @ 300s×10s) | With N=10, Powell (no-LM) collapses significantly across all 4 targets (p_Holm=0.0035, delta=-1.000); --no-lawson significantly improves 300s exp2 HV (p_Holm=0.0256, +22.64). |
| `external_sr` | **External SR / AN0-style Reimplementation (`CMA-ES k=0`, `PyOperon` raw & `+f64` polish)** | External Baseline | Completed (`exp2`, `cos`, `erf`, `exp2_wide` @ `300s×5s`, `8` workers) | Matched-budget (`300s×8`) comparison (`results/baselines/EXTERNAL_BASELINES_SUMMARY.md`): both `LadderGP-evolved` and `FlatGP` outperform our AN0-style `CMA-ES` reimplementation (`10.27–29.25`) and `float32` tree `PyOperon` (`9.85–65.10`) (`p_raw=0.0079`, `delta=+1.000`; `p_Holm=0.0317` per `m=4` / `0.0952` pooled `m=12` at `N=5`). |

## Cấu trúc thư mục
- [`taxonomy.py`](taxonomy.py): Bảng phân loại chuẩn 4 nhóm baseline (Search Baselines, Literature References, Human-Crafted Baselines, Planned Ablations/External SR).
- [`human_crafted.py`](human_crafted.py): Cài đặt tường minh 5 họ thuật toán số cổ điển thành `Prog`:
  1. **`poly_minimax`**: Đa thức minimax $L_\infty$ (Chebyshev LP `HiGHS` + Remez refinement), có tận dụng tính chẵn/lẻ ($x^2$) và $\sqrt{x} P(x^2)$ (cho `bessel`).
  2. **`pade`**: Xấp xỉ Padé $[L/M]$ khai triển Taylor 80 chữ số (`mpmath.pade`) tại tâm $0$ và trung điểm $(lo+hi)/2$ (kèm rút gọn $x^2$).
  3. **`rational_minimax`**: Phân thức hữu tỉ minimax $P(z)/Q(z)$ không cực điểm qua Differential Correction LP bisection.
  4. **`continued_fraction`**: Phân số liên tục giải tích (Lambert cho `tanh`, Gauss cho `log1p`, Euler cho `exp2`) và Thiele Chebyshev CF 60 chữ số cho mọi hàm.
  5. **`scaling_squaring`**: Phép co rút miền đại số (*Scaling-and-Squaring*) kết hợp cả lõi **Padé** (`ss_pade`) và lõi **Minimax** (`ss_minimax`): $2^{x/2^k}$ cho `exp2`/`exp2_wide`, nhân đôi góc $v \leftarrow v^2 - 2$ cho `cos`/`cos_wide`, $\frac{2y}{1+y^2}$ cho `tanh`, và $\sqrt{1+x}-1$ cho `log1p` (được gắn nhãn dùng `sqrt`).
- [`run_baselines.py`](run_baselines.py): Script chạy đánh giá trên toàn bộ 9 hàm, xuất [báo cáo baseline](../results/baselines/HUMAN_BASELINES_SUMMARY.md), `results/baselines/human_baselines.json`, và đồ thị Pareto tại `results/baselines/plots/`.

## Lệnh chạy nhanh

```powershell
python -m baseline.run_baselines
```
