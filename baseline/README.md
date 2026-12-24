# Baselines Directory (`baseline/`)

Thư mục này chứa toàn bộ các baseline độc lập, đối chứng tĩnh công bằng và đối chứng SOTA bên ngoài cho nghiên cứu **GECCO 2027 (`PULSE-Ray`, `seeds 200..209`)**. Mọi baseline đều được đánh giá trên cùng lưới kiểm tra `unseen_test(100_001)` (`float64` hoặc `106-bit dd`), cùng định nghĩa số phép toán `laddergp.dag.Prog`, và cùng bộ chứng nhận khoảng `TaylorModel (DEG=10, dps=60)`.

Xem tổng hợp số liệu đầy đủ tại [`results/TABLE_2_EXTERNAL_SOTA_AND_FAIR_STATIC.md`](../results/TABLE_2_EXTERNAL_SOTA_AND_FAIR_STATIC.md) và [`results/TABLE_3_CLASSICAL_INDEPENDENT_F64.md`](../results/TABLE_3_CLASSICAL_INDEPENDENT_F64.md).

---

## 1. Các module chính trong `baseline/`

| Module | Vai trò | Kết quả chính (`Cert HV`) |
|---|---|---|
| [`classical_independent.py`](classical_independent.py) | **Bộ giải tích số độc lập (`C1–C4`)**: `C1` Taylor/Horner, `C2` Minimax CF (Remez/Diff-Correction, gồm `x·R(x)` cho `log1p` và $\sqrt{x}R(x^2)$ cho `bessel`), `C3` Chebyshev/AAA, `C4` Scaling-and-Squaring; **0 dòng mã dùng chung** với `pulse.py`/`screen.py`, lọc cực qua `TaylorModel`. | `Best Classical` trên đủ 9 hàm `f64` + `exp2 dd` ([Table 3](../results/TABLE_3_CLASSICAL_INDEPENDENT_F64.md)). |
| [`fair_static_baselines.py`](fair_static_baselines.py) | **Đối chứng tĩnh công bằng (không có tìm kiếm cấu trúc GP)**: `screen_only`, `full_nm` (quét mở rộng `581–593` cặp `(n,m)`), `polish_300s` (300s LM+Lawson+jitter), và **`polish_300s_pf`** (lọc cực từng mức chi phí bằng `TaylorModel` trước và trong khi polish). | Đã chạy `polish_300s_pf` trên đủ **8 chế độ kiểm định được** (`7 f64 + exp2 dd`, `Holm m=8`): `exp2_wide` `80.65`, `exp2` `119.38`, `exp2 dd` `133.00`, `cos` `117.43`, `erf` `75.93`, `tanh` `129.55`, `cos_wide` `89.95`, `log1p` `58.34` ([Table 2](../results/TABLE_2_EXTERNAL_SOTA_AND_FAIR_STATIC.md)). |
| [`run_an0_official.py`](run_an0_official.py) | **Adapter chạy mã gốc `AutoNumerics-Zero` (`8acf6c8`)** biên dịch C++/Bazel trong WSL2 ở ngân sách nhỏ `300s × 8` CPU (`exp2`, `exp2_wide`, `erf`, `N=5`), làm bối cảnh thực nghiệm (khác ~5 bậc độ lớn so với ~6.000 core-days trong bài ICML 2026). | `exp2` `12.11`, `exp2_wide` `1.27`, `erf` `5.53/9.02` (`max_ops = 3–6`). |
| [`run_operon_f64_wsl.py`](run_operon_f64_wsl.py) | **Adapter chạy `Operon 0.6.1` bản `float64` thuần** tự biên dịch từ mã nguồn (`-DUSE_SINGLE_PRECISION=OFF -DUSE_ASMJIT=OFF`, Eve SIMD) trên 5 hàm × 5 seed (`200..204`), kiểm chứng loại trừ giả thuyết trần `float32`. | `332/332` điểm pass `TaylorModel`: `17.94–58.36` Cert HV (xác nhận trần ~6–9 chữ số là đặc thù bài toán $10^{-15}$, không phải do `f32`). |
| [`run_external.py`](run_external.py) | **Runner đa phương pháp SR ngoài** (`pyoperon` `f32`, `cmaes`, `pysr` `Float64`, `eggp` qua WSL2), chuẩn hóa xuất AST + chấm lưới 100k unseen trước và sau $L_\infty$ polish. | `Operon f32` (`18.28–67.64` Cert, `5×5`), `Operon 10^8` (`64.05`, `N=3`), probe `PySR f64` (`61.88`) & `eggp` (`48.87`) trên `exp2`. |
| [`human_crafted.py`](human_crafted.py), [`run_baselines.py`](run_baselines.py), [`taxonomy.py`](taxonomy.py) | Bộ baseline cổ điển giai đoạn đầu (`results/baselines/HUMAN_BASELINES_SUMMARY.md`) và bảng phân loại lịch sử 12 nhóm baseline. | Lưu trữ tham khảo tại [`results/baselines/`](../results/baselines/). |

Danh sách repo bên ngoài (shallow clone, bị `.gitignore` bỏ qua) được ghi tại [`repos/REPOS.md`](repos/REPOS.md).

---

## 2. Lệnh chạy nhanh

Chạy từ thư mục gốc sau khi cài `python -m pip install -e ".[all]"`:

```powershell
# 1. Bộ giải tích số độc lập C1-C4 (pole-filtered)
python baseline/classical_independent.py

# 2. Đối chứng tĩnh lọc cực polish_300s_pf (f64 & dd)
python baseline/fair_static_baselines.py --mode polish_300s_pf --targets exp2_wide exp2 cos erf tanh cos_wide log1p --precision f64 --budget 300
python baseline/fair_static_baselines.py --mode polish_300s_pf --targets exp2 --precision dd --budget 300

# 3. Đối chứng SR ngoài (Operon f32, Operon native f64 WSL2, AN0 8acf6c8 WSL2, PySR, eggp)
python baseline/run_external.py --methods pyoperon --targets exp2 cos erf exp2_wide tanh --seed0 200 --seeds 5 --budget 300 --workers 8
python baseline/run_operon_f64_wsl.py --targets exp2 cos erf exp2_wide tanh --seed0 200 --seeds 5 --budget 300 --workers 8
python baseline/run_an0_official.py --targets exp2 exp2_wide erf --seed0 200 --seeds 5 --budget 300 --workers 8
```
