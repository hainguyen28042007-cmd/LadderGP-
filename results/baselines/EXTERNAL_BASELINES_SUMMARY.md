# Tổng hợp External & Classical Search Baselines (`300s × 8 workers`, `N=5`, Updated 2026-12-12 01:13:29)

> **Giao thức công bằng:** Cả `AN0-style reimplementation (CMA-ES, k=0)`, `PyOperon (raw, float32 cây biểu thức)` và `PyOperon (+f64 LM polish)` đều chạy đúng ngân sách `300s × 8` luồng/nhân (`f64` dùng `Lawson`), quy đổi cây/DAG về cùng `laddergp.dag.Prog` (`cmax=16`), và đánh giá `HV(cmin..16)` trên đúng `unseen_test(100_001)` (`seeds 0..4`). Lưu ý hiệu chỉnh `Holm`: `p_Holm=0.0317` theo từng suite (`m=4`), `p_Holm=0.0952` khi gộp chung `m=12` ở `N=5`.

| Target (`cmin..16`) | `LadderGP-evolved` (N=5) | `FlatGP (no-amp)` (N=5) | `AN0-reimpl (CMA-ES, k=0)` | `PyOperon (raw)` | `PyOperon (+f64 polish)` |
|---|---:|---:|---:|---:|---:|
| `exp2` (`7..16`) | **90.57** (87.23–108.17) | **84.44** (82.88–96.67) | **29.21** (28.29–30.12) | **61.83** (54.80–62.25) | **65.10** (61.49–66.80) |
| `cos` (`7..16`) | **88.77** (87.90–100.09) | **99.83** (96.33–100.23) | **27.48** (26.02–28.34) | **39.38** (39.25–39.51) | **39.93** (39.75–40.08) |
| `erf` (`5..16`) | **59.91** (56.99–61.14) | **54.95** (54.93–56.33) | **29.25** (27.34–32.13) | **37.74** (36.41–41.66) | **38.35** (37.13–42.90) |
| `exp2_wide` (`7..16`) | **54.92** (52.41–59.02) | **51.85** (47.19–52.68) | **10.27** (9.52–12.50) | **9.85** (8.38–10.31) | **18.94** (18.77–19.89) |
