# Tổng hợp kết quả thực nghiệm LadderGP (10 seeds, budget 300s, workers=8, cmax=16)

> **Quy ước đánh giá & Thuật ngữ:**
> - **`LadderGP-evolved`** (CLI `--mode zero-knowledge`): kiến trúc LadderGP đầy đủ với amplifier tiến hóa $A$ (khác với baseline *zero-knowledge* trong AutoNumerics-Zero).
> - **`FlatGP (no-amp)`** (CLI `--no-amp`): baseline chỉ chạy lõi $C$ ($k=0$, tắt hoàn toàn amplifier).
> - Mọi giá trị `HV` và `digits = -log10(E_U)` đều tính trên tập kiểm tra độc lập `unseen_test(100_001)`. Kiểm định dùng **Mann-Whitney U (two-sided)**, hiệu chỉnh đa kiểm định **Holm-Bonferroni** ($m=2$), kèm **Cliff's $\delta$** và khoảng tin cậy **Bootstrap 95% CI** ($B=4000$, $\delta > 0 \Rightarrow$ `LadderGP-evolved` cao hơn).
> - **Paper Ref HV:** Chỉ tính trên các hàm paper công bố Pareto front đa điểm (`exp2`, `cos`, `bessel`). `erf` và `airy` paper chỉ công bố 1 chương trình duy nhất (`5 ops` và `19 ops`), nên bảng tổng hợp để `-` cho Paper HV để tránh kéo dài 1 điểm qua cả cửa sổ.

## 1. Bảng tổng hợp HV(cmin..cmax) & Kiểm định Holm-Bonferroni

| Target | Sai số | Cửa sổ | `LadderGP-evolved` Median (IQR) | `FlatGP (no-amp)` Median (IQR) | Paper HV* | `p_raw` | `p_Holm` | Cliff's $\delta$ [95% CI] | Kết luận ($\alpha=0.05$, Holm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `exp2_wide` | `rel` | `7..16` | **55.06** (53.91–59.89) | **51.57** (48.99–53.07) | - | 0.0036 | 0.0057 | +0.780 [+0.42, +1.00] | LadderGP-evolved (**) |
| `cos_wide` | `abs` | `7..16` | **52.64** (50.62–54.46) | **59.56** (57.41–63.86) | - | 0.0028 | 0.0057 | -0.800 [-1.00, -0.46] | FlatGP (no-amp) (**) |

## 2. Chi tiết từng Target

### Target `exp2_wide` (`rel` error, cửa sổ `7..16`)

#### Thống kê đầy đủ qua các seed

| Chế độ | `N` | `HV(cmin..cmax)` Median | IQR (Q25–Q75) | Mean ± SD | Min–Max | `HV(1..cmax)` Median |
|---|---:|---:|---:|---:|---:|---:|
| `LadderGP-evolved` | 10 | **55.06** | 53.91–59.89 | 58.54 ± 7.76 | 52.39–77.05 | 60.28 |
| `FlatGP (no-amp)` | 10 | **51.57** | 48.99–53.07 | 51.09 ± 2.76 | 46.95–55.01 | 56.83 |

#### Chi tiết `HV(cmin..cmax)` từng seed

| Seed | `LadderGP-evolved` | `FlatGP (no-amp)` | Chênh lệch (`evolved - no-amp`) |
|---:|---:|---:|---:|
| 0 | 59.02 | 51.85 | +7.17 |
| 1 | 66.05 | 47.19 | +18.86 |
| 2 | 52.41 | 46.95 | +5.47 |
| 3 | 54.92 | 55.01 | -0.09 |
| 4 | 52.39 | 52.68 | -0.29 |
| 5 | 54.46 | 50.74 | +3.72 |
| 6 | 53.73 | 53.54 | +0.19 |
| 7 | 55.20 | 48.41 | +6.79 |
| 8 | 77.05 | 53.20 | +23.85 |
| 9 | 60.17 | 51.29 | +8.89 |

#### Combined Pareto Front gộp 10 seeds (`digits = -log10(E_U)` trên 100k mẫu; Paper là cận proof/Appendix D)

| Ops | `LadderGP-evolved` Err (`digits`) | `FlatGP (no-amp)` Err (`digits`) | Paper Ref Err (`digits`) | `evolved - no-amp` (digits) |
|---:|---:|---:|---:|---:|
| 0 | 9.92e-01 (0.00) | 9.92e-01 (0.00) | - | -0.00 |
| 1 | 9.61e-01 (0.02) | 9.61e-01 (0.02) | - | -0.00 |
| 2 | 7.11e-01 (0.15) | 7.11e-01 (0.15) | - | -0.00 |
| 3 | 4.01e-01 (0.40) | 4.01e-01 (0.40) | - | -0.00 |
| 4 | 1.11e-01 (0.95) | 1.11e-01 (0.95) | - | -0.00 |
| 5 | 2.80e-02 (1.55) | 2.50e-02 (1.60) | - | -0.05 |
| 6 | 5.93e-03 (2.23) | 5.93e-03 (2.23) | - | -0.00 |
| 7 | 5.45e-04 (3.26) | 7.48e-04 (3.13) | - | +0.14 |
| 8 | 3.50e-05 (4.46) | 9.73e-05 (4.01) | - | +0.44 |
| 9 | 2.21e-06 (5.66) | 1.28e-05 (4.89) | - | +0.76 |
| 10 | - | 2.89e-06 (5.54) | - | - |
| 11 | 8.64e-09 (8.06) | 1.11e-06 (5.95) | - | +2.11 |
| 12 | - | 1.11e-06 (5.95) | - | - |
| 13 | 3.37e-11 (10.47) | 2.74e-07 (6.56) | - | +3.91 |
| 14 | 3.37e-11 (10.47) | - | - | - |
| 15 | - | 1.79e-07 (6.75) | - | - |
| 16 | - | 5.65e-08 (7.25) | - | - |

### Target `cos_wide` (`abs` error, cửa sổ `7..16`)

#### Thống kê đầy đủ qua các seed

| Chế độ | `N` | `HV(cmin..cmax)` Median | IQR (Q25–Q75) | Mean ± SD | Min–Max | `HV(1..cmax)` Median |
|---|---:|---:|---:|---:|---:|---:|
| `LadderGP-evolved` | 10 | **52.64** | 50.62–54.46 | 53.44 ± 3.94 | 49.57–62.97 | 56.29 |
| `FlatGP (no-amp)` | 10 | **59.56** | 57.41–63.86 | 60.96 ± 5.59 | 53.94–71.51 | 63.02 |

#### Chi tiết `HV(cmin..cmax)` từng seed

| Seed | `LadderGP-evolved` | `FlatGP (no-amp)` | Chênh lệch (`evolved - no-amp`) |
|---:|---:|---:|---:|
| 0 | 54.67 | 59.34 | -4.67 |
| 1 | 49.57 | 56.01 | -6.44 |
| 2 | 56.01 | 68.27 | -12.26 |
| 3 | 62.97 | 65.02 | -2.05 |
| 4 | 53.40 | 59.77 | -6.37 |
| 5 | 50.40 | 60.40 | -10.00 |
| 6 | 51.29 | 58.15 | -6.85 |
| 7 | 50.40 | 57.16 | -6.77 |
| 8 | 51.88 | 53.94 | -2.06 |
| 9 | 53.81 | 71.51 | -17.69 |

#### Combined Pareto Front gộp 10 seeds (`digits = -log10(E_U)` trên 100k mẫu; Paper là cận proof/Appendix D)

| Ops | `LadderGP-evolved` Err (`digits`) | `FlatGP (no-amp)` Err (`digits`) | Paper Ref Err (`digits`) | `evolved - no-amp` (digits) |
|---:|---:|---:|---:|---:|
| 0 | 1.00e+00 (-0.00) | 1.00e+00 (-0.00) | - | +0.00 |
| 3 | 7.83e-01 (0.11) | 7.83e-01 (0.11) | - | +0.00 |
| 4 | 3.06e-01 (0.51) | 3.07e-01 (0.51) | - | +0.00 |
| 5 | 6.09e-02 (1.22) | 6.09e-02 (1.22) | - | -0.00 |
| 6 | 1.36e-02 (1.87) | 1.36e-02 (1.87) | - | -0.00 |
| 7 | 1.40e-03 (2.85) | 8.24e-04 (3.08) | - | -0.23 |
| 8 | 1.89e-04 (3.72) | 9.03e-06 (5.04) | - | -1.32 |
| 9 | 1.09e-05 (4.96) | 2.70e-06 (5.57) | - | -0.61 |
| 10 | 2.17e-06 (5.66) | 1.86e-06 (5.73) | - | -0.07 |
| 11 | 2.10e-07 (6.68) | 1.46e-07 (6.84) | - | -0.16 |
| 12 | 4.83e-08 (7.32) | 6.11e-09 (8.21) | - | -0.90 |
| 13 | 5.48e-09 (8.26) | 4.94e-09 (8.31) | - | -0.05 |
| 14 | - | 2.79e-10 (9.55) | - | - |
| 15 | 2.13e-09 (8.67) | 1.57e-11 (10.80) | - | -2.13 |
| 16 | 2.13e-09 (8.67) | - | - | - |

