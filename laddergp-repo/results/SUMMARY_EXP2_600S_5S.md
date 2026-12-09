# Tổng hợp kết quả thực nghiệm LadderGP (5 seeds, budget 600s, workers=8, cmax=16)

> **Quy ước đánh giá & Thuật ngữ:**
> - **`LadderGP-evolved`** (CLI `--mode zero-knowledge`): kiến trúc LadderGP đầy đủ với amplifier tiến hóa $A$ (khác với baseline *zero-knowledge* trong AutoNumerics-Zero).
> - **`FlatGP (no-amp)`** (CLI `--no-amp`): baseline chỉ chạy lõi $C$ ($k=0$, tắt hoàn toàn amplifier).
> - Mọi giá trị `HV` và `digits = -log10(E_U)` đều tính trên tập kiểm tra độc lập `unseen_test(100_001)`. Kiểm định dùng **Mann-Whitney U (two-sided)**, hiệu chỉnh đa kiểm định **Holm-Bonferroni** ($m=1$), kèm **Cliff's $\delta$** và khoảng tin cậy **Bootstrap 95% CI** ($B=4000$, $\delta > 0 \Rightarrow$ `LadderGP-evolved` cao hơn).
> - **Paper Ref HV:** Chỉ tính trên các hàm paper công bố Pareto front đa điểm (`exp2`, `cos`, `bessel`). `erf` và `airy` paper chỉ công bố 1 chương trình duy nhất (`5 ops` và `19 ops`), nên bảng tổng hợp để `-` cho Paper HV để tránh kéo dài 1 điểm qua cả cửa sổ.

## 1. Bảng tổng hợp HV(cmin..cmax) & Kiểm định Holm-Bonferroni

| Target | Sai số | Cửa sổ | `LadderGP-evolved` Median (IQR) | `FlatGP (no-amp)` Median (IQR) | Paper HV* | `p_raw` | `p_Holm` | Cliff's $\delta$ [95% CI] | Kết luận ($\alpha=0.05$, Holm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `exp2` | `rel` | `7..16` | **102.32** (99.04–107.53) | **104.03** (103.08–119.68) | 132.67 | 0.3095 | 0.3095 | -0.440 [-1.00, +0.28] | ns (p_Holm >= 0.05) |

## 2. Chi tiết từng Target

### Target `exp2` (`rel` error, cửa sổ `7..16`)

#### Thống kê đầy đủ qua các seed

| Chế độ | `N` | `HV(cmin..cmax)` Median | IQR (Q25–Q75) | Mean ± SD | Min–Max | `HV(1..cmax)` Median |
|---|---:|---:|---:|---:|---:|---:|
| `LadderGP-evolved` | 5 | **102.32** | 99.04–107.53 | 102.45 ± 11.70 | 85.73–117.64 | 122.54 |
| `FlatGP (no-amp)` | 5 | **104.03** | 103.08–119.68 | 110.12 ± 10.54 | 100.51–123.30 | 125.06 |
| `Paper (ref, multi-point)` | - | 132.67 | - | - | - | 152.08* |

#### Chi tiết `HV(cmin..cmax)` từng seed

| Seed | `LadderGP-evolved` | `FlatGP (no-amp)` | Chênh lệch (`evolved - no-amp`) |
|---:|---:|---:|---:|
| 0 | 85.73 | 119.68 | -33.94 |
| 1 | 107.53 | 100.51 | +7.02 |
| 2 | 99.04 | 123.30 | -24.26 |
| 3 | 117.64 | 104.03 | +13.61 |
| 4 | 102.32 | 103.08 | -0.76 |

#### Combined Pareto Front gộp 5 seeds (`digits = -log10(E_U)` trên 100k mẫu; Paper là cận proof/Appendix D)

| Ops | `LadderGP-evolved` Err (`digits`) | `FlatGP (no-amp)` Err (`digits`) | Paper Ref Err (`digits`) | `evolved - no-amp` (digits) |
|---:|---:|---:|---:|---:|
| 0 | 3.34e-01 (0.48) | 3.33e-01 (0.48) | - | -0.00 |
| 1 | 3.59e-02 (1.45) | 3.57e-02 (1.45) | - | -0.00 |
| 2 | 3.02e-02 (1.52) | 3.02e-02 (1.52) | 4.14e-02 (1.38) | -0.00 |
| 3 | 8.75e-04 (3.06) | 8.76e-04 (3.06) | 1.23e-03 (2.91) | +0.00 |
| 4 | 2.19e-04 (3.66) | 2.19e-04 (3.66) | 3.07e-04 (3.51) | +0.00 |
| 5 | 4.38e-06 (5.36) | 4.38e-06 (5.36) | 6.34e-06 (5.20) | +0.00 |
| 6 | 2.76e-07 (6.56) | 2.76e-07 (6.56) | 3.99e-07 (6.40) | +0.00 |
| 7 | 1.73e-08 (7.76) | 1.73e-08 (7.76) | 8.39e-10 (9.08) | +0.00 |
| 8 | 1.08e-09 (8.97) | 1.71e-09 (8.77) | 1.33e-11 (10.88) | +0.20 |
| 9 | 6.75e-11 (10.17) | 5.11e-11 (10.29) | 2.10e-13 (12.68) | -0.12 |
| 10 | 4.21e-12 (11.38) | 4.95e-13 (12.31) | 5.11e-15 (14.29) | -0.93 |
| 11 | 2.76e-13 (12.56) | 4.95e-13 (12.31) | - | +0.25 |
| 12 | 4.36e-14 (13.36) | 4.65e-14 (13.33) | - | +0.03 |
| 13 | - | 2.63e-15 (14.58) | - | - |
| 14 | - | 1.84e-15 (14.73) | - | - |
| 15 | - | 1.51e-15 (14.82) | - | - |
| 16 | - | 6.61e-16 (15.18) | - | - |

