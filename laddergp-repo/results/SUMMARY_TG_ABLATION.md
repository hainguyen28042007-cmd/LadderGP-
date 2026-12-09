# Tổng hợp Ablation `LadderGP-seeded` (`--mode theory-guided`, 5 seeds, budget 300s, workers=8)

> **So sánh ghép cặp công bằng (`N=5 vs N=5`, seeds `0..4`):** Mọi kiểm định `Mann-Whitney U` và `Cliff's delta` dưới đây đều đối chiếu trực tiếp `LadderGP-seeded` (`seeds 0..4`) với đúng 5 seed đầu (`seeds 0..4`) của `LadderGP-evolved`, hiệu chỉnh **Holm-Bonferroni** ($m=5$). Với `N=5 vs N=5`, giá trị $p$ nhỏ nhất có thể của Mann-Whitney U hai phía là `0.0079` (`U=0` hoặc `U=25`), nên kết quả chỉ mang tính **gợi ý xu hướng** chứ chưa đủ lực thống kê để khẳng định rào cản.

| Target | Cửa sổ | `LadderGP-seeded` (N=5) | `LadderGP-evolved` (N=5, seeds 0..4) | `FlatGP (no-amp)` (N=5, seeds 0..4) | `p_raw` (seeded vs evolved) | `p_Holm` | Cliff's $\delta$ [95% CI] | `evolved` (N=10 ref) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `exp2` (`LA=3`) | `7..16` | **82.11** (76.64–86.46) | **90.57** (87.23–108.17) | **84.44** (82.88–96.67) | 0.0952 | 0.3810 | -0.680 [-1.00, -0.04] | 92.48 (86.01–105.97) |
| `cos` (`LA=3`) | `7..16` | **87.45** (82.81–92.43) | **88.77** (87.90–100.09) | **99.83** (96.33–100.23) | 0.5476 | 1.0000 | -0.280 [-1.00, +0.52] | 97.23 (90.03–101.74) |
| `tanh` (`LA=4`) | `7..16` | **83.99** (83.98–84.08) | **76.60** (74.43–82.35) | **89.38** (85.16–120.03) | 0.2222 | 0.6667 | +0.520 [-0.20, +1.00] | 76.67 (72.90–81.09) |
| `log1p` (`LA=3`) | `7..16` | **58.47** (54.39–58.83) | **71.04** (69.22–72.92) | **81.18** (79.56–83.08) | 0.0556 | 0.2778 | -0.760 [-1.00, -0.20] | 69.07 (65.96–72.45) |
| `exp2_wide` (`LA=3`) | `7..16` | **52.44** (51.07–61.87) | **54.92** (52.41–59.02) | **51.85** (47.19–52.68) | 0.8413 | 1.0000 | -0.120 [-0.84, +0.68] | 55.06 (53.91–59.89) |

> **Ghi chú:** Trên `tanh`, mặc dù `LadderGP-seeded` (`LA=4`) nhỉnh hơn `LadderGP-evolved` (`83.99` so với `76.60`, `p_raw=0.2222`, `p_Holm=0.4444` ở `N=5`), mức này vẫn thấp hơn `FlatGP (no-amp)` (`87.50` ở `N=10` hoặc `85.94` ở `N=5`). Do đó giả thuyết rào cản cấu trúc `|A| >= 4` hiện chỉ ở mức **giả thuyết gợi ý**, cần kiểm chứng thêm với `N=10` hoặc thêm seed.
