# LADDERGP — BÁO CÁO MASTER TỔNG HỢP TOÀN BỘ DỰ ÁN (GECCO 2027)

> **Tài liệu hợp nhất duy nhất (Single Source of Truth):** Tổng hợp toàn bộ thực nghiệm, phân tích thống kê, cơ chế, kiểm chứng hình thức, baseline người làm, đối chiếu bài báo gốc và hướng hoàn thiện cho dự án **LadderGP** trên nhánh `main`.
>
> - **Thuật ngữ chuẩn hóa:**
>   - **`LadderGP-evolved`** (`--mode zero-knowledge`): kiến trúc LadderGP đầy đủ có amplifier tiến hóa $A$ và tách 60% luồng lõi $k=0$ *(không đánh đồng với baseline zero-knowledge của AutoNumerics-Zero)*.
>   - **`FlatGP (no-amp)`** (`--no-amp`): baseline chỉ chạy lõi $C$ ($k=0$, tắt hoàn toàn amplifier).
>   - **`LadderGP-seeded`** (`--mode theory-guided`): khởi tạo có định hướng công thức lặp giải tích $A$ với các hằng số tự do.
> - **Giao thức đo lường & Kiểm định:** Toàn bộ `HV(cmin..cmax)` và `digits = -log10(E_U)` tính trên tập kiểm tra độc lập `unseen_test(100_001)` (`float64` mặc định, hoặc `106-bit double-double` khi bật `--precision dd`). Kiểm định phi tham số dùng **Mann–Whitney U (two-sided)**, hiệu chỉnh đa kiểm định **Holm–Bonferroni**, kèm **Cliff's $\delta$** và **Bootstrap 95% CI** ($B=4000$, $\delta > 0 \Rightarrow$ biến thể đang xét cao hơn đối chứng). Ngân sách chuẩn: `300s × 8 workers = 0.67 core-hours/seed`.
> - **Công bằng với Paper Ref (`AutoNumerics-Zero`):** Chỉ tính `Paper HV` trên các hàm bài báo công bố Pareto front đa điểm (`exp2`: `132.67`, `cos`: `113.33`, `bessel`: `123.67`); bỏ `Paper HV` trên `erf` (1 điểm `5 ops`) và `airy` (1 điểm `19 ops`).

---

## Tóm tắt kết quả cốt lõi (Executive Summary)

1. **Động cơ fit giải tích + LM là trụ cột quyết định hiệu năng ở ngân sách nhỏ (`0.67 core-hours/seed`):** Component Ablation (19 runs) chứng minh thay `LM` giải tích bằng `Powell` không đạo hàm khiến HV **sụp đổ 100% cặp thử trên cả 4/4 hàm** (`Cliff's delta = -1.000`). Với động cơ này, cả `LadderGP` và `FlatGP` đều đạt ~53%–86% `Paper HV` chỉ với `0.67` so với `~144,000` core-hours và cạnh tranh ngang hoặc vượt 5 họ baseline người làm cổ điển trên nhiều hàm.
2. **Kết quả âm có điều kiện của Amplifier trong `float64` trên miền hẹp `(0, 1]`:** Ở `float64`, `FlatGP (no-amp)` hòa trên `exp2`, `cos` và thắng có ý nghĩa trên `tanh`, `log1p`, `bessel`, `airy` (`p_Holm <= 0.0113`). Trên `erf`, `LadderGP-evolved` thắng (`p_Holm = 0.0273`), nhưng chẩn đoán `k > 0` cho thấy lợi thế đến từ **nhánh `k=0` và archive hai ngách** (`25%` điểm `5+` dùng `k > 0`, best dùng `k=0`). Kéo dài ngân sách `float64` lên `600s` cũng chưa tạo ra giao nhau (`exp2` `102.32` vs `104.03`, `cos` `101.31` vs `106.71`).
3. **Xác nhận tích cực của Amplifier đúng hai chế độ bản chất (Miền rộng & H3 Độ chính xác mở rộng):**
   - **Miền rộng `exp2_wide (0, 8]` (`10 seeds × 300s`):** `LadderGP-evolved` thắng rõ (`55.06` vs `51.57`, `p_Holm = 0.0057`, `100%` điểm `7+` dùng `k > 0`), **tự khám phá Scaling-and-Squaring zero-knowledge** đạt đỉnh `10.47` digits (`14 ops`), bám sát baseline người làm chuyên biệt `S&S (Minimax)` (`56.11`) trong khi 4 họ không co rút miền đều sụp đổ (`11.22–27.94`).
   - **Độ chính xác mở rộng `exp2` `106-bit double-double` (Ưu tiên 1 — H3, `5 seeds × 300s`, `K=6, cmax=16`):** Tháo bỏ trần nhiễu ULP `float64` giúp `LadderGP-evolved` vượt `FlatGP` tuyệt đối (`HV(7..16) = 128.03` vs `91.48`, `HV(11..16) = 89.88` vs `60.37`, `p = 0.0079`, **`delta = +1.000`**). Cả **5/5 seeds** giữ độ dốc ~`1.20 digits/op` xuyên qua trần `float64` đạt **`17.39` chữ số (`4.05e-18`) ở `15 ops`** (được kiểm chứng độc lập bằng `mpmath` 60 chữ số), trong khi `FlatGP` chững ở `11.50` chữ số.

---

## 1. Kiến trúc hệ thống & Quy ước phép toán

$$f_k(x; \theta, \beta) = A(\cdots A(C(x; \theta); \beta_1)\cdots; \beta_k), \qquad k \in \{0, \dots, K\}, \qquad \text{cost} = |C| + k \cdot |A|$$

- **Vòng tìm kiếm & Đánh giá (`laddergp/`):**
  - Biểu diễn DAG thẳng trên `{+, -, *, /, sqrt}` (`dag.py`), đếm nguyên từng phép toán, kèm peephole simplifier và `fold/unfold` trích xuất đuôi khuếch đại lặp.
  - **Vòng fit trong (`fitting.py`, `dd.py`):** Forward-mode analytical tangent Jacobian + Levenberg–Marquardt (`Moré x_scale="jac"`) + Lawson minimax reweighting (tắt được qua `--no-lawson`) + Vectorized Pull-back ($t = A^{-k}(g(x))$). Khi bật `--precision dd`, mọi ứng viên `< 1e-10` được tinh chỉnh bằng `dd_polish` (`106-bit double-double` QR/SVD) và đánh giá trên `unseen_test(100_001)` trong `double-double`.
  - **Vòng tiến hóa ngoài (`search.py`):** Tách `60%` luồng lõi `k=0`, lai ghép `(C, A)`, Auto-Ray Promotion, Dual-niche Archive (`V = test(4001)`), racing 2 tầng (`48 → 300` nút Chebyshev + log near-zero), và prime-field fingerprint chống trùng lặp cấu trúc.

---

## 2. Bộ 7/7 Hàm chuẩn miền gốc (`10 seeds × 300s`, `workers=8`, `K=4`, `LA=3`, `float64`)

| Target (Miền) | Lỗi | Cửa sổ | `LadderGP-evolved` Med (IQR) | `FlatGP (no-amp)` Med (IQR) | Paper HV* | `p_raw` | `p_Holm` (`m=7`) | Cliff's $\delta$ [95% CI] | Kết luận ($\alpha=0.05$) | Đỉnh Union Front (`evolved` vs `FlatGP`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`erf`** `(0.0005, 2]` | `abs` | `5..16` | **`59.57`** (57.98–62.45) | `54.94` (53.99–56.18) | `-` | `0.0091` | **`0.0273`** | `+0.700 [+0.26, +1.00]` | **`evolved (*)`** | `16op`: **8.14** vs `7.15` dig |
| **`exp2`** `(0.00025, 1]` | `rel` | `7..16` | `92.48` (86.01–105.97) | `92.96` (84.93–96.20) | `132.67` | `0.9097` | `0.9097` | `+0.040 [-0.48, +0.56]` | Hòa (`ns`) | `16op`: `13.47` vs `14op`: **14.56** |
| **`cos`** `[0, π/2]` | `abs` | `7..16` | `97.23` (90.03–101.74) | `100.34` (99.35–102.76) | `113.33` | `0.2730` | `0.5461` | `-0.300 [-0.78, +0.24]` | Hòa (`ns`) | `14op`: `13.29` vs `15op`: **14.89** |
| **`tanh`** `(0.00025, 1]` | `rel` | `7..16` | `76.67` (72.90–81.09) | **`87.50`** (84.46–108.28) | `-` | `0.0017` | **`0.0085`** | `-0.840 [-1.00, -0.52]` | `FlatGP (**)` | `12op`: `9.94` vs `15op`: **14.73** |
| **`log1p`** `(0.00025, 1]` | `rel` | `7..16` | `69.07` (65.96–72.45) | **`80.37`** (74.62–82.65) | `-` | `0.0028` | **`0.0113`** | `-0.800 [-1.00, -0.48]` | `FlatGP (*)` | `14op`: `9.36` vs `15op`: **11.68** |
| **`bessel`** `(0.00025, 1]` | `abs` | `6..16` | `65.68` (62.10–71.20) | **`94.30`** (87.37–104.84) | `123.67` | `0.0004` | **`0.0026`** | `-0.940 [-1.00, -0.76]` | `FlatGP (**)` | `16op`: `9.90` vs `14op`: **15.05** |
| **`airy`** `(0.00025, 1]` | `abs` | `10..20` | `15.98` (15.37–16.01) | **`20.37`** (19.81–21.57) | `-` | `0.0002` | **`0.0013`** | `-1.000 [-1.00, -1.00]` | `FlatGP (**)` | `18op`: `1.84` vs `20op`: **2.94** |

- **Tỷ lệ so với Paper ở `0.67 core-hours/seed`:** `LadderGP-evolved` đạt ~69.7% (`exp2`), ~85.8% (`cos`), ~53.1% (`bessel`) so với `Paper HV`. Riêng tại `11 ops` trên `cos`, `LadderGP-evolved` đạt `6.84e-13` (`12.17` digits), tương đương Paper `6.16e-13` (`12.21` digits).

---

## 3. Kiểm tra mở rộng ngân sách `300s → 600s` (`float64`, `K=4`, `cmax=16`)

| Target | Ngân sách | `N` | `LadderGP-evolved` Med (IQR) | `FlatGP (no-amp)` Med (IQR) | `p_raw` | Cliff's $\delta$ [95% CI] | Đỉnh Combined Front (`evolved` vs `FlatGP`) |
|---|---|---:|---:|---:|---:|---:|---|
| **`exp2`** (`7..16`) | `600s` (`1.33 ch`) | `5` | `102.32` (99.04–107.53) | `104.03` (103.08–119.68) | `0.3095` | `-0.440 [-1.00, +0.28]` | `12op`: `4.36e-14` (`13.36`) vs `16op`: `6.61e-16` (`15.18`) |
| **`cos`** (`7..16`) | `600s` (`1.33 ch`) | `3` | `101.31` (96.93–107.01) | `106.71` (95.12–112.61) | — | — | `13op`: `3.22e-14` (`13.49`) vs `16op`: `2.51e-15` (`14.60`) |

- Tăng gấp đôi ngân sách trong `float64` giúp cả hai tăng ~`+4..+10` HV, nhưng không xuất hiện điểm giao nhau mà `LadderGP-evolved` vượt `FlatGP` do hiệu ứng triệt tiêu làm tròn `float64` ở độ chính xác cao.

---

## 4. Wide-Domain Stress Test (`10 seeds × 300s`, `Holm m=2`, `float64`)

| Target & Miền | Cửa sổ | `LadderGP-evolved` Med (IQR) | `FlatGP (no-amp)` Med (IQR) | `p_raw` | `p_Holm` | Cliff's $\delta$ [95% CI] | Combined Front nổi bật (`evolved` vs `FlatGP`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`exp2_wide`** `(0, 8]` | `7..16` | **`55.06`** (53.91–59.89) | `51.57` (48.99–53.07) | `0.0036` | **`0.0057`** | `+0.780 [+0.42, +1.00]` | **`evolved (**)`**: `13–14 ops` đạt `3.37e-11` (**`10.47`** vs `7.25` dig ở `16 ops`) |
| **`cos_wide`** `[-π, π]` | `7..16` | `52.64` (50.62–54.46) | **`59.56`** (57.41–63.86) | `0.0028` | **`0.0057`** | `-0.800 [-1.00, -0.46]` | `FlatGP (**)`: `15 ops` đạt `1.57e-11` (**`10.80`** vs `16op`: `8.67` dig) |

*(Nếu gộp chung 9 phép thử Nhóm 2 + Nhóm 4 với `m=9`, cả `erf` `p_Holm=0.0273`, `exp2_wide` `0.0170` và `cos_wide` `0.0170` đều giữ ý nghĩa ở $\alpha=0.05$.)*

---

## 5. Ablation `LadderGP-seeded` (`--mode theory-guided`, ghép cặp `N=5 vs N=5` trên seeds `0..4`, `300s`)

| Target (`LA`) | `LadderGP-seeded` (`N=5`) | `LadderGP-evolved` (`N=5`, `0..4`) | `FlatGP` (`N=5`, `0..4`) | `p_raw` | `p_Holm` (`m=5`) | Cliff's $\delta$ [95% CI] | Diễn giải thận trọng |
|---|---:|---:|---:|---:|---:|---:|---|
| **`exp2`** (`LA=3`) | `82.11` (76.64–86.46) | `90.57` (87.23–108.17) | `84.44` (82.88–96.67) | `0.0952` | `0.3810` | `-0.680 [-1.00, -0.04]` | `ns`; xu hướng `evolved` nhỉnh hơn |
| **`cos`** (`LA=3`) | `87.45` (82.81–92.43) | `88.77` (87.90–100.09) | `99.83` (96.33–100.23) | `0.5476` | `1.0000` | `-0.280 [-1.00, +0.52]` | Hòa (`ns`) |
| **`tanh`** (`LA=4`) | `83.99` (83.98–84.08) | `76.60` (74.43–82.35) | `89.38` (85.16–120.03) | `0.2222` | `0.6667` | `+0.520 [-0.20, +1.00]` | Gợi ý giả thuyết rào cản `|A|>=4`, `ns` & `< FlatGP` |
| **`log1p`** (`LA=3`) | `58.47` (54.39–58.83) | `71.04` (69.22–72.92) | `81.18` (79.56–83.08) | `0.0556` | `0.2778` | `-0.760 [-1.00, -0.20]` | Gợi ý `evolved > seeded`, cần thêm seed |
| **`exp2_wide`** (`LA=3`) | `52.44` (51.07–61.87) | `54.92` (52.41–59.02) | `51.85` (47.19–52.68) | `0.8413` | `1.0000` | `-0.120 [-0.84, +0.68]` | Hòa (`ns`) |

---

## 6. Component Ablation (`19 runs`, ghép cặp `N=5 vs N=5` trên seeds `0..4`, `300s`, `workers=8`)

| Biến thể Ablation | Target | Cửa sổ | Full `LadderGP-evolved` (`N=5`) | Ablation Median (IQR) | Delta Median | `p_raw` | `p_Holm` (`m=19`) | Cliff's $\delta$ [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Powell (`--no-lm`)** | `exp2` | `7..16` | `90.57` (87.23–108.17) | **`47.61`** (46.09–48.82) | `-42.96` | **`0.0079`** | `0.1508` | `-1.000 [-1.00, -1.00]` |
| **Powell (`--no-lm`)** | `cos` | `7..16` | `88.77` (87.90–100.09) | **`29.57`** (26.86–32.09) | `-59.20` | **`0.0079`** | `0.1508` | `-1.000 [-1.00, -1.00]` |
| **Powell (`--no-lm`)** | `erf` | `5..16` | `59.91` (56.99–61.14) | **`27.24`** (27.21–30.16) | `-32.67` | **`0.0079`** | `0.1508` | `-1.000 [-1.00, -1.00]` |
| **Powell (`--no-lm`)** | `exp2_wide` | `7..16` | `54.92` (52.41–59.02) | **`22.38`** (21.25–22.70) | `-32.55` | **`0.0079`** | `0.1508` | `-1.000 [-1.00, -1.00]` |
| **No Lawson (`--no-lawson`)** | `exp2` | `7..16` | `90.57` | **`115.44`** (115.12–116.04) | `+24.87` | `0.0159` | `0.2381` | `+0.920 [+0.52, +1.00]` |
| **No Lawson (`--no-lawson`)** | `cos` | `7..16` | `88.77` | `105.01` (96.08–106.44) | `+16.24` | `0.1508` | `1.0000` | `+0.600 [-0.12, +1.00]` |
| **No Lawson (`--no-lawson`)** | `erf` | `5..16` | `59.91` | `61.35` (59.26–62.04) | `+1.44` | `0.4206` | `1.0000` | `+0.360 [-0.44, +1.00]` |
| **No Lawson (`--no-lawson`)** | `exp2_wide` | `7..16` | `54.92` | `56.63` (52.29–59.24) | `+1.71` | `1.0000` | `1.0000` | `-0.040 [-0.76, +0.76]` |
| **No Racing (`--no-race`)** | `exp2` / `cos` | `7..16` | `90.57` / `88.77` | **`115.74`** / `95.93` | `+25.17` / `+7.16` | `0.3095` / `0.6905` | `1.0000` | `+0.440` / `+0.200` |
| **No Racing (`--no-race`)** | `erf` / `exp2_wide` | `5..16` / `7..16` | `59.91` / `54.92` | `59.99` / `57.83` | `+0.08` / `+2.91` | `0.8413` / `0.4206` | `1.0000` | `+0.120` / `+0.360` |
| **No Fingerprint (`--no-fp`)** | `exp2` / `cos` | `7..16` | `90.57` / `88.77` | `98.75` / `94.62` | `+8.18` / `+5.85` | `1.0000` / `0.8413` | `1.0000` | `+0.040` / `+0.120` |
| **No Fingerprint (`--no-fp`)** | `erf` / `exp2_wide` | `5..16` / `7..16` | `59.91` / `54.92` | `57.42` / `57.52` | `-2.50` / `+2.60` | `0.8413` / `0.4206` | `1.0000` | `-0.120` / `+0.360` |
| **No Pull-back (`--no-pullback`)** | `exp2` / `cos` / `wide` | `7..16` | `90.57` / `88.77` / `54.92` | **`109.97`** / `91.11` / `57.74` | `+19.40` / `+2.34` / `+2.81` | `0.0556` / `1.0000` / `0.3095` | `0.7778`–`1.0000` | `+0.760` / `+0.040` / `+0.440` |

- **Kết luận:** (1) `LM` giải tích quyết định toàn bộ hiệu năng — bỏ `LM` khiến 100% cặp thử sụp đổ (`delta = -1.000` cả 4 hàm); (2) Trên ngân sách `300s`, tắt `Lawson` tăng mạnh thông lượng đánh giá (giúp `exp2` tăng từ `90.57` lên `115.44`, `p_raw = 0.0159`).

---

## 7. Thực nghiệm Ưu tiên 1 (H3): `exp2` Độ chính xác mở rộng `106-bit double-double`

*Cả `LadderGP-evolved` (`K=6, LA=3`) và `FlatGP (no-amp)` (`K=0`) chạy đối xứng `5 seeds × 300s`, `workers=8`, `cmax=16`, `--no-lawson --precision dd`. Chi tiết biểu đồ: [`exp2_dd_comparison.png`](exp2_dd_comparison.png).*

| Cửa sổ đánh giá | `LadderGP-evolved (dd)` | `FlatGP (no-amp, dd)` | `p_raw` | Cliff's $\delta$ [95% CI] | Chênh lệch | Tỷ lệ `ops >= 11` dùng `k > 0` |
|---|---:|---:|---:|---:|---:|:---:|
| `HV(7..16)` | **`128.03`** (128.03–128.03) | `91.48` (88.43–93.08) | **`0.0079`** | **`+1.000 [+1.00, +1.00]`** | **`+36.55`** | `22/22` (`100%`) vs `0/23` (`0%`) |
| `HV(11..16)` *(vùng H3 > 10 ops)* | **`89.88`** (89.88–89.88) | `60.37` (58.89–61.15) | **`0.0079`** | **`+1.000 [+1.00, +1.00]`** | **`+29.52`** | — |

| Ops | `LadderGP-evolved (dd)` Err (`dig`) | `FlatGP (dd)` Err (`dig`) | Chênh (`dig`) | `exp2_refit` (`mp60`) | Paper `f` (`f64` ref) |
|---:|---:|---:|---:|---:|---:|
| `7` | `1.97e-08` (`7.71`) | `1.97e-08` (`7.71`) | `-0.00` | `5.64e-10` (`9.25`) | `8.39e-10` (`9.08`) |
| `8` | `1.23e-09` (`8.91`) | `1.54e-08` (`7.81`) | `+1.10` | `8.94e-12` (`11.05`) | `1.33e-11` (`10.88`) |
| `9` | `6.88e-11` (`10.16`) | `4.67e-10` (`9.33`) | `+0.83` | `1.40e-13` (`12.85`) | `2.10e-13` (`12.68`) |
| `10` | `4.30e-12` (`11.37`) | `4.64e-10` (`9.33`) | `+2.03` | `7.41e-15` (`14.13`) | `5.11e-15` (`14.29`) |
| `11` | `2.69e-13` (**`12.57`**) | `1.36e-10` (`9.87`) | **`+2.70`** | `2.33e-16` (`15.63`) | `-` |
| `12` | `1.68e-14` (**`13.78`**) | `7.00e-11` (`10.15`) | **`+3.62`** | `3.65e-18` (`17.44`) | `-` |
| `13` | `1.05e-15` (**`14.98`**) | `3.21e-12` (`11.49`) | **`+3.49`** | `5.70e-20` (`19.24`) | `-` |
| `14` | `6.56e-17` (**`16.18`**) | `3.18e-12` (`11.50`) | **`+4.69`** | `8.91e-22` (`21.05`) | `-` |
| `15` | **`4.05e-18` (`17.39`)** | `-` | — | `-` | `-` |

- **Kiểm chứng độc lập (`mpmath` 60 chữ số trên `2,000` điểm):** Cả `5/5` seeds (`seed 0..4`) của `LadderGP-evolved (dd)` đều đạt `17.39` chữ số ở `15–16` ops. Chương trình `15` ops của `seed 0` (`|C|=5` 4 hằng số, `amp(y)=y^4`, `k=5` $\Rightarrow y^{1024}$) đạt `max_rel = 4.052992e-18` (`17.392` digits), tự khám phá đúng phân thức liên tục Bernoulli $\frac{1}{e^u - 1} \approx \frac{1}{u} - \frac{1}{2} + \frac{u}{12}$ với `c4/c2 = 0.0006769015435155717` khớp $\ln(2)/1024$ tới **16 chữ số**. `FlatGP` đánh giá nhiều gấp ~3 lần (`26.8k–29.9k` vs `7.5k–10.1k` children/seed) nhưng không seed nào vượt `11.50` chữ số.

---

## 8. Đối chiếu 5 họ Baseline Người Làm & Taxonomy toàn dự án (`baseline/`)

*Nguồn chi tiết: [`../baseline/results/HUMAN_BASELINES_SUMMARY.md`](../baseline/results/HUMAN_BASELINES_SUMMARY.md), [`../baseline/taxonomy.py`](../baseline/taxonomy.py). Mọi baseline cổ điển được dựng thành DAG `laddergp.dag.Prog` trên `{+, -, *, /, sqrt}` và đánh giá trên `unseen_test(100_001)`.*

| Target (cửa sổ) | Poly Minimax | Padé `[L/M]` | Rational Minimax | Continued Frac | S&S (Padé) | S&S (Minimax) | `LadderGP-evolved` Med / Union | `FlatGP (no-amp)` Med / Union | Paper HV* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`exp2`** (`7..16`) | `70.24` | `67.80` | `81.77` | `79.41` | `74.05` | **`95.86`** | `92.48 / 113.43` | `92.96 / 120.31` | `132.67` |
| **`cos`** (`7..16`) | `85.10` | `66.47` | `86.56` | `49.66` | `64.01` | `82.10` | `97.23 / 110.78` | **`100.34 / 112.13`** | `113.33` |
| **`erf`** (`5..16`) | `43.89` | `31.91` | `51.88` | `29.66` | `-` | `-` | **`59.57 / 71.52`** | `54.94 / 62.17` | `-` |
| **`tanh`** (`7..16`) | `54.86` | `73.69` | **`96.79`** | `84.37` | `54.93` | `70.54` | `76.67 / 92.78` | `87.50 / 123.91` | `-` |
| **`log1p`** (`7..16`) | `48.39` | `36.09` | `69.99` | `29.91` | `28.84†` | `33.74†` | `69.07 / 81.34` | **`80.37 / 90.54`** | `-` |
| **`bessel`** (`6..16`) | `90.27` | `81.90` | **`95.87`** | `63.35` | `-` | `-` | `65.68 / 88.90` | `94.30 / 122.95` | `123.67` |
| **`airy`** (`10..20`) | `13.48` | `3.46` | `12.02` | `3.11` | `-` | `-` | `15.98 / 17.37` | **`20.37 / 23.85`** | `-` |
| **`exp2_wide`** (`7..16`) | `22.20` | `11.22` | `27.94` | `12.09` | `34.38` | **`56.11`** | `55.06 / 77.05` | `51.57 / 56.60` | `-` |
| **`cos_wide`** (`7..16`) | **`60.05`** | `30.94` | `56.13` | `7.93` | `49.72` | `57.92` | `52.64 / 65.06` | `59.56 / 73.95` | `-` |

- **Phát hiện đối chiếu người làm:** Trên `exp2_wide (0, 8]`, cả 4 họ cổ điển không co rút miền đều sụp đổ (`11.22–27.94`), trong khi `LadderGP-evolved` (`55.06` median / `77.05` union) tự khám phá *Scaling-and-Squaring* zero-knowledge sánh ngang `S&S (Minimax)` (`56.11`). Trên `erf` và `airy`, GP vượt toàn bộ các họ đa thức/hữu tỉ cổ điển. *(† `log1p` S&S dùng `sqrt(1+x)-1` ngoài tập toán tử mặc định của `log1p`.)*
- **Trạng thái Taxonomy (`baseline/taxonomy.py`):**
  - *Đã hoàn tất (`11` mục):* `flatgp_noamp`, `laddergp_seeded`, `an0_published`, `table1_exp2_refit`, `table2_cos_ladder`, 5 họ Human Baselines (`poly_minimax`, `pade`, `rational_minimax`, `continued_fraction`, `scaling_squaring`), và `component_ablations` (19 runs).
  - *Chưa chạy (`1` mục — Ưu tiên 2):* `external_sr` (`AutoNumerics-Zero` search gốc, `PySR`, `Operon` cùng ngân sách `300s`).

---

## 9. Tham chiếu Literature (`AutoNumerics-Zero` 23 chương trình, `Table 1`, `Table 2`)

1. **`python -m laddergp paper` (Tái đánh giá 23 chương trình Appendix D dưới giao thức `V = test(4001)`):**
   - `exp2` (`9` chương trình, `2..10 ops`): `4.14e-02` (`1.38`) $\to$ `4.89e-15` (`14.31` `f64` / `14.45` `mp60`), `HV(2..16) = 152.21`.
   - `cos` (`6` chương trình, `7..17 ops`): `2.40e-08` (`7.62`) $\to$ `1.11e-16` (`15.95` `f64` / `16.55` `mp60`), `HV(7..16) = 113.34`.
   - `bessel` (`6` chương trình, `6..11 ops`): `3.78e-06` (`5.42`) $\to$ `2.37e-14` (`13.63`), `HV(6..16) = 123.70`.
   - `erf` (`1` điểm `5 ops`): `4.65e-03` (`2.33`); `airy` (`1` điểm `19 ops`): `6.55e-05` (`4.18`).
2. **`python -m laddergp table2` (`cos` trên `[0, π/2]`, `4,001` điểm `float64`):**
   - Thang thủ công (`m=2..5, k=1`): `2.4e-06` (`7 ops`), `6.9e-09` (`9 ops`), `1.2e-11` (`11 ops`), `1.4e-14` (`13 ops`) — vượt đa thức cùng chi phí (`6.7e-06` $\to$ `7.5e-13`) nhưng ở `7..11` ops vẫn kém chương trình tiến hóa của Paper (`2.4e-08` $\to$ `6.1e-13`).

---

## 10. Chẩn đoán cơ chế `k > 0`, Chứng minh Interval + ULP & Lộ trình GECCO 2027

1. **Chẩn đoán `k > 0` (`probe 1 seed × 25s`, `LadderGP-evolved`):** Trong cửa sổ `cmin+`, `exp2`, `exp2_wide`, `cos`, `cos_wide`, `airy` dùng `k > 0` ở **`100%`** điểm Pareto (pull-back `80%–88%` trên `exp2/cos`); ngược lại `tanh` là `0/5` (`0%`), `bessel` `0/1` (`0%`), `log1p` `3/7` (`42.9%`), và `erf` chỉ `1/4` (`25.0%`, toàn front `1/9 = 11.1%`, pull-back `9.4%`, best dùng `k=0`).
2. **Kiểm chứng Taylor Model bậc 6 (`mpmath.iv`, `dps=50`) & `float64` ULP ([`../scripts/certify_programs.py`](../scripts/certify_programs.py)):**

| Chương trình kiểm chứng | `f64` Unseen `E_U` (`digits`) | Max ULP (`float64`) | Không cực điểm (`IV`) | Cận Proof IV (`digits`) |
|---|---:|---:|:---:|---:|
| Paper `exp2` (`10 ops`) | `5.11e-15` (`14.29`) | `24 ulp(f)` | Có | `8.09e-12` (`11.09`) |
| Paper `cos` (`11 ops` / `13 ops`) | `6.16e-13` / `1.44e-13` | `2.77e3` / `6.47e2 ulp(1)` | Có | `6.19e-13` (`12.21`) / `1.44e-13` (`12.84`) |
| Paper `erf` (`5 ops`) | `4.65e-03` (`2.33`) | `2.09e13 ulp(1)` | Có | `4.65e-03` (`2.33`) |
| `LadderGP-evolved` `exp2` (`15 ops`) / `exp2_wide` (`13 ops`) | `1.42e-10` (`9.85`) / `5.58e-06` (`5.25`) | `1.26e6` / `4.43e10 ulp(f)` | Có | `1.43e-10` (`9.85`) / `6.20e-03` (`2.21`) |
| `LadderGP-evolved` `cos` (`16 ops`) / `cos_wide` (`15 ops`) | `9.24e-08` (`7.03`) / `2.47e-06` (`5.61`) | `4.16e8` / `1.11e10 ulp(1)` | Có | `9.24e-08` (`7.03`) / `2.48e-06` (`5.60`) |
| `LadderGP-evolved` `erf` (`12 ops`, `k=0`) / `tanh` (`13 ops`, `k=0`) | `2.82e-04` (`3.55`) / `1.28e-04` (`3.89`) | `1.27e12 ulp(1)` / `9.75e11 ulp(f)` | Có | `2.83e-04` (`3.55`) / `1.28e-04` (`3.89`) |
| `LadderGP-evolved` `log1p` (`16 ops`, `|C|=10, |A|=3, k=2`) | `1.63e-05` (`4.79`) | `1.39e11 ulp(f)` | **Không (POLE/FAIL)** | `-` |

3. **Việc còn lại (Ưu tiên 2 trước khi nộp bài):** (a) Baseline ngoài cùng ngân sách (`AutoNumerics-Zero` gốc, `PySR`, `Operon`) & đường cong HV theo thời gian (`60–1200s`); (b) Chứng minh interval arithmetic cho chương trình `exp2 dd` `15 ops` (`17.39` digits) & nhánh `sqrt` (`bessel`, `airy`); (c) Mở rộng `LadderGP-seeded` lên `N=10` seeds và thử *Input-Reduction Ladder* cho miền rộng (`cos_wide`).
