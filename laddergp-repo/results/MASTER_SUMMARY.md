# LADDERGP — BÁO CÁO MASTER TỔNG HỢP TOÀN BỘ DỰ ÁN (GECCO 2027)

> **Tài liệu hợp nhất duy nhất (Single Source of Truth):** Tổng hợp toàn bộ thực nghiệm, phân tích thống kê, cơ chế, chứng minh interval chặt (`mpmath.iv`), baseline người làm, đối chiếu bài báo gốc và kế hoạch hoàn thiện cho bài **GECCO 2027** (hạn tóm tắt `18/01/2027`, bản đầy đủ `25/01/2027`).
>
> - **Thuật ngữ chuẩn hóa:**
>   - **`LadderGP-evolved`** (`--mode zero-knowledge`): kiến trúc LadderGP đầy đủ có amplifier tiến hóa $A$, phân bổ `60%` luồng lõi $k=0$ và `40%` luồng khuếch đại $k>0$ *(không đánh đồng với baseline zero-knowledge của AutoNumerics-Zero)*.
>   - **`FlatGP (no-amp)`** (`--no-amp`): baseline chỉ chạy lõi $C$ ($k=0$, tắt hoàn toàn `amp`/`fold`/promotion), nhưng **dùng chung chính xác cùng `Dual-niche Archive` (đa thức vs hữu tỉ), chọn elite 50/50, Jacobian giải tích + LM/Lawson, racing 2 tầng và fingerprint** như `LadderGP-evolved`.
>   - **`LadderGP-seeded`** (`--mode theory-guided`): khởi tạo có định hướng công thức lặp giải tích $A$ với hằng số tự do.
> - **Giao thức đo lường & Kiểm định:** Toàn bộ `HV(cmin..cmax)` và `digits = -log10(E_U)` tính trên tập kiểm tra độc lập `unseen_test(100_001)`. Kiểm định dùng **Mann–Whitney U (two-sided)**, hiệu chỉnh **Holm–Bonferroni**, kèm **Cliff's $\delta$** và **Bootstrap 95% CI** ($B=4000$). Ngân sách chuẩn: `300s × 8 workers = 0.67 core-hours/seed`.
> - **Cửa sổ `Paper exp2` & Baselines:** Chỉ tính `Paper HV` trên hàm có front đa điểm: cửa sổ cao **`HV(7..16)`** (`exp2`: `132.67`, `cos`: `113.33`, `bessel`: `123.67`); khi xét toàn dải **`HV(2..16)`** trên `test(4001)`, Paper `exp2` đạt **`152.21`**. Bỏ `Paper HV` trên `erf` (1 điểm `5 ops`) và `airy` (1 điểm `19 ops`).

---

## Tóm tắt định vị bài báo (Calibrated Summary)

1. **Định vị trung tâm:** Trên miền hẹp trong `float64`, chiến lược tiến hóa phẳng không amplifier (`FlatGP` / Padé-hữu tỉ) là đủ và hiệu quả hơn; **amplifier tiến hóa chỉ phát huy ưu thế rõ rệt khi bài toán vượt xa ngưỡng ~16 chữ số (`exp2 dd`) hoặc trải rộng miền**:
   - **Độ chính xác mở rộng `exp2` `106-bit double-double` (Ưu tiên 1 + Đường cong `60s–1200s` — H3):** Tại `300s (K=6)`, `LadderGP-evolved` vượt `FlatGP` tuyệt đối `5/5` seeds (`128.03` vs `91.48`, `p = 0.0079`, `delta = +1.000`), tự tái tạo Bernoulli $\frac{1}{u}-\frac{1}{2}+\frac{u}{12} + y^{1024}$ (`17.39` digits, `IV <= 4.104e-18`). Mở rộng lên **`1200s (K=7)`**, `evolved` tiếp tục thắng tại `1200s` (`131.60` vs `127.73`, `p = 0.0317`, `delta = +0.840`) và **`3/5` seeds tự phát hiện `y^2048` (qua 2 cách gấp `y²·(y⁴)^5` và `y⁴·(y⁸)^3`) vọt lên `18.55` chữ số (`2.80e-19`, chứng minh chặt `IV <= 2.816e-19..2.850e-19`)** tại `16 ops` (`29/29` điểm `ops >= 11` dùng `k > 0`), trong khi `FlatGP (dd)` dừng ở `15.33–16.08` chữ số. Ngược lại, trên **`cos` `106-bit dd` (`300s`)**, hai bên hòa (`103.73` vs `103.47`, `p = 0.8413`, `FlatGP` đạt `15.98` digits ở `16 ops`) vì tới `16 ops`, sai số `cos` vẫn nằm vừa chạm ngưỡng `16` chữ số chưa cần amplifier sâu (`k > 0` chỉ `9/21` ở `11+`).
   - **Miền rộng `exp2_wide (0, 8]`:** `LadderGP-evolved` (`55.06` median) thắng `FlatGP` (`51.57`, `p_Holm = 0.0057`), **tự phát hiện lại cơ chế *Scaling-and-Squaring*** sánh ngang baseline người làm `S&S (Minimax)` (`56.11`), trong khi 4 họ không co rút miền đều sụp đổ (`11.22–27.94`).
2. **Kết quả âm đo đạc cẩn thận trên miền hẹp `float64`:** Trên `4/7` hàm chuẩn (`tanh`, `log1p`, `bessel`, `airy`), `FlatGP (no-amp)` thắng có ý nghĩa (`p_Holm <= 0.0113`), hòa trên `exp2` và `cos` (kể cả ở `600s` và `cos dd`). Chiến thắng trên `erf` (`p_Holm = 0.0273`) tại `300s` sử dụng cả hai ngách: thống kê đầy đủ `N=10` cho thấy ở `300s`, `erf` dùng `k > 0` ở **`48.4%–59.6%`** điểm `5+` (`9/10`–`10/10` đỉnh `k > 0`, certified `8.53` digits), khác với lượt `probe 25s` ban đầu chỉ dùng `25%`.
3. **Vai trò từng thành phần (`Component Ablation`, đủ `N=10` trên cả 19 cấu hình):** Chỉ **Jacobian giải tích + `LM`** được chứng minh là thiết yếu trên cả `4/4` hàm (`p_Holm (m=19) = 0.0035`, `delta = -1.000`). Trái lại, tắt `Lawson` trên `exp2` làm **tăng có ý nghĩa** HV từ `92.48` lên **`115.11`** (`p_Holm = 0.0256`, `delta = +0.840`) do tăng thông lượng — lý giải thực nghiệm cho việc dùng `--no-lawson` ở thử nghiệm `dd`. `Racing`, `Pull-back` và `Fingerprint` không tạo khác biệt có ý nghĩa sau hiệu chỉnh (`p_Holm >= 0.3605`), nên bài báo **không khẳng định** chúng là đóng góp hiệu năng ở ngân sách `300s`.
4. **Đối chứng Baseline ngoài & Tìm kiếm cổ điển cùng ngân sách (`300s × 8 workers`, `5 seeds`, `4` hàm tiêu biểu):** Cả `LadderGP-evolved` và `FlatGP (no-amp)` đều vượt tuyệt đối trên `5/5` seeds (`Cliff's delta = +1.000 [+1.00, +1.00]`, `p_raw = 0.0079`, `p_Holm = 0.0317` trên mỗi suite 4 hàm / `0.0952` gộp `m=12` ở `N=5`) trước **`AN0-CMAES (k=0)`** (`HV = 10.27–29.25`, đỉnh `1.56–3.22` chữ số vì tìm kiếm không gradient làm nghẽn thông lượng) và **`PyOperon`** (`float32` + cây biểu thức, không DAG chia sẻ/amplifier, kể cả sau khi polish bằng `float64 LM/Lawson`: `18.94–65.10`, đỉnh `4.46–8.88` chữ số).

---

## 1. Kiến trúc hệ thống & Quy ước phép toán

$$f_k(x; \theta, \beta) = A(\cdots A(C(x; \theta); \beta_1)\cdots; \beta_k), \qquad k \in \{0, \dots, K\}, \qquad \text{cost} = |C| + k \cdot |A|$$

- **Biểu diễn & Động cơ (`laddergp/`):** DAG thẳng trên `{+, -, *, /, sqrt}` (`dag.py`), forward-mode analytical tangent Jacobian + LM (`Moré x_scale="jac"`) + Lawson + Vectorized Pull-back (`fitting.py`), 106-bit `double-double` `dd_polish` QR/SVD cho ứng viên `< 1e-10` khi bật `--precision dd` (`dd.py`), cùng `Dual-niche Archive` (đa thức vs hữu tỉ), racing `48 → 300`, và fingerprint (`search.py`).

---

## 2. Bộ 7/7 Hàm chuẩn miền gốc (`10 seeds × 300s`, `workers=8`, `K=4`, `LA=3`, `float64`)

| Target (Miền) | Lỗi | Cửa sổ | `LadderGP-evolved` Med (IQR) | `FlatGP (no-amp)` Med (IQR) | Paper `HV`* | `p_raw` | `p_Holm` (`m=7`) | Cliff's $\delta$ [95% CI] | Kết luận ($\alpha=0.05$) | Đỉnh Union Front (`evolved` vs `FlatGP`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`erf`** `(0.0005, 2]` | `abs` | `5..16` | **`59.57`** (57.98–62.45) | `54.94` (53.99–56.18) | `-` | `0.0091` | **`0.0273`** | `+0.700 [+0.26, +1.00]` | **`evolved (*)`** | `16op`: **8.14** vs `7.15` dig |
| **`exp2`** `(0.00025, 1]` | `rel` | `7..16` | `92.48` (86.01–105.97) | `92.96` (84.93–96.20) | `132.67` | `0.9097` | `0.9097` | `+0.040 [-0.48, +0.56]` | Hòa (`ns`) | `16op`: `13.47` vs `14op`: **14.56** |
| **`cos`** `[0, π/2]` | `abs` | `7..16` | `97.23` (90.03–101.74) | `100.34` (99.35–102.76) | `113.33` | `0.2730` | `0.5461` | `-0.300 [-0.78, +0.24]` | Hòa (`ns`) | `14op`: `13.29` vs `15op`: **14.89** |
| **`tanh`** `(0.00025, 1]` | `rel` | `7..16` | `76.67` (72.90–81.09) | **`87.50`** (84.46–108.28) | `-` | `0.0017` | **`0.0085`** | `-0.840 [-1.00, -0.52]` | `FlatGP (**)` | `12op`: `9.94` vs `15op`: **14.73** |
| **`log1p`** `(0.00025, 1]` | `rel` | `7..16` | `69.07` (65.96–72.45) | **`80.37`** (74.62–82.65) | `-` | `0.0028` | **`0.0113`** | `-0.800 [-1.00, -0.48]` | `FlatGP (*)` | `14op`: `9.36` vs `15op`: **11.68** |
| **`bessel`** `(0.00025, 1]` | `abs` | `6..16` | `65.68` (62.10–71.20) | **`94.30`** (87.37–104.84) | `123.67` | `0.0004` | **`0.0026`** | `-0.940 [-1.00, -0.76]` | `FlatGP (**)` | `16op`: `9.90` vs `14op`: **15.05** |
| **`airy`** `(0.00025, 1]` | `abs` | `10..20` | `15.98` (15.37–16.01) | **`20.37`** (19.81–21.57) | `-` | `0.0002` | **`0.0013`** | `-1.000 [-1.00, -1.00]` | `FlatGP (**)` | `18op`: `1.84` vs `20op`: **2.94** |

- **Tỷ lệ so với Paper tại `0.67 core-hours/seed`:** Đạt ~69.7% (`exp2`), ~85.8% (`cos`), ~53.1% (`bessel`) so với `Paper HV(cmin..16)`. Tại `11 ops` trên `cos`, `LadderGP-evolved` đạt `6.84e-13` (`12.17` digits), tương đương Paper `6.16e-13` (`12.21` digits).

---

## 3. Mở rộng ngân sách `300s → 600s` & Wide-Domain Stress Test (`float64`)

| Thử nghiệm & Miền | Ngân sách (`N`) | `LadderGP-evolved` Med (IQR) | `FlatGP (no-amp)` Med (IQR) | `p_raw` / `p_Holm` | Cliff's $\delta$ [95% CI] | Combined Front nổi bật (`evolved` vs `FlatGP`) |
|---|---|---:|---:|---:|---:|---|
| **`exp2`** `(0.00025, 1]` (`7..16`) | `600s` (`N=5`) | `102.32` (99.04–107.53) | `104.03` (103.08–119.68) | `0.3095` / `-` | `-0.440 [-1.00, +0.28]` | `12op`: `13.36` vs `16op`: `15.18` (không giao nhau ở f64) |
| **`cos`** `[0, π/2]` (`7..16`) | `600s` (`N=3`) | `101.31` (96.93–107.01) | `106.71` (95.12–112.61) | `-` | `-` | `13op`: `3.22e-14 (13.49)` vs `16op`: `14.60` |
| **`exp2_wide`** `(0, 8]` (`7..16`) | `300s` (`N=10`) | **`55.06`** (53.91–59.89) | `51.57` (48.99–53.07) | `0.0036` / **`0.0057`** | `+0.780 [+0.42, +1.00]` | **`evolved (**)`**: `13–14op` đạt `3.37e-11` (`10.47` vs `7.25` dig) |
| **`cos_wide`** `[-π, π]` (`7..16`) | `300s` (`N=10`) | `52.64` (50.62–54.46) | **`59.56`** (57.41–63.86) | `0.0028` / **`0.0057`** | `-0.800 [-1.00, -0.46]` | `FlatGP (**)`: `15op` đạt `1.57e-11` (`10.80` vs `8.67` dig) |

---

## 4. Ablation `LadderGP-seeded` (`N=5 vs N=5`) & Component Ablation (`19 runs`, `N=5 vs N=5`)

### 4.1. Ablation `LadderGP-seeded` (`--mode theory-guided`, seeds `0..4`, `300s`)

| Target (`LA`) | `LadderGP-seeded` (`N=5`) | `LadderGP-evolved` (`N=5`) | `FlatGP` (`N=5`) | `p_raw` | `p_Holm` (`m=5`) | Cliff's $\delta$ [95% CI] | Diễn giải thận trọng |
|---|---:|---:|---:|---:|---:|---:|---|
| **`exp2`** (`LA=3`) | `82.11` (76.64–86.46) | `90.57` (87.23–108.17) | `84.44` (82.88–96.67) | `0.0952` | `0.3810` | `-0.680 [-1.00, -0.04]` | `ns` |
| **`cos`** (`LA=3`) | `87.45` (82.81–92.43) | `88.77` (87.90–100.09) | `99.83` (96.33–100.23) | `0.5476` | `1.0000` | `-0.280 [-1.00, +0.52]` | Hòa (`ns`) |
| **`tanh`** (`LA=4`) | `83.99` (83.98–84.08) | `76.60` (74.43–82.35) | `89.38` (85.16–120.03) | `0.2222` | `0.6667` | `+0.520 [-0.20, +1.00]` | Gợi ý giả thuyết `|A|>=4`, `ns` & `< FlatGP` |
| **`log1p`** (`LA=3`) | `58.47` (54.39–58.83) | `71.04` (69.22–72.92) | `81.18` (79.56–83.08) | `0.0556` | `0.2778` | `-0.760 [-1.00, -0.20]` | Gợi ý `evolved > seeded` |
| **`exp2_wide`** (`LA=3`) | `52.44` (51.07–61.87) | `54.92` (52.41–59.02) | `51.85` (47.19–52.68) | `0.8413` | `1.0000` | `-0.120 [-0.84, +0.68]` | Hòa (`ns`) |

### 4.2. Component Ablation (`19 runs × N=10 seeds × 300s`, Holm `m=19` & Phase 1 `m=8`)

| Biến thể Ablation | Target | Full (`N=10`) | Ablation Median (IQR) | Delta Med | `p_raw` | `p_Holm` (`m=19`) | Cliff's $\delta$ [95% CI] |
|---|---|---:|---:|---:|---:|---:|---|
| **Powell (`--no-lm`)** | `exp2` | `92.48` (86.01–105.97) | **`49.10`** (47.29–51.17) | `-43.38` | `0.0002` | **`0.0035`** | `-1.000 [-1.00, -1.00]` |
| **Powell (`--no-lm`)** | `exp2_wide` | `55.06` (53.91–59.89) | **`23.90`** (21.85–26.15) | `-31.16` | `0.0002` | **`0.0035`** | `-1.000 [-1.00, -1.00]` |
| **Powell (`--no-lm`)** | `cos` | `97.23` (90.03–101.74) | **`34.41`** (30.20–38.13) | `-62.82` | `0.0002` | **`0.0035`** | `-1.000 [-1.00, -1.00]` |
| **Powell (`--no-lm`)** | `erf` | `59.57` (57.98–62.45) | **`28.92`** (27.53–33.50) | `-30.64` | `0.0002` | **`0.0035`** | `-1.000 [-1.00, -1.00]` |
| **No Lawson (`--no-lawson`)** | **`exp2`** | `92.48` (86.01–105.97) | **`115.11`** (110.87–115.89) | **`+22.64`** | `0.0017` | **`0.0256`** *(P1: `0.0102`)* | **`+0.840 [+0.52, +1.00]`** |
| **No Lawson (`--no-lawson`)** | `exp2_wide` / `cos` / `erf` | `55.06 / 97.23 / 59.57` | `62.49 / 102.62 / 65.78` | `+7.43 / +5.38 / +6.21` | `0.089..0.427` | `1.0000` | `+0.220 .. +0.460` |
| **No Racing (`--no-race`)** | `exp2` / `wide` / `cos` / `erf` | `92.48 / 55.06 / 97.23 / 59.57` | `113.33 / 59.80 / 94.17 / 58.54` | `+20.86 / +4.74 / -3.06 / -1.03` | `0.026..0.623` | `0.3605..1.0` | `+0.60 (`exp2`) .. -0.22` |
| **No Pull-back (`--no-pullback`)** | `exp2` / `wide` / `cos` | `92.48 / 55.06 / 97.23` | `111.06 / 55.45 / 89.85` | `+18.58 / +0.39 / -7.39` | `0.026..0.734` | `0.3605..1.0` | `+0.60 (`exp2`) .. -0.30` |
| **No Fingerprint (`--no-fp`)** | `exp2` / `wide` / `cos` / `erf` | `92.48 / 55.06 / 97.23 / 59.57` | `96.51 / 60.90 / 94.25 / 57.06` | `+4.03 / +5.84 / -2.99 / -2.50` | `0.104..0.623` | `1.0000` | `-0.340 .. +0.440` |

---

## 5. Thực nghiệm Ưu tiên 1 (H3): `exp2` Độ chính xác mở rộng `106-bit double-double`

> **Lưu ý công bằng chi phí:** Một phép toán `double-double` (`106-bit`) tốn nhiều phép toán `float64` phần cứng bên dưới (~`10–20×` chi phí thực thi), nên trục `ops` trong thí nghiệm này đo **độ phức tạp cấu trúc biểu thức/hằng số** (công bằng giữa `LadderGP-evolved` và `FlatGP` khi cả hai chạy cùng chế độ `--precision dd --no-lawson`), đồng thời báo cáo cả **lỗi thực/`dd` lẫn lỗi `float64` thực thi** của cùng chương trình.

*Cấu hình: `5 seeds × 300s`, `workers=8`, `K=6`, `LA=3`, `cmax=16`, `--no-lawson --precision dd`. Biểu đồ: [`exp2_dd_comparison.png`](exp2_dd_comparison.png).*

| Cửa sổ đánh giá | `LadderGP-evolved (dd)` | `FlatGP (no-amp, dd)` | `p_raw` | Cliff's $\delta$ [95% CI] | Chênh lệch | Tỷ lệ `ops >= 11` dùng `k > 0` |
|---|---:|---:|---:|---:|---:|:---:|
| `HV(7..16)` | **`128.03`** (128.03–128.03) | `91.48` (88.43–93.08) | **`0.0079`** | **`+1.000 [+1.00, +1.00]`** | **`+36.55`** | `22/22` (`100%`) vs `0/23` (`0%`) |
| `HV(11..16)` *(vùng H3 > 10 ops)* | **`89.88`** (89.88–89.88) | `60.37` (58.89–61.15) | **`0.0079`** | **`+1.000 [+1.00, +1.00]`** | **`+29.52`** | — |

| Ops | `LadderGP-evolved (dd)` Real/dd (`dig`) | `FlatGP (dd)` Real/dd (`dig`) | `LadderGP-evolved` (`f64` 10s ref) | `exp2_refit` (`mp60`, 7-op core + `y^2`) |
|---:|---:|---:|---:|---:|
| `7` | `1.97e-08` (`7.71`) | `1.97e-08` (`7.71`) | `1.73e-08` (`7.76`) | `5.64e-10` (`9.25`) |
| `10` | `4.30e-12` (`11.37`) | `4.64e-10` (`9.33`) | `4.21e-12` (`11.38`) | `7.41e-15` (`14.13`) |
| `11` | `2.69e-13` (**`12.57`**) | `1.36e-10` (`9.87`) | `7.22e-12` (`11.14`) | `2.33e-16` (`15.63`) |
| `12` | `1.68e-14` (**`13.78`**) | `7.00e-11` (`10.15`) | `2.74e-13` (`12.56`) | `3.65e-18` (`17.44`) |
| `13` | `1.05e-15` (**`14.98`**) | `3.21e-12` (`11.49`) | `-` | `5.70e-20` (`19.24`) |
| `14` | `6.56e-17` (**`16.18`**) | `3.18e-12` (`11.50`) | `5.25e-14` (`13.28`) | `8.91e-22` (`21.05`) |
| `15` | **`4.05e-18` (`17.39`)** *(f64 cùng AST: `12.68`)* | `-` | `4.54e-14` (`13.34`) | `-` |

- **Giải thích hội tụ 5/5 seeds (`IQR = 128.03–128.03`):** Cả 5 seeds tiến hóa ra **5 biểu thức AST/tham số hóa khác nhau hoàn toàn** (`seed 0`: `c4/(c2/x + c3 + x) - c1`; `seed 1`: dạng nhân tử `6`-op `c2/((c4 + c2/x)*c3 + x) - c1`; `seed 2`: đảo dấu `c4 + c3/(c1 - c2/x - x)`; `seed 3`: đảo thứ tự + thêm điểm `12, 14 ops`; `seed 4`: nhân đôi biến `2x` `6`-op), nhưng tất cả đều hội tụ về cùng họ phân thức liên tục Bernoulli $\frac{1}{u} - \frac{1}{2} + \frac{u}{12}$ + $y^{1024}$ (`amp=y^4, k=5`, `c4/c2 = ln(2)/1024` đúng 16 chữ số). Tập `HV` là `[118.09, 128.03, 128.03, 128.03, 130.44]`, ba seed đạt `128.03` vì đều phủ đúng cùng dãy độ chính xác tối ưu tại các bậc `7, 8, 9, 10, 11, 13, 15`.
- **Chẩn đoán khoảng cách `4.9` chữ số so với cấu trúc làm tay (`16.18` vs `21.05` ở `14 ops`):** Khi chạy trực tiếp `dd_polish` trên lõi `7`-op đối xứng `u = x + c3/x; g = c4/(c2 + c1/u + u) - c5` (`5` hằng số, `amp=y^2`) ngay từ các hằng số làm tròn `float64` của `closed_form(k)`, `dd_polish` lập tức đạt `14.48` (`10 ops`), `16.09` (`11`), `17.55` (`12`), `19.23` (`13`), **`21.13` (`14 ops`, `k=7`)**. Điều này khẳng định **`dd_polish` không phải nút thắt** — khoảng cách `~4.9` chữ số thuần túy đến từ việc tìm kiếm chưa lắp ghép được cấu trúc tái sử dụng biến `u` (`7 ops`, `5` hằng số) và bị giới hạn `--K 6` (trong khi `14 ops` của `Table 1` cần `k=7`).

### 5.2. Đường cong HV theo thời gian (`exp2` `106-bit dd`, `60s–1200s`, `K=7`) & Đối chứng `cos` `dd` (`300s`)

*Nguồn chi tiết: [`SUMMARY_EXP2_DD_CURVE.md`](SUMMARY_EXP2_DD_CURVE.md) ([`exp2_dd_time_curve.png`](exp2_dd_time_curve.png)) và [`SUMMARY_COS_DD.md`](SUMMARY_COS_DD.md) ([`cos_dd_comparison.png`](cos_dd_comparison.png)).*

| Thí nghiệm (`5 seeds`, `--no-lawson --precision dd`) | `LadderGP-evolved (dd)` Med (IQR) | `FlatGP (dd)` Med (IQR) | `p_raw` | Cliff's $\delta$ [95% CI] | Đỉnh Combined (`evolved` vs `FlatGP`) |
|---|---|---:|---:|---|---|
| **`exp2 (K=7)` @ `60s` / `150s` / `300s`** | `80.24` / `106.21` / `119.55` | `76.44` / `92.66` / `113.94` | `0.55` / `0.15` / `0.31` | `+0.28` / `+0.60` / `+0.44` | Snapshot `unseen_test(100_001)` bất biến |
| **`exp2 (K=7)` @ `600s` / `900s`** | `119.55` / `130.44` | `126.25` / `126.46` | `1.00` / `0.22` | `+0.04` / `+0.52` | `FlatGP` chạm trần `~16` dig từ `600s` |
| **`exp2 (K=7)` @ `1200s` (`HV(7..16)`)** | **`131.60`** (130.44–131.60) | `127.73` (126.71–127.85) | **`0.0317`** | **`+0.840 [+0.36, +1.00]`** | `16op`: **`18.55`** (`2.80e-19`) vs `16.08` (`29/29` dùng `k>0`) |
| **`cos (K=6)` @ `300s` (`HV(7..16)` / `11..16`)** | `103.73` (`73.49`) | `103.47` (`73.82`) | `0.8413` (`0.69`) | `-0.120 [-0.76, +0.68]` | `15op`: `14.14` vs `16op`: **`15.98`** (`9/21` dùng `k>0`) |

- **Hai cấu trúc `y^2048` khám phá độc lập ở `1200s`:** Cả `3/5` seed đạt `18.55` digits (`2.80e-19`) theo hai cách gấp khác nhau: `seed 2, 4` dùng `core` `6`-op kết thúc bằng `v5*v5` + `amp = y^4, k=5` (`y^(2·1024)`), còn `seed 3` dùng `core` `7`-op kết thúc bằng `v5^4` + `amp = y^8, k=3` (`y^(4·512)`).
- **Bài học đối chiếu `exp2 dd` vs `cos dd`:** Ở `<= 16 ops`, xấp xỉ hữu tỉ chẵn `FlatGP` của `cos` vẫn đạt được `15.98` digits mà không cần `dd` vượt `16` chữ số, nên `cos dd` hòa (`p=0.8413`); chỉ khi bài toán yêu cầu vượt qua ngưỡng `~16` digits (`exp2`: `17.39–18.55` digits) thì cấu trúc amplifier mới tạo bước tách vượt trần `FlatGP` (`16.08` digits ở `1200s`).

---

## 6. Đối chiếu 5 họ Baseline Người Làm (9/9 hàm) & Literature (`Appendix D` / `Table 2`)

*Nguồn chi tiết: [`../baseline/results/HUMAN_BASELINES_SUMMARY.md`](../baseline/results/HUMAN_BASELINES_SUMMARY.md), [`../baseline/taxonomy.py`](../baseline/taxonomy.py). Lưu ý cột `Union` là đường bao tốt nhất qua 10 seeds, không so trực tiếp 1-1 với baseline chạy đơn lẻ; so sánh 1-1 dùng `Median`.*

| Target (cửa sổ) | Poly Minimax | Padé `[L/M]` | Rational Minimax | Continued Frac | S&S (Padé) | S&S (Minimax) | `LadderGP-evolved` Med / Union | `FlatGP` Med / Union | Paper `HV`* (`cmin..16`) |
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

- **Diễn giải trung thực:** Ở ngân sách nhỏ trên miền hẹp `float64`, các baseline thủ công (`S&S Minimax` trên `exp2`, `Rational Minimax` trên `tanh`/`bessel`, `Poly Minimax` trên `cos_wide`) vẫn ngang hoặc cao hơn trung vị GP. Giá trị của `LadderGP-evolved` là **tự khám phá không cần tri thức** các cấu trúc này (`exp2_wide` đạt `55.06 ≈ 56.11`, vượt toàn bộ họ cổ điển trên `erf`, `airy`) và tiếp tục leo tuyến tính khi mở khóa `dd`.
- **Literature (`laddergp paper` / `table2`, lưới `test(4001)`):** `exp2` (9 chương trình `2..10 ops`: `4.14e-02 → 4.89e-15`, toàn dải **`HV(2..16) = 152.21`**); `cos` (6 chương trình `7..17 ops`: `2.40e-08 → 1.11e-16`, `HV(7..16) = 113.34`); `bessel` (`6..11 ops`: `3.78e-06 → 2.37e-14`, `HV(6..16) = 123.70`); `Table 2` `cos` ladder (`m=2..5, k=1`): `2.4e-06 → 1.4e-14`.

---

## 7. Đối chiếu Baseline Ngoài & Tìm kiếm Cổ điển Cùng Ngân sách (`300s × 8 workers`, `5 seeds`)

*Nguồn chi tiết: [`../baseline/results/EXTERNAL_BASELINES_SUMMARY.md`](../baseline/results/EXTERNAL_BASELINES_SUMMARY.md), [`../baseline/run_external.py`](../baseline/run_external.py). Chạy cùng `300s × 8 workers/threads`, `cmax=16`, đánh giá trên cùng `unseen_test(100_001)` trong `float64`. `LadderGP-evolved` và `FlatGP` dùng lát cắt khớp `N=5` (`seeds 0..4`).*

| Target (`cmin..16`) | `LadderGP-evolved` (`N=5`) | `FlatGP (no-amp)` (`N=5`) | `AN0-CMAES (k=0)` | `PyOperon (raw)` | `PyOperon (+f64 polish)` | Đỉnh (`AN0` / `PyOp raw` / `PyOp+f64`) | Thống kê vs `evolved` & `FlatGP` |
|---|---:|---:|---:|---:|---:|---|---|
| **`exp2`** (`7..16`) | **`90.57`** (`87.23–108.17`) | `84.44` (`82.88–96.67`) | `29.21` (`28.29–30.12`) | `61.83` (`54.80–62.25`) | `65.10` (`61.49–66.80`) | `3.22` @ 4 / `8.08` @ 14 / `8.88` @ 14 | `p_raw=0.0079`, $\delta = +1.000$ |
| **`cos`** (`7..16`) | `88.77` (`87.90–100.09`) | **`99.83`** (`96.33–100.23`) | `27.48` (`26.02–28.34`) | `39.38` (`39.25–39.51`) | `39.93` (`39.75–40.08`) | `2.98` @ 6 / `5.55` @ 16 / `5.60` @ 16 | `p_raw=0.0079`, $\delta = +1.000$ |
| **`erf`** (`5..16`) | **`59.91`** (`56.99–61.14`) | `54.95` (`54.93–56.33`) | `29.25` (`27.34–32.13`) | `37.74` (`36.41–41.66`) | `38.35` (`37.13–42.90`) | `2.71` @ 7 / `6.92` @ 15 / `7.03` @ 15 | `p_raw=0.0079`, $\delta = +1.000$ |
| **`exp2_wide`** (`7..16`) | **`54.92`** (`52.41–59.02`) | `51.85` (`47.19–52.68`) | `10.27` (`9.52–12.50`) | `9.85` (`8.38–10.31`) | `18.94` (`18.77–19.89`) | `1.56` @ 8 / `3.47` @ 16 / `4.46` @ 16 | `p_raw=0.0079`, $\delta = +1.000$ |

- **Hiệu chỉnh & Độ mạnh hiệu ứng:** Mọi cặp so sánh giữa `LadderGP-evolved` (hoặc `FlatGP`) với cả 3 đường baseline ngoài trên cả 4 hàm đều cho **`Cliff's delta = +1.000 [1.00, 1.00]`**, **`p_raw = 0.0079`** (`p_Holm = 0.0317` trên mỗi suite `m=4` hoặc `p_Holm = 0.0952` gộp toàn bộ `m=12` ở `N=5`).
- **Lý giải cơ chế:** `PyOperon` đánh giá nội bộ bằng `float32` (`~1e-7`) trên biểu diễn cây (không chia sẻ nút DAG, không amplifier `fold`), nên dù chuyển toàn bộ front sang DAG và tái tối ưu bằng `float64 LM/Lawson` vẫn chỉ nâng nhẹ trần đỉnh (`8.88` trên `exp2`, `4.46` trên `exp2_wide`); trong khi `AN0-CMAES (k=0)` mất thông lượng nặng vì tìm kiếm không gradient (`O(dim·100)` lượt đánh giá/lần fit vs `O(1)` tiếp tuyến giải tích của LM). Toàn bộ `12/12` nhóm baseline trong `baseline/taxonomy.py` đã hoàn tất.

---

## 8. Chẩn đoán cơ chế `k > 0` & Chứng minh Interval Taylor Model bậc 10 (`mpmath.iv`, `dps=60`)

1. **Tỷ lệ sử dụng `k > 0` đầy đủ trên `N=10` JSON có provenance ([`DIAGNOSTICS_KPOS_CERTIFY.md`](DIAGNOSTICS_KPOS_CERTIFY.md)):** Trên các bộ ablation `300s × 10 seeds` giữ `K=4, LA=3` (`nolawson`, `nofp`, `norace`, `nopb`), tỷ lệ điểm Pareto ở `c >= cmin` dùng `k > 0` đạt: `exp2` **`91.3%–100.0%`**, `exp2_wide` **`96.3%–100.0%`**, `cos` **`62.3%–86.2%`**, và **`erf` `48.4%–59.6%`** (`9/10`–`10/10` đỉnh `best_program` dùng `k > 0`) — bổ sung chính xác cho con số `25%` từ lượt `probe 25s` ban đầu. Ở `106-bit dd`: `exp2 (1200s)` đạt **`29/29` (`100%`)**, `cos (300s)` đạt **`9/21` (`42.9%`)** ở `ops >= 11`.
2. **Chứng minh chặt bằng Taylor Model bậc 10 thích nghi trên đúng các chương trình tiêu biểu ([`../scripts/certify_programs.py`](../scripts/certify_programs.py)):**

| Chương trình kiểm chứng | Lỗi thực / `dd` mẫu (`digits`) | Lỗi chạy `float64` (`digits`) | Max ULP (`f64`) | Không cực điểm (`IV`) | Cận Proof Interval (`IV` digits, số ô) |
|---|---:|---:|---:|:---:|---:|
| Paper `exp2` (`10 ops`, `[0.00025, 1]`) | `3.523e-15` (`14.45`) | `5.11e-15` (`14.29`) | `23.0 ulp(f)` | Có | **`3.523e-15` (`14.45` dig, `191`)** |
| Paper `cos` (`11 ops` / `13 ops`) | `6.147e-13` / `1.438e-13` | `6.16e-13` / `1.44e-13` | `2.77e3 / 647 ulp(1)` | Có | **`6.188e-13` (`12.21`) / `1.439e-13` (`12.84`, `128`)** |
| Paper `erf` (`5 ops`) | `4.648e-03` (`2.33`) | `4.65e-03` (`2.33`) | `2.09e13 ulp(1)` | Có | **`4.648e-03` (`2.33` dig, `191`)** |
| **`exp2 dd 300s` (`seed 0..4`, `15–16 ops`, `k=5`)** | `4.053e-18..4.098e-18` (`17.39`) | **`2.08e-13` (`12.68`)** | `1.49e3 ulp(f)` | Có | **`4.099e-18..4.104e-18` (`17.39` dig, `225`)** |
| **`exp2 dd 1200s` (`s2, s3, s4`, `16 ops`, `y^2048`)** | **`2.797e-19..2.806e-19` (`18.55`)** | **`4.15e-13` (`12.38`)** | `3.08e3 ulp(f)` | Có | **`2.816e-19..2.850e-19` (`18.55` dig, `327–331`)** |
| **`exp2 / cos` main peaks (`nolawson`, `16 / 14 ops`)** | `1.475e-14` / `6.942e-15` | `3.17e-14` / `8.22e-15` | `201 ulp(f)` / `35.5 ulp(1)` | Có | **`1.501e-14` (`13.82`) / `7.066e-15` (`14.15`)** |
| **`erf` main peaks (`nolawson s5 / nofp s6`, `16 ops`)** | `2.922e-09` / `5.682e-09` | `2.92e-09` / `5.68e-09` | `1.32e7 / 2.56e7 ulp(1)` | Có | **`2.966e-09` (`8.53`) / `5.722e-09` (`8.24`)** |
| **`exp2_wide` (`nolawson s9` / `nopb s4` / `nofp s2`)** | `1.090e-13` / `1.530e-13` / `1.517e-13` | `3.35e-13`..`3.15e-13` | `1.88e3..2.06e3 ulp(f)` | Có | **`1.092e-13` (`12.96`) / `1.517e-13` (`12.82`)** |
| `LadderGP-evolved log1p` (`16 ops`, `probe 25s`) | — | `1.63e-05` (`4.79`) | `1.39e11 ulp(f)` | **Không (`POLE/FAIL`)** | `-` *(phát hiện cực điểm lấy mẫu bỏ sót)* |

---

## 9. Trạng thái hoàn thành & Chuẩn bị viết bài GECCO 2027 (`18/01` abstract, `25/01` paper)

**Toàn bộ các hạng mục thực nghiệm trong Proposal + Cụm A + Cụm B + Tùy chọn đã hoàn tất:**
1. Bộ chuẩn `7/7` hàm + `600s` + Wide-domain (`N=10`), `Seeded` (`N=5`), Component Ablation (`19/19`, `N=10`), `5` họ Human Baselines (`9/9` hàm), External Baselines (`AN0-CMAES`, `PyOperon raw/+f64 polish`, `12/12` Taxonomy).
2. Độ chính xác mở rộng `106-bit dd`: `exp2 300s (K=6, 17.39 dig)` + đường cong `60s–1200s (K=7, 18.55 dig)` + `cos dd 300s (K=6)` + chứng minh Interval `TaylorModel(DEG=10, dps=60)` cho toàn bộ chương trình tiêu biểu.
3. **Bước cuối cùng:** Viết bản thảo GECCO 2027 xoay quanh 3 trụ cột đã kiểm chứng: *(i) cơ chế `Laurent bậc thấp + bình phương sâu` (`y^1024 → y^2048`) mở khóa vùng vượt sàn `float64` (`18.55` digits chứng minh chặt) và miền rộng `exp2_wide`, (ii) ưu thế áp đảo trước `AN0-CMAES` & `PyOperon` (`+1.000` Cliff's delta), (iii) kết quả âm trung thực trên miền hẹp `float64` và trên `cos dd <= 16 ops`*.
