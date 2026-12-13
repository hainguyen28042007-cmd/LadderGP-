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

## Tóm tắt định vị bài báo (Khung 4 đóng góp `(C1)–(C4)` cho GECCO 2027)

- **Định vị trung tâm & phạm vi ứng dụng:** Trên miền hẹp trong `float64`, tiến hóa phẳng không amplifier (`FlatGP` / Padé-hữu tỉ) là đủ và hiệu quả hơn; **amplifier tiến hóa chỉ tạo lợi thế rõ rệt khi bài toán phục vụ thư viện độ chính xác mở rộng (`double-double`, `quad`) vượt xa ngưỡng ~16 chữ số (`exp2 dd`) hoặc cần co rút trên miền rộng (`exp2_wide`)**, nơi tìm kiếm *tự khám phá lại từ đầu* cấu trúc *Laurent bậc thấp + bình phương sâu* (không khẳng định vượt cấu trúc làm tay `exp2_refit`).
  - **(C1) Biểu diễn lõi + bình phương lặp & cơ chế `Laurent bậc thấp + bình phương sâu`:** Ở `exp2 106-bit dd (300s, K=6)`, `LadderGP-evolved` vượt `FlatGP` ở `5/5` seeds (`0..4`: `128.03` vs `91.48`, `p_raw = 0.0079`, `delta = +1.000`) **và lặp lại có ý nghĩa trên 10 held-out seeds mới (`100..109`)**: `123.79 (112.38–130.03)` vs `102.97 (98.57–105.89)` (`p_raw = 0.0140`, **`p_Holm (m=3) = 0.0421`**, **`delta = +0.660 [+0.20, +1.00]`**; trên vùng `>10` ops `HV(11..16)` đạt `88.08` vs `68.89`, `p = 0.0010, delta = +0.880`), với trung vị đỉnh `17.39` digits (`2/10` seed đạt `18.55` dig, certified `IV <= 2.817e-19..2.844e-19`; khi chạy `float64` rơi về `12.38–12.68` dig / `1.49e3–3.08e3 ulp`). Khi tăng ngân sách lên **`1200s (K=7, N=10, seeds 0..9)`**, khoảng cách `HV(7..16)` thu hẹp và **không còn ý nghĩa (`131.02` vs `125.93`, `p_raw = 0.1859`, `delta = +0.360`)** vì `FlatGP` tiệm cận trần `~15.76` dig ở `<= 14 ops` và `2/10` seed `evolved` kẹt cực tiểu địa phương `~105`; tuy nhiên trần đỉnh vẫn tách biệt (`17.97` vs `15.76` dig, `p_raw = 0.0257`, `5/10` đạt `18.55` vs `FlatGP <= 16.08`). Vì vậy claim `dd` HV bám chặt vào **ngân sách `300s`** + **khả năng phá trần `>16` digits**.
  - **(C2) `LM giải tích` là nền tảng động cơ tìm kiếm (không claim mới):** Component Ablation `N=10` trên 19 cấu hình xác nhận chỉ bỏ `LM` (`Powell`) làm HV sụp đổ ở `4/4` hàm (`p_Holm (m=19) = 0.0035`, `delta = -1.000`). Tắt `Lawson` trên `exp2` làm tăng HV ở `300s` từ `92.48` lên `115.11` (`p_Holm = 0.0256`) do thông lượng (`Lawson` chỉ giúp tinh chỉnh minimax cuối). `Racing`, `Pull-back` và `Fingerprint` không tạo chênh lệch có ý nghĩa sau Holm (`p_Holm >= 0.3605`) nên **không liệt kê làm đóng góp hiệu năng**. Trước bản cài lại **`AN0-style reimplementation (CMA-ES, k=0)`** và `PyOperon` (`float32` + cây), cả `evolved` lẫn `FlatGP` đều thắng ở `5/5` seeds (`p_raw = 0.0079`, `delta = +1.000`; `p_Holm = 0.0317` mỗi bộ `m=4`, `0.0952` nếu gộp `m=12` ở `N=5`) — phản ánh sức mạnh của `LM giải tích`.
  - **(C3) Lợi ích lặp lại trên miền rộng `exp2_wide (0, 8]` & giới hạn ở `cos dd <= 16 ops`:** Trên `exp2_wide`, `LadderGP-evolved` vượt `FlatGP` trên cả `0..9` (`55.06` vs `51.57`, `p_Holm = 0.0057`) **và lặp lại trên 10 held-out seeds `100..109` (`62.53` vs `53.75`, `p_raw = 0.0211`, `p_Holm (m=3) = 0.0423`, `delta = +0.620 [+0.12, +1.00]`)**, *tự phát hiện lại* Scaling-and-Squaring (`≈ 56.11` của `S&S Minimax`). Ngược lại trên `cos dd 300s (K=6)`, hai nhánh hòa (`103.73` vs `103.47`, `p = 0.8413`, `FlatGP` đạt `15.98` dig @ `16 ops`).
  - **(C4) Kết quả âm đo đạc cẩn thận trên miền hẹp `float64` & kiểm tra cực điểm `270` AST:** `FlatGP (no-amp)` thắng ở `4/7` hàm chuẩn (`p_Holm <= 0.0113`), hòa trên `exp2`, `cos` (`300s` & `600s`). Chiến thắng trên `erf` (`p_Holm = 0.0273`) gắn với tỷ lệ `k > 0` `48.4%–59.6%` trên `N=10` JSONs có provenance (9–10/10 đỉnh dùng `k > 0`, certified `8.53` dig). Kiểm tra cực điểm trên toàn bộ **`270` `best_program` riêng biệt** ([`AUDIT_POLES_AND_DD.md`](AUDIT_POLES_AND_DD.md)) cho **`264/270` (`97.8%`) không cực điểm**, **`6/270` (`2.2%`) `POLE/FAIL`** (`exp2: 0/100`, `exp2_wide: 2/70`, `erf: 1/40`, `cos: 3/60`).
- **Hạn chế phương pháp (nêu rõ trong bài):** (i) Hai kết quả dương chính (`exp2 dd 300s` và `exp2_wide`) **đã được kiểm chứng lặp lại trên bộ held-out `100..109` (`N=10`)**, còn bộ 7 hàm chuẩn & ablations dùng `seeds 0..9`; (ii) chưa chạy quét nhiều độ rộng `(0,2], (0,4], (0,16]` cho `exp2_wide`; (iii) các run `v0.1` (`tanh`, `log1p`, `bessel`, `airy`, `cos_wide`) chưa lưu `best_program`/`front_structures`.

---

## 1. Kiến trúc hệ thống & Quy ước phép toán

$$f_k(x; \theta, \beta) = A(\cdots A(C(x; \theta); \beta_1)\cdots; \beta_k), \qquad k \in \{0, \dots, K\}, \qquad \text{cost} = |C| + k \cdot |A|$$

- **Biểu diễn & Động cơ (`laddergp/`):** DAG thẳng trên `{+, -, *, /, sqrt}` (`dag.py`), forward-mode analytical tangent Jacobian + LM (`Moré x_scale="jac"`) + Lawson + Vectorized Pull-back (`fitting.py`), 106-bit `double-double` `dd_polish` QR/SVD cho ứng viên `< 1e-10` khi bật `--precision dd` (`dd.py`), cùng `Dual-niche Archive` (đa thức vs hữu tỉ), racing `48 → 300`, và fingerprint (`search.py`).

---

## 2. Bộ 7/7 Hàm chuẩn miền gốc (`10 seeds × 300s`, `workers=8`, `K=4`, `LA=3`, `--use-lawson`, `float64`)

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
| **`exp2_wide` (`0..9` / `100..109` held-out)** | `300s` (`N=10` / `10`) | **`55.06`** / **`62.53`** | `51.57` / `53.75` | `0.0036` / `0.0211` (**`p_Holm=0.0057 / 0.0423`**) | `+0.780` / `+0.620 [+0.12,+1.00]` | Held-out lặp lại: `15op` `12.29` (POLE) / `16op` **`11.67` (`IV`)** vs `8.37` |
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

## 5. Thực nghiệm Ưu tiên 1 (H3): `exp2` & `cos` Độ chính xác mở rộng `106-bit double-double`

> **Lưu ý phạm vi & công bằng chi phí:** Thí nghiệm `dd` định vị cho **thư viện toán học độ chính xác mở rộng (`double-double`, `quad`)**, không thay thế `float64` chuẩn vì 1 phép toán `dd` đắt hơn nhiều lần `float64` (`~10–20×`). Trục `ops` đo độ phức tạp AST công bằng giữa `LadderGP-evolved` và `FlatGP` khi **cả hai tắt `Lawson` (`--no-lawson --precision dd`)**, đồng thời báo cáo song song **lỗi `dd`, lỗi thực thi `float64` + `ULP`**, và **hiệu chỉnh Holm `m=3`** cho cụm 3 kiểm định `dd` (`exp2 300s`, `exp2 1200s`, `cos 300s`).

*Cấu hình: `5 seeds`, `workers=8`, `LA=3`, `cmax=16`, `--no-lawson --precision dd`. Chi tiết từng seed & 5 AST: [`AUDIT_POLES_AND_DD.md`](AUDIT_POLES_AND_DD.md), [`exp2_dd_comparison.png`](exp2_dd_comparison.png).*

| Thí nghiệm `dd` (`--no-lawson`) | `LadderGP-evolved (dd)` | `FlatGP (no-amp, dd)` | `p_raw` | `p_Holm` | Cliff's $\delta$ [95% CI] | Chênh | Tỷ lệ `ops >= 11` dùng `k > 0` |
|---|---:|---:|---:|---:|---|---:|:---:|
| **`exp2 300s (K=6, N=5, 0..4)`** `HV(7..16)` | **`128.03`** (128.03–128.03) | `91.48` (88.43–93.08) | `0.0079` | — *(tập phát triển)* | `+1.000 [+1.00, +1.00]` | `+36.55` | `22/22` (`100%`) vs `0/23` |
| **`exp2 300s (K=6, N=10, 100..109)`** `HV(7..16)` | **`123.79`** (112.38–130.03) | `102.97` (98.57–105.89) | `0.0140` | **`0.0421`** *(m=3)* | **`+0.660 [+0.20, +1.00]`** | **`+20.82`** | Đỉnh từng seed: **`17.39`** vs `12.77` (`p=0.0022`) |
| **`exp2 300s (K=6, N=10, 100..109)`** `HV(11..16)` | **`88.08`** | `68.89` | `0.0010` | — *(vùng >10 ops)* | **`+0.880 [+0.62, +1.00]`** | **`+19.19`** | — |
| **`exp2 1200s (K=7, N=10, 0..9)`** `HV(7..16)` | `131.02` (122.27–131.60) | `125.93` (123.29–127.82) | `0.1859` | **`0.1859` (`ns`)** | `+0.360 [-0.24, +0.88]` | `+5.08` | Đỉnh: **`17.97`** vs `15.76` (`p=0.0257`) |
| **`cos 300s (K=6, N=5, 0..4)`** `HV(7..16)` | `103.73` (100.36–106.80) | `103.47` (101.00–108.04) | `0.8413` | `0.8413` (`ns`) | `-0.120 [-0.76, +0.68]` | `+0.25` | `9/21` (`42.9%`) vs `0/28` |

| Ops | `evolved dd` (`300s`/`1200s`, Real/dd) | Cùng AST chạy `float64` (`max ULP`) | `FlatGP dd` (`300s`/`1200s`) | `exp2_refit` (`mp60`, 7-op core) |
|---:|---:|---:|---:|---:|
| `7` | `1.97e-08` (`7.71`) / `1.96e-08` (`7.71`) | `~1.97e-08` (`7.71`) | `1.97e-08` (`7.71`) / `7.71` | `5.64e-10` (`9.25`) |
| `10` | `4.30e-12` (`11.37`) / `4.30e-12` (`11.37`) | `4.21e-12` (`11.38`, ref `f64`) | `9.33` / `12.79` | `7.41e-15` (`14.13`) |
| `11` | `2.69e-13` (`12.57`) | `7.22e-12` (`11.14`, ref `f64`) | `9.87` / `13.17` | `2.33e-16` (`15.63`) |
| `14` | `6.56e-17` (`16.18`) | `5.25e-14` (`13.28`, ref `f64`) | `11.50` / `16.03` | `8.91e-22` (`21.05`) |
| `15` | **`4.05e-18` (`17.39`)** *(seed 0..4 `300s`)* | **`2.08e-13` (`12.68`, `1.49e3 ulp`)** | `-` / `15.85` | `-` |
| `16` | **`2.80e-19` (`18.55`)** *(3/5 seeds `1200s`)* | **`4.15e-13` (`12.38`, `3.08e3 ulp`)** | `-` / `16.08` (`8.37e-17`) | `-` |

- **Bảng 5 AST độc lập của `exp2 dd 300s` (giải thích `HV = 128.03` lặp 3/5 seeds) & `1200s` ([`AUDIT_POLES_AND_DD.md`](AUDIT_POLES_AND_DD.md)):**

| Seed (`300s K=6` / `1200s K=7`) | `HV(7..16)` | `ops` (`|C|,|A|,k`) | `dd` dig (`IV` Bound) | `f64` dig (`max ULP`) | Dạng cấu trúc Core & Amp tiến hóa độc lập |
|---|---:|---|---:|---:|---|
| `300s` `s0` | `128.03` | `15` (`5,2,5`) | `17.39` (`4.104e-18`) | `12.68` (`1.49e3`) | `c4 / (c2/x + c3 + x) - c1` \| `y^4` (`y^1024`) |
| `300s` `s1` | `118.09` | `16` (`6,2,5`) | `17.39` (`4.099e-18`) | `12.68` (`1.49e3`) | `c2 / ((c4 + c2/x)*c3 + x) - c1` \| `y^4` (`y^1024`) |
| `300s` `s2` | `128.03` | `15` (`5,2,5`) | `17.39` (`4.104e-18`) | `12.68` (`1.49e3`) | `c4 + c3 / (c1 - c2/x - x)` \| `y^4` (`y^1024`) |
| `300s` `s3` | `130.44` | `15` (`5,2,5`) | `17.39` (`4.104e-18`) | `12.68` (`1.49e3`) | `c4 + c3 / (c2/x + x + c1)` *(thêm điểm 12,14)* \| `y^4` |
| `300s` `s4` | `128.03` | `16` (`6,2,5`) | `17.39` (`4.102e-18`) | `12.68` (`1.49e3`) | `v1=x+x; c1/(v1 + c2/v1 - c3) + c4` \| `y^4` |
| `1200s` `s2, s4` | `131.60` | `16` (`6,2,5`) | **`18.55`** (`2.85e-19`) | `12.38` (`3.08e3`) | `(c3/(x + c1 - c2/x) - c4)^2` \| `y^4` (`y^2048`) |
| `1200s` `s3` | `131.60` | `16` (`7,3,3`) | **`18.55`** (`2.82e-19`) | `12.38` (`3.08e3`) | `(c4 + c3/(c2 - (x + c1/x)))^4` \| `y^8` (`y^2048`) |

- **Khoảng cách tới cấu trúc làm tay (giới hạn "tìm lại từ đầu"):** Dù tái tạo chính xác họ Bernoulli + bình phương sâu (`c4/c2 = ln(2)/1024`), `evolved dd` vẫn kém `exp2_refit (mp60)` **`~4.9` digits ở `14 ops`** (`16.18` vs `21.05`) và `1.54` digits ở `7 ops` (`7.71` vs `9.25`). Chạy trực tiếp `dd_polish` trên lõi `7`-op đối xứng `u = x + c3/x; g = c4/(c2 + c1/u + u) - c5` đạt `21.13` digits ở `14 ops (k=7)`, chứng tỏ nút thắt là **khâu lắp ghép DAG chia sẻ biến `u`**, không phải `dd_polish`.

### 5.2. Đường cong HV theo thời gian (`exp2` `106-bit dd`, `60s–1200s`, `K=7`) & Đối chứng `cos` `dd` (`300s`)

*Nguồn chi tiết: [`SUMMARY_EXP2_DD_CURVE.md`](SUMMARY_EXP2_DD_CURVE.md) ([`exp2_dd_time_curve.png`](exp2_dd_time_curve.png)) và [`SUMMARY_COS_DD.md`](SUMMARY_COS_DD.md) ([`cos_dd_comparison.png`](cos_dd_comparison.png)).*

| Mốc thời gian (`exp2 K=7`, `N=10`, `0..9`) | `LadderGP-evolved (dd)` Med (IQR) | `FlatGP (dd)` Med (IQR) | `p_raw` | `Cliff's δ` / Ghi chú diễn giải | Đỉnh Combined (`evolved` vs `FlatGP`) |
|---|---:|---:|---:|---|---|
| `60s` / `150s` / `300s` | `76.13` / `97.34` / `118.95` | `78.86` / `94.75` / `112.21` | `0.43` / `0.68` / `0.38` | `-0.22` / `-0.12` / `+0.24` (`ns`) | Snapshot bất biến trên `100_001` điểm `dd` |
| `600s` / `900s` | `119.55` / `130.44` | `121.56` / `125.63` | `0.85` / `0.31` | `+0.06` / `+0.28` (`ns`, IQR chồng nhau) | `FlatGP` tiệm cận trần `~15.7–16.0` digits |
| **`1200s`** (`K=7, N=10`) | `131.02` (122.27–131.60) | `125.93` (123.29–127.82) | `0.1859` | `+0.360` (`ns`); 2/10 seed `~105` | `5/10` seeds `18.55` vs `FlatGP <= 16.08` (`Peak p=0.0257`) |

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

## 7. Đối chiếu Baseline Ngoài (Reimplementation & External SR) Cùng Ngân sách (`300s × 8 workers`, `5 seeds`, `--use-lawson`)

*Nguồn chi tiết: [`../baseline/results/EXTERNAL_BASELINES_SUMMARY.md`](../baseline/results/EXTERNAL_BASELINES_SUMMARY.md), [`../baseline/run_external.py`](../baseline/run_external.py). Lưu ý: chưa chạy mã nguồn gốc AutoNumerics-Zero; cột `AN0-reimpl` là **bản cài lại kiểu AN0 (`k=0` + CMA-ES không Jacobian giải tích)**, còn `PyOperon` là công cụ cây biểu thức tối ưu trong `float32` theo hàm mất mát bình phương rồi chuyển sang DAG `f64`.*

| Target (`cmin..16`) | `LadderGP-evolved` (`N=5`) | `FlatGP (no-amp)` (`N=5`) | `AN0-reimpl (CMA-ES, k=0)` | `PyOperon (raw)` | `PyOperon (+f64 polish)` | Đỉnh (`AN0-r` / `PyOp` / `+f64`) | Thống kê vs GP (`N=5`) |
|---|---:|---:|---:|---:|---:|---|---|
| **`exp2`** (`7..16`) | **`90.57`** (`87.23–108.17`) | `84.44` (`82.88–96.67`) | `29.21` (`28.29–30.12`) | `61.83` (`54.80–62.25`) | `65.10` (`61.49–66.80`) | `3.22` @ 4 / `8.08` @ 14 / `8.88` @ 14 | `p_raw=0.0079`, $\delta = +1.000$ |
| **`cos`** (`7..16`) | `88.77` (`87.90–100.09`) | **`99.83`** (`96.33–100.23`) | `27.48` (`26.02–28.34`) | `39.38` (`39.25–39.51`) | `39.93` (`39.75–40.08`) | `2.98` @ 6 / `5.55` @ 16 / `5.60` @ 16 | `p_raw=0.0079`, $\delta = +1.000$ |
| **`erf`** (`5..16`) | **`59.91`** (`56.99–61.14`) | `54.95` (`54.93–56.33`) | `29.25` (`27.34–32.13`) | `37.74` (`36.41–41.66`) | `38.35` (`37.13–42.90`) | `2.71` @ 7 / `6.92` @ 15 / `7.03` @ 15 | `p_raw=0.0079`, $\delta = +1.000$ |
| **`exp2_wide`** (`7..16`) | **`54.92`** (`52.41–59.02`) | `51.85` (`47.19–52.68`) | `10.27` (`9.52–12.50`) | `9.85` (`8.38–10.31`) | `18.94` (`18.77–19.89`) | `1.56` @ 8 / `3.47` @ 16 / `4.46` @ 16 | `p_raw=0.0079`, $\delta = +1.000$ |

- **Hiệu chỉnh & diễn giải trung thực:** Ở `N=5`, tất cả `12` cặp đối chiếu đạt `Cliff's delta = +1.000`, `p_raw = 0.0079` — **có ý nghĩa nếu hiệu chỉnh Holm theo từng bộ 4 hàm (`p_Holm (m=4) = 0.0317`) nhưng không còn ý nghĩa dưới phép gộp chung `m=12` (`p_Holm = 0.0952`)**. Ưu thế ở đây chủ yếu đến từ **`LM` giải tích** (`~O(1)` tiếp tuyến so với `O(dim·100)` của CMA-ES và `float32` cây biểu thức của `PyOperon`), không phải từ amplifier. Toàn bộ `12/12` nhóm trong `baseline/taxonomy.py` đã hoàn tất.

---

## 8. Kiểm tra cực điểm (`270` AST), Chẩn đoán `k > 0` (`N=10`) & Chứng minh Interval (`DEG=10`, `dps=60`)

1. **Kiểm tra cực điểm trên toàn bộ `270` `best_program` riêng biệt có lưu AST ([`AUDIT_POLES_AND_DD.md`](AUDIT_POLES_AND_DD.md)):** Dùng `TaylorModel(DEG=10, dps=60)` trên `150` runs `N=10` ablation, `40` runs `dd` (`300s`/`1200s` + held-out), `20` held-out `exp2_wide`, và `40` external baselines (cộng `20` `cos dd`/extra, tổng **`270` AST riêng biệt**) cho **`264/270` (`97.8%`) không cực điểm**, **`6/270` (`2.2%`) `POLE/FAIL`**: `exp2` **`0/100` (`0%`)**, `exp2_wide` **`2/70` (`2.9%`: `PyOperon s3` và held-out `evolved s104` `12.29` dig mà lấy mẫu bỏ sót)**, `erf` **`1/40` (`2.5%`, `nofp s0`)**, `cos` **`3/60` (`5.0%`, `norace s2/s9`, `nopb s2`)**. *(Lưu ý: `tanh`, `log1p`, `cos_wide` ở `v0.1` chưa lưu `best_program`; trên `probe 25s`, `log1p` gặp `POLE/FAIL`. `bessel` có `sqrt` và `airy` dùng `Ai` nằm ngoài Taylor Model sơ cấp.)*
2. **Tỷ lệ sử dụng `k > 0` trên `N=10` JSON có provenance ([`DIAGNOSTICS_KPOS_CERTIFY.md`](DIAGNOSTICS_KPOS_CERTIFY.md)):** Trên `nolawson`, `nofp`, `norace`, `nopb` (`K=4, LA=3`), tỷ lệ điểm Pareto ở `c >= cmin` dùng `k > 0` là: `exp2` **`91.3%–100.0%`**, `exp2_wide` **`96.3%–100.0%`**, `cos` **`62.3%–86.2%`**, và `erf` **`48.4%–59.6%`** (`9–10/10` đỉnh dùng `k > 0`). Ở `dd`: `exp2 (1200s)` đạt **`29/29` (`100%`)**, `cos (300s)` đạt **`9/21` (`42.9%`)**.
3. **Bảng cận chứng minh chặt ([`../scripts/certify_programs.py`](../scripts/certify_programs.py), `n_iv=128, max_boxes=450`):**

| Chương trình kiểm chứng | Lỗi thực / `dd` mẫu (`digits`) | Lỗi chạy `float64` (`digits`) | Max ULP (`f64`) | Không cực điểm (`IV`) | Cận Proof Interval (`IV` digits, số ô) |
|---|---:|---:|---:|:---:|---:|
| Paper `exp2` (`10 ops`, `[0.00025, 1]`) | `3.523e-15` (`14.45`) | `5.11e-15` (`14.29`) | `23.0 ulp(f)` | Có | **`3.523e-15` (`14.45` dig, `191`)** |
| Paper `cos` (`11 ops` / `13 ops`) | `6.147e-13` / `1.438e-13` | `6.16e-13` / `1.44e-13` | `2.77e3 / 647 ulp(1)` | Có | **`6.188e-13` (`12.21`) / `1.439e-13` (`12.84`, `128`)** |
| Paper `erf` (`5 ops`) | `4.648e-03` (`2.33`) | `4.65e-03` (`2.33`) | `2.09e13 ulp(1)` | Có | **`4.648e-03` (`2.33` dig, `191`)** |
| **`exp2 dd 300s` (`seed 0..4`, `15–16 ops`, `y^1024`)** | `4.05e-18..4.10e-18` (`17.39`) | **`2.08e-13` (`12.68`)** | `1.49e3 ulp(f)` | Có | **`4.099e-18..4.104e-18` (`17.39` dig, `225`)** |
| **`exp2 dd 1200s` (`s2, s3, s4`, `16 ops`, `y^2048`)** | **`2.80e-19..2.81e-19` (`18.55`)** | **`4.15e-13` (`12.38`)** | `3.08e3 ulp(f)` | Có | **`2.816e-19..2.850e-19` (`18.55` dig, `327–331`)** |
| **`exp2 / cos` main peaks (`nolawson`, `16 / 14 ops`)** | `1.475e-14` / `6.942e-15` | `3.17e-14` / `8.22e-15` | `201 ulp(f)` / `35.5 ulp(1)` | Có | **`1.501e-14` (`13.82`) / `7.066e-15` (`14.15`)** |
| **`erf` main peaks (`nolawson s5 / nofp s6`, `16 ops`)** | `2.922e-09` / `5.682e-09` | `2.92e-09` / `5.68e-09` | `1.32e7 / 2.56e7 ulp(1)` | Có | **`2.966e-09` (`8.53`) / `5.722e-09` (`8.24`)** |
| **`exp2_wide` (`nolawson s9` / `nopb s4` / `nofp s2`)** | `1.090e-13` / `1.530e-13` / `1.517e-13` | `3.35e-13`..`3.15e-13` | `1.88e3..2.06e3 ulp(f)` | Có | **`1.092e-13` (`12.96`) / `1.517e-13` (`12.82`)** |
| **`exp2_wide` (`h10s s104` / `s105`, `15 / 16 ops`)** | `5.17e-13` / `2.22e-12` | `5.17e-13` / `2.22e-12` | `3.92e3` / `1.90e4 ulp` | **s104 `POLE`** / **s105 Có** | **`2.137e-12` (`11.67`, `s105`, `191`)** |
| `LadderGP-evolved log1p` (`16 ops`, `probe 25s`) | — | `1.63e-05` (`4.79`) | `1.39e11 ulp(f)` | **Không (`POLE/FAIL`)** | `-` *(ví dụ điển hình lưới mẫu bỏ sót cực điểm)* |

---

## 9. Bước tiếp theo trước hạn GECCO 2027 (`18/01` abstract, `25/01` full paper)

1. **Tình trạng theo bộ 6 tiêu chí bài đầy đủ:** Đã khóa vững **#1** (`exp2 dd 300s` lặp lại trên `N=10` held-out `p_Holm=0.0421`, `δ=+0.66`), **#3** (`264/270` sạch, cận `<= 1.02×`), **#5** (baseline đầy đủ), và lặp lại `exp2_wide` của **#4** (`p_Holm=0.0423`, `δ=+0.62`). Phần **#2** (`1200s N=10` `HV(7..16)` `p=0.1859`) được định vị đúng theo kịch bản *"lợi thế HV ở `300s` + phá trần đỉnh `>16` digits (`17.97` vs `15.76`)"*.
2. **Tùy chọn bổ sung cuối (nếu còn `~4.5h` rảnh trước khi viết):** (i) quét 3 độ rộng `(0,2], (0,4], (0,16]` cho **#4**, và (ii) chạy lại `1` nhánh `evolved` `5 seeds × 300s` cho `tanh, log1p, bessel, airy, cos_wide` để lấy đủ tỷ lệ `k > 0` (`#6`) + tỷ lệ cực điểm (`#3`). Hoặc tiến thẳng sang **soạn bản thảo 8 trang `(C1)–(C4)`**!
