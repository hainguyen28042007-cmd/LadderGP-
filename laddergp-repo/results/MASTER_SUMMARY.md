# Tổng hợp kết quả thực nghiệm LadderGP (Bản hiệu chỉnh thống kê — GECCO 2027)

> **Quy ước đánh giá & Thuật ngữ:**
> - **`LadderGP-evolved`** (`--mode zero-knowledge`): kiến trúc LadderGP đầy đủ có amplifier tiến hóa $A$ và tách 60% luồng lõi $k=0$ (phân biệt với baseline *zero-knowledge* của AutoNumerics-Zero).
> - **`FlatGP (no-amp)`** (`--no-amp`): baseline chỉ chạy lõi $C$ ($k=0$, tắt hoàn toàn amplifier).
> - **`LadderGP-seeded`** (`--mode theory-guided`): khởi tạo có định hướng công thức lặp giải tích $A$.
> - **Thước đo & Kiểm định:** Toàn bộ `HV(cmin..cmax)` và `digits = -log10(E_U)` tính trên tập kiểm tra độc lập `unseen_test(100_001)`. Kiểm định dùng **Mann-Whitney U (two-sided)**, hiệu chỉnh **Holm-Bonferroni**, kèm **Cliff's $\delta$** và **Bootstrap 95% CI** ($B=4000$, $\delta > 0 \Rightarrow$ `LadderGP-evolved` hoặc `LadderGP-seeded` cao hơn). Ngân sách chuẩn: `300s × 8 workers = 0.67 core-hours/seed`.
> - **Paper Ref HV:** Chỉ tính trên các hàm paper công bố front đa điểm (`exp2`: `132.67`, `cos`: `113.33`, `bessel`: `123.67`). `erf` (`5 ops`) và `airy` (`19 ops`) paper chỉ in 1 điểm duy nhất nên để `-` ở cột HV. Giá trị sai số của Paper là cận chứng minh / Appendix D, còn của chúng tôi là `E_U` trên 100,001 mẫu `float64`.

---

## Nhóm 1: Đủ 7/7 hàm chuẩn miền gốc (`10 seeds × 300s`, `workers=8`, `K=4`, `LA=3`)

*Nguồn chi tiết: [`SUMMARY_ALL7_300S.md`](SUMMARY_ALL7_300S.md)*

| Target | Loại lỗi | Cửa sổ | `LadderGP-evolved` Median (IQR) | `FlatGP (no-amp)` Median (IQR) | Paper HV* | `p_raw` | `p_Holm` (`m=7`) | Cliff's $\delta$ [95% CI] | Kết luận ($\alpha=0.05$, Holm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`erf`** | `abs` | `5..16` | **`59.57`** (57.98–62.45) | `54.94` (53.99–56.18) | `-` | `0.0091` | **`0.0273`** | `+0.700 [+0.26, +1.00]` | **`LadderGP-evolved` (`*`)** |
| **`exp2`** | `rel` | `7..16` | `92.48` (86.01–105.97) | `92.96` (84.93–96.20) | `132.67` | `0.9097` | `0.9097` | `+0.040 [-0.48, +0.56]` | Hòa (`ns`) |
| **`cos`** | `abs` | `7..16` | `97.23` (90.03–101.74) | `100.34` (99.35–102.76) | `113.33` | `0.2730` | `0.5461` | `-0.300 [-0.78, +0.24]` | Hòa (`ns`) |
| **`tanh`** | `rel` | `7..16` | `76.67` (72.90–81.09) | **`87.50`** (84.46–108.28) | `-` | `0.0017` | **`0.0085`** | `-0.840 [-1.00, -0.52]` | `FlatGP (no-amp)` (`**`) |
| **`log1p`** | `rel` | `7..16` | `69.07` (65.96–72.45) | **`80.37`** (74.62–82.65) | `-` | `0.0028` | **`0.0113`** | `-0.800 [-1.00, -0.48]` | `FlatGP (no-amp)` (`*`) |
| **`bessel`** | `abs` | `6..16` | `65.68` (62.10–71.20) | **`94.30`** (87.37–104.84) | `123.67` | `0.0004` | **`0.0026`** | `-0.940 [-1.00, -0.76]` | `FlatGP (no-amp)` (`**`) |
| **`airy`** | `abs` | `10..20` | `15.98` (15.37–16.01) | **`20.37`** (19.81–21.57) | `-` | `0.0002` | **`0.0013`** | `-1.000 [-1.00, -1.00]` | `FlatGP (no-amp)` (`**`) |

*Ghi chú đối chiếu Paper:* Tại `0.67 core-hours/seed`, `LadderGP-evolved` đạt ~69.7% (`exp2`), ~85.8% (`cos`), và ~53.1% (`bessel`) so với `Paper HV`. Riêng tại `11 ops` trên `cos`, `LadderGP-evolved` đạt `6.84e-13` (`12.17` digits), tương đương Paper `6.16e-13` (`12.21` digits).

---

## Nhóm 2: *Wide-Domain Stress Test* (`10 seeds × 300s`, `workers=8`, `K=4`, `LA=3`)

*Nguồn chi tiết: [`SUMMARY_WIDE_300S.md`](SUMMARY_WIDE_300S.md)*

| Target & Miền | Cửa sổ | `LadderGP-evolved` Median (IQR) | `FlatGP (no-amp)` Median (IQR) | `p_raw` | `p_Holm` (`m=2`) | Cliff's $\delta$ [95% CI] | Điểm nhấn Combined Front |
|---|---:|---:|---:|---:|---:|---:|---|
| **`exp2_wide`** `(0, 8]` | `7..16` | **`55.06`** (53.91–59.89) | `51.57` (48.99–53.07) | `0.0036` | **`0.0057`** | `+0.780 [+0.42, +1.00]` | **`LadderGP-evolved` (`**`)**: tại `13 ops` đạt `3.37e-11` (**`+3.91` digits** so với `FlatGP` `2.74e-07`) |
| **`cos_wide`** `[-π, π]` | `7..16` | `52.64` (50.62–54.46) | **`59.56`** (57.41–63.86) | `0.0028` | **`0.0057`** | `-0.800 [-1.00, -0.46]` | `FlatGP (no-amp)` (`**`): đạt `1.57e-11` tại `15 ops` vs `2.13e-09` (`-2.13` digits) |

*(Nếu gộp hiệu chỉnh Holm chung cho cả 9 phép thử Nhóm 1 + Nhóm 2 với $m=9$, cả `erf` với `p_Holm=0.0273`, `exp2_wide` với `0.0170`, và `cos_wide` với `0.0170` đều vẫn giữ ý nghĩa tại $\alpha = 0.05$.)*

---

## Nhóm 3: Ablation `LadderGP-seeded` (`--mode theory-guided`, ghép cặp `N=5 vs N=5` trên seeds `0..4`, `300s`)

*Nguồn chi tiết: [`SUMMARY_TG_ABLATION.md`](SUMMARY_TG_ABLATION.md)*

| Target (`LA`) | `LadderGP-seeded` (`N=5`) | `LadderGP-evolved` (`N=5`, `0..4`) | `FlatGP (no-amp)` (`N=5`, `0..4`) | `p_raw` | `p_Holm` (`m=5`) | Cliff's $\delta$ [95% CI] | Nhận định thận trọng |
|---|---:|---:|---:|---:|---:|---:|---|
| **`exp2`** (`LA=3`) | `82.11` (76.64–86.46) | `90.57` (87.23–108.17) | `84.44` (82.88–96.67) | `0.0952` | `0.3810` | `-0.680 [-1.00, -0.04]` | Không có ý nghĩa (`ns`); xu hướng `evolved` nhỉnh hơn |
| **`cos`** (`LA=3`) | `87.45` (82.81–92.43) | `88.77` (87.90–100.09) | `99.83` (96.33–100.23) | `0.5476` | `1.0000` | `-0.280 [-1.00, +0.52]` | Hòa (`ns`) |
| **`tanh`** (`LA=4`) | `83.99` (83.98–84.08) | `76.60` (74.43–82.35) | `89.38` (85.16–120.03) | `0.2222` | `0.6667` | `+0.520 [-0.20, +1.00]` | Gợi ý giả thuyết rào cản `|A|>=4`, chưa `p<0.05` & vẫn thấp hơn `FlatGP` |
| **`log1p`** (`LA=3`) | `58.47` (54.39–58.83) | `71.04` (69.22–72.92) | `81.18` (79.56–83.08) | `0.0556` | `0.2778` | `-0.760 [-1.00, -0.20]` | Gợi ý `evolved > seeded` ở `N=5` (`p=0.0556`), cần thêm seed để khẳng định |
| **`exp2_wide`** (`LA=3`) | `52.44` (51.07–61.87) | `54.92` (52.41–59.02) | `51.85` (47.19–52.68) | `0.8413` | `1.0000` | `-0.120 [-0.84, +0.68]` | Hòa (`ns`) |

---

## Nhóm 4: Chẩn đoán cơ chế (`k > 0`) & Kiểm chứng Interval Arithmetic (`mpmath.iv` + ULP)

1. **Chẩn đoán tỷ lệ sử dụng amplifier (`k > 0`) trên mẫu probe `1 seed × 25s` (`LadderGP-evolved`):**
   *(Do các file JSON `300s` trước đó chưa lưu cấu trúc từng điểm front, cơ chế được đo trực tiếp qua probe `25s` sau khi bổ sung lưu `front_structures` vào `plots.py`/`cli.py`.)*
   - **`erf`**: Tỷ lệ pull-back thành công chỉ **`9.4%`** (`49/524`); chỉ **`1/9` (`11.1%`)** điểm toàn front và **`1/4` (`25.0%`)** điểm trong cửa sổ `5+` dùng `k > 0`; chương trình tốt nhất (`12 ops`) dùng **`k=0`** (`|C|=12`). Điều này giải thích thực nghiệm vì sao `erf` thắng `FlatGP` (`p_Holm=0.0273`): lợi thế đến từ **động lực tìm kiếm hai ngách và tái phân bổ đột biến quanh nhánh `k=0`**, không phải từ bậc thang amplifier.
   - **`tanh` / `bessel` / `log1p`**: Trong cửa sổ `cmin+`, tỷ lệ `k > 0` lần lượt là **`0.0%` (`0/5`)** trên `tanh`, **`0.0%` (`0/1`)** trên `bessel`, và **`42.9%` (`3/7`)** trên `log1p` (pull-back `34.8%` và `38.8%` trên `tanh`, `log1p`).
   - **`exp2` / `exp2_wide` / `cos` / `cos_wide`**: Trong cửa sổ `7+`, **`100%`** điểm Pareto (`8/8`, `6/6`, `5/5`, `5/5`) sử dụng **`k > 0`**; tỷ lệ pull-back đạt `88.0%` (`exp2`), `79.9%` (`exp2_wide`), và `88.1%` (`cos`).

2. **Kiểm chứng Taylor Model bậc 6 (`mpmath.iv`, `dps=50`) & ULP `float64` ([`scripts/certify_programs.py`](../scripts/certify_programs.py)):**

| Chương trình kiểm chứng | `f64` Unseen `E_U` (`digits`) | Max ULP (`float64`) | Không cực điểm (`IV`) | Cận Interval Proof (`IV` digits) |
|---|---:|---:|:---:|---:|
| Paper `exp2` (`10 ops`) | `5.11e-15` (`14.29`) | `24 ulp(f)` | Có | `8.09e-12` (`11.09`) |
| Paper `cos` (`11 ops`) | `6.16e-13` (`12.21`) | `2.77e3 ulp(1)` | Có | `6.19e-13` (`12.21`) |
| Paper `cos` (`13 ops`) | `1.44e-13` (`12.84`) | `6.47e2 ulp(1)` | Có | `1.44e-13` (`12.84`) |
| Paper `erf` (`5 ops`) | `4.65e-03` (`2.33`) | `2.09e13 ulp(1)` | Có | `4.65e-03` (`2.33`) |
| `LadderGP-evolved` `exp2` (`15 ops`, `|C|=7, |A|=2, k=4`) | `1.42e-10` (`9.85`) | `1.26e6 ulp(f)` | Có | `1.43e-10` (`9.85`) |
| `LadderGP-evolved` `exp2_wide` (`13 ops`, `|C|=5, |A|=2, k=4`) | `5.58e-06` (`5.25`) | `4.43e10 ulp(f)` | Có | `6.20e-03` (`2.21`) |
| `LadderGP-evolved` `cos` (`16 ops`, `|C|=7, |A|=3, k=3`) | `9.24e-08` (`7.03`) | `4.16e8 ulp(1)` | Có | `9.24e-08` (`7.03`) |
| `LadderGP-evolved` `cos_wide` (`15 ops`, `|C|=9, |A|=3, k=2`) | `2.47e-06` (`5.61`) | `1.11e10 ulp(1)` | Có | `2.48e-06` (`5.60`) |
| `LadderGP-evolved` `erf` (`12 ops`, `|C|=12, k=0`) | `2.82e-04` (`3.55`) | `1.27e12 ulp(1)` | Có | `2.83e-04` (`3.55`) |
| `LadderGP-evolved` `tanh` (`13 ops`, `|C|=13, k=0`) | `1.28e-04` (`3.89`) | `9.75e11 ulp(f)` | Có | `1.28e-04` (`3.89`) |
| `LadderGP-evolved` `log1p` (`16 ops`, `|C|=10, |A|=3, k=2`) | `1.63e-05` (`4.79`) | `1.39e11 ulp(f)` | **Không (POLE/FAIL)** | `-` |

---

## Nhóm 5: Đối chiếu 5 họ Baseline Người Làm (*Human-Crafted Numerical Baselines*, 9/9 hàm)

*Nguồn chi tiết: [`../baseline/results/HUMAN_BASELINES_SUMMARY.md`](../baseline/results/HUMAN_BASELINES_SUMMARY.md) (mọi baseline được dựng thành DAG `laddergp.dag.Prog` trên `{+, -, *, /, sqrt}` và đánh giá trên đúng lưới `unseen_test(100_001)` `float64`).*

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

- **Điểm nổi bật đối chiếu người làm:** Trên **`exp2_wide` `(0, 8]`**, các phương pháp cổ điển không co rút miền (`Poly Minimax` `22.20`, `Padé` `11.22`, `Rational Minimax` `27.94`, `Continued Frac` `12.09`) đều sụp đổ, trong khi `LadderGP-evolved` (`55.06` median / `77.05` union) **tự khám phá Scaling-and-Squaring mà không cần tri thức trước**, bám sát baseline người làm chuyên biệt `S&S (Minimax)` (`56.11`). Trên `erf` và `airy`, cả `LadderGP-evolved` lẫn `FlatGP` đều vượt toàn bộ các họ đa thức/hữu tỉ cổ điển. *(† `log1p` S&S dùng `sqrt(1+x)-1` nằm ngoài tập toán tử mặc định của `log1p`.)*

---

## Nhóm 6: Component Ablation (`19 runs`, ghép cặp `N=5 vs N=5` trên seeds `0..4`, `300s`, `workers=8`)

*Nguồn chi tiết: [`SUMMARY_ABLATION_300S.md`](SUMMARY_ABLATION_300S.md). Mỗi biến thể tắt đúng 1 thành phần của `LadderGP-evolved`; $\delta < 0$ nghĩa là tắt thành phần làm **giảm** HV (`m=19` kiểm định Holm-Bonferroni).*

| Biến thể Ablation | Target | Cửa sổ | Full `LadderGP-evolved` (N=5) | Ablation Median (IQR) | Delta Median | `p_raw` | `p_Holm` (`m=19`) | Cliff's $\delta$ [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Powell (no-LM)** (`--no-lm`) | `exp2` | `7..16` | `90.57` (87.23–108.17) | **`47.61`** (46.09–48.82) | `-42.96` | `0.0079` | `0.1508` | `-1.000 [-1.00, -1.00]` |
| **Powell (no-LM)** (`--no-lm`) | `cos` | `7..16` | `88.77` (87.90–100.09) | **`29.57`** (26.86–32.09) | `-59.20` | `0.0079` | `0.1508` | `-1.000 [-1.00, -1.00]` |
| **Powell (no-LM)** (`--no-lm`) | `erf` | `5..16` | `59.91` (56.99–61.14) | **`27.24`** (27.21–30.16) | `-32.67` | `0.0079` | `0.1508` | `-1.000 [-1.00, -1.00]` |
| **Powell (no-LM)** (`--no-lm`) | `exp2_wide` | `7..16` | `54.92` (52.41–59.02) | **`22.38`** (21.25–22.70) | `-32.55` | `0.0079` | `0.1508` | `-1.000 [-1.00, -1.00]` |
| **No Lawson** (`--no-lawson`) | `exp2` | `7..16` | `90.57` | **`115.44`** (115.12–116.04) | `+24.87` | `0.0159` | `0.2381` | `+0.920 [+0.52, +1.00]` |
| **No Lawson** (`--no-lawson`) | `cos` / `erf` / `exp2_wide` | — | `88.77` / `59.91` / `54.92` | `105.01` / `61.35` / `56.63` | `+16.24` / `+1.44` / `+1.71` | `>= 0.1508` | `1.0000` | `-0.040 .. +0.600` |
| **No Racing** (`--no-race`) | 4 hàm | — | `90.57` / `88.77` / `59.91` / `54.92` | **`115.74`** / `95.93` / `59.99` / `57.83` | `+25.17` / `+7.16` / `+0.08` / `+2.91` | `>= 0.3095` | `1.0000` | `+0.120 .. +0.440` |
| **No Fingerprint** (`--no-fp`) | 4 hàm | — | `90.57` / `88.77` / `59.91` / `54.92` | `98.75` / `94.62` / `57.42` / `57.52` | `+8.18` / `+5.85` / `-2.50` / `+2.60` | `>= 0.4206` | `1.0000` | `-0.120 .. +0.360` |
| **No Pull-back** (`--no-pullback`) | `exp2` / `cos` / `exp2_wide` | `7..16` | `90.57` / `88.77` / `54.92` | **`109.97`** / `91.11` / `57.74` | `+19.40` / `+2.34` / `+2.81` | `0.0556` (`exp2`) | `0.7778` | `+0.040 .. +0.760` |

- **Kết luận Ablation:** (1) **Jacobian giải tích + Levenberg-Marquardt (`LM`)** là thành phần **bắt buộc** quyết định năng lực tìm kiếm — bỏ LM thay bằng Powell khiến hiệu năng **sụp đổ 100% cặp thử (`Cliff's delta = -1.000` trên cả 4/4 hàm)**; (2) Với ngân sách cố định `300s`, tắt **Lawson**, **Racing**, **Fingerprint**, hoặc **Pull-back** làm **tăng** thông lượng đánh giá cá thể nên không giảm HV (thậm chí đẩy median `exp2` từ `90.57` lên `115.44`, `115.74`, `109.97` — định hướng mặc định ưu tiên `--no-lawson` cho tìm kiếm độ chính xác cao).

---

## Nhóm 7: Thực nghiệm Ưu tiên 1 (H3) — `exp2` Độ chính xác mở rộng `106-bit double-double` (`5 seeds × 300s`, `K=6`, `LA=3`, `cmax=16`)

*Nguồn chi tiết: [`SUMMARY_EXP2_DD.md`](SUMMARY_EXP2_DD.md) & [`exp2_dd_comparison.png`](exp2_dd_comparison.png). Cả hai biến thể chạy cùng chế độ `--no-lawson --precision dd`: tinh chỉnh ứng viên `< 1e-10` và đánh giá `unseen_test(100_001)` bằng số học `double-double` (`~31.9` chữ số, tháo bỏ trần `float64 ~1e-16`).*

| Cửa sổ đánh giá | `LadderGP-evolved (dd)` (`K=6`) | `FlatGP (no-amp, dd)` (`K=0`) | `p_raw` | Cliff's $\delta$ [95% CI] | Chênh lệch (`evolved - FlatGP`) |
|---|---:|---:|---:|---:|---:|
| `HV(7..16)` | **`128.03`** (128.03–128.03) | `91.48` (88.43–93.08) | **`0.0079`** | **`+1.000 [+1.00, +1.00]`** | **`+36.55`** |
| `HV(11..16)` *(vùng H3 > 10 ops)* | **`89.88`** (89.88–89.88) | `60.37` (58.89–61.15) | **`0.0079`** | **`+1.000 [+1.00, +1.00]`** | **`+29.52`** |

- **Combined Pareto Front `7..15` ops (`digits = -log10(E_U)`):**
  - `7 ops`: `7.71` vs `7.71` | `10 ops`: **`11.37`** vs `9.33` (`+2.03`) | `11 ops`: **`12.57`** vs `9.87` (`+2.70`) | `12 ops`: **`13.78`** vs `10.15` (`+3.62`) | `13 ops`: **`14.98`** vs `11.49` (`+3.49`) | `14 ops`: **`16.18`** (`6.56e-17`) vs `11.50` (`+4.69`) | `15 ops`: **`17.39` (`4.05e-18`)** vs `-`.
- **Cơ chế & Kiểm chứng độc lập (`mpmath` 60 chữ số):**
  1. Trong `float64`, `LadderGP-evolved` bị chặn quanh `13.3–13.5` chữ số do triệt tiêu ULP trong phép nâng lũy thừa `g(x)^(2^k)`; ở `106-bit dd`, **cả `5/5` seeds** (`seed 0..4`) giữ độ dốc đều `~1.20 digits/op` vượt thẳng qua trần `float64` (`~16` chữ số) tới **`17.39` chữ số** (`22/22` điểm front `ops >= 11` dùng `k > 0`; `FlatGP` dùng `0/23` và không seed nào vượt `11.50` dù đánh giá gấp ~3x ứng viên: `26.8k–29.9k` vs `7.5k–10.1k`).
  2. Kiểm chứng độc lập chương trình `15` ops của `seed 0` (`|C|=5` với `4` hằng số, `amp(y)=y^4`, `k=5` $\Rightarrow y^{1024}$) bằng `mpmath` 60 chữ số trên `2,000` điểm xác nhận `max_rel = 4.052992e-18` (`17.392` digits) — cấu trúc tự khám phá khớp phân thức liên tục Bernoulli $\frac{1}{e^u-1} \approx \frac{1}{u} - \frac{1}{2} + \frac{u}{12}$ với tỷ lệ `c4/c2 = 0.0006769015435155717` đúng $\ln(2)/1024$ tới **16 chữ số**.

---

## Định hướng hoàn thiện cho bài báo GECCO 2027

- **Thông điệp trung tâm vững chắc & trung thực:**
  1. **Động cơ fit giải tích + LM là nền tảng quyết định hiệu năng ở ngân sách nhỏ (`0.67 core-hours/seed`):** Component Ablation chứng minh tắt LM khiến hiệu năng sụp đổ 100% (`Cliff's delta = -1.000`), còn `LadderGP`/`FlatGP` tự cạnh tranh ngang hoặc vượt 5 họ baseline người làm cổ điển trên nhiều hàm (và tự tái khám phá Scaling-and-Squaring trên `exp2_wide`).
  2. **Kết quả âm có điều kiện trong `float64` trên miền hẹp `(0, 1]`:** Trên 4/7 hàm chuẩn `float64` (`tanh`, `log1p`, `bessel`, `airy`), `FlatGP (no-amp)` vượt rõ ràng (`p_Holm <= 0.0113`), hòa trên `exp2`, `cos`, và `erf` thắng nhờ ngách `k=0` (chỉ `25%` điểm `cmin+` dùng `k>0`).
  3. **Xác nhận tích cực của Amplifier trong 2 chế độ bài toán đúng bản chất (H3 & Miền rộng):** (a) **`exp2_wide` `(0, 8]`** (`p_Holm = 0.0057`, `100%` điểm `7+` dùng `k > 0`, tự phát hiện Scaling-and-Squaring sánh ngang baseline người làm); và (b) **`exp2` độ chính xác mở rộng `106-bit dd`** (`p = 0.0079`, `delta = +1.000`, `5/5` seeds đạt `17.39` chữ số ở `15 ops` vượt trần `float64`, `+4.69` chữ số tại `14 ops` so với `FlatGP`).
- **Việc còn lại (Ưu tiên 2 trước khi nộp bài):** Baseline ngoài cùng ngân sách (`AutoNumerics-Zero` gốc, `PySR`, `Operon`), đường cong HV theo thời gian (`60–1200s`), bổ sung chứng minh interval cho `exp2 dd` `15 ops` & `sqrt`/`bessel`/`airy`, và mở rộng `LadderGP-seeded` lên `N=10` seeds.
