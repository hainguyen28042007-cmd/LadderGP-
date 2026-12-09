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

## Định hướng hoàn thiện cho bài báo GECCO 2027

- **Thông điệp trung tâm trung thực & vững trước phản biện:**
  1. **Khung tìm kiếm hiệu quả ở ngân sách thấp (`0.67 core-hours/seed`):** Đạt ~53%–86% `Paper HV` trên các front đa điểm nhờ vòng fit giải tích + LM/Lawson + racing + fingerprint (cần ablation tách từng thành phần ở bước tiếp theo).
  2. **Kết quả âm có điều kiện của amplifier tiến hóa trên miền hẹp `(0, 1]`:** Trên 4/7 hàm chuẩn (`tanh`, `log1p`, `bessel`, `airy`), `FlatGP (no-amp)` vượt rõ ràng (`p_Holm <= 0.0113`), và hòa trên `exp2`, `cos`.
  3. **Tín hiệu dương rõ rệt trên miền rộng `exp2_wide` `(0, 8]` (`p_Holm = 0.0057`, `100%` điểm front `7+` dùng `k > 0`):** Gợi mở hướng mở rộng sang *range/input-reduction ladder* và kiểm chứng đa độ chính xác (`double-double` / `mpmath` để vượt trần `float64 ~1e-16` ở `11+ ops` của `2^x`).
- **Việc cần làm tiếp:** Ablation từng thành phần (`no-LM/CMA-ES`, `no-racing`, `no-fp`, `no-pullback`, `HV theo thời gian`), baseline ngoài (`AutoNumerics-Zero`, `PySR`, `scaling-and-squaring`), bổ sung chứng minh interval cho `sqrt`/`bessel`/`airy`, và mở rộng `LadderGP-seeded` lên `N=10` seeds.
