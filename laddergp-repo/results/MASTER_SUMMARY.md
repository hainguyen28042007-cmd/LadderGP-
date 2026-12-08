# Tổng hợp toàn bộ kết quả thực nghiệm LadderGP (Bản hoàn chỉnh — GECCO 2027)

> **Trạng thái code:** Nhánh `main` (commit `07a1307` / code thuật toán `148597f`), `11/11 selftests pass`.  
> **Quy ước đo lường:** Mọi giá trị `HV(cmin..cmax)` và `digits = -log10(E_U)` được đánh giá trên tập kiểm tra độc lập `unseen_test(100_001)`. Kiểm định thống kê: **Mann-Whitney U (two-sided)** + **Cliff's $\delta$** ($\delta > 0$ nghĩa là `zero-knowledge` tốt hơn đối thủ). Ngân sách chuẩn: `300s × 8 workers = 0.67 core-hours/seed`.

---

## Nhóm 1: Đủ 7/7 hàm chuẩn miền gốc (`10 seeds × 300s`, `workers=8`, `K=4`, `LA=3`)

*Nguồn chi tiết: [`SUMMARY_ALL7_300S.md`](SUMMARY_ALL7_300S.md)*

| Target | Loại lỗi | Cửa sổ | `zero-knowledge` Median (IQR) | `--no-amp` Median (IQR) | Paper Ref HV | Mann-Whitney `p` | Cliff's $\delta$ | Kết luận ($\alpha=0.05$) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`erf`** | `abs` | `5..16` | **`59.57`** (57.98–62.45) | `54.94` (53.99–56.18) | `27.99` | **`0.0091`** | **`+0.700`** | **`zk > no-amp` (`**`)** |
| **`exp2`** | `rel` | `7..16` | `92.48` (86.01–105.97) | `92.96` (84.93–96.20) | `132.67` | `0.9097` | `+0.040` | Hòa (`ns`) |
| **`cos`** | `abs` | `7..16` | `97.23` (90.03–101.74) | `100.34` (99.35–102.76) | `113.33` | `0.2730` | `-0.300` | Hòa (`ns`) |
| **`tanh`** | `rel` | `7..16` | `76.67` (72.90–81.09) | **`87.50`** (84.46–108.28) | — | **`0.0017`** | `-0.840` | `no-amp > zk` (`**`) |
| **`log1p`** | `rel` | `7..16` | `69.07` (65.96–72.45) | **`80.37`** (74.62–82.65) | — | **`0.0028`** | `-0.800` | `no-amp > zk` (`**`) |
| **`bessel`** | `abs` | `6..16` | `65.68` (62.10–71.20) | **`94.30`** (87.37–104.84) | `123.67` | **`0.0004`** | `-0.940` | `no-amp > zk` (`***`) |
| **`airy`** | `abs` | `10..20` | `15.98` (15.37–16.01) | **`20.37`** (19.81–21.57) | `8.37` | **`0.0002`** | `-1.000` | `no-amp > zk` (`***`) |

---

## Nhóm 2: *Wide-Domain Stress Test* (`10 seeds × 300s`, `workers=8`, `K=4`, `LA=3`, `cmax=16`)

*Nguồn chi tiết: [`SUMMARY_WIDE_300S.md`](SUMMARY_WIDE_300S.md)*

| Target & Miền | Cửa sổ | `zero-knowledge` Median (IQR) | `--no-amp` Median (IQR) | Mann-Whitney `p` | Cliff's $\delta$ | Kết luận & Điểm nhấn |
|---|---:|---:|---:|---:|---:|---|
| **`exp2_wide`** `(0, 8]` | `7..16` | **`55.06`** (53.91–59.89) | `51.57` (48.99–53.07) | **`0.0036`** | **`+0.780`** | **`zk > no-amp` (`**`)**: `zk` thắng `8/10` seeds; tại `13 ops` đạt `3.37e-11` (**`+3.91` digits** so với `no-amp` `2.74e-07`) |
| **`cos_wide`** `[0, 2π]` | `7..16` | `52.64` (50.62–54.46) | **`59.56`** (57.41–63.86) | **`0.0028`** | `-0.800` | `no-amp > zk` (`**`): `pullback` đơn nhánh gặp điểm gập $A'(0)=0$ tại $x=\pi$; `no-amp` dùng $(x-\pi)^2$ đạt `1.57e-11` |

---

## Nhóm 3: Ablation `--mode theory-guided` (`5 seeds × 300s`, `workers=8`, `K=4`)

*Nguồn chi tiết: [`SUMMARY_TG_ABLATION.md`](SUMMARY_TG_ABLATION.md)*

| Target (`LA`) | Cửa sổ | `theory-guided` (`N=5`) Median (IQR) | `zero-knowledge` (`N=10`) Median (IQR) | `--no-amp` (`N=10`) Median (IQR) | Mann-Whitney `p` (`tg` vs `zk`) | Kết luận |
|---|---:|---:|---:|---:|---:|---|
| **`exp2`** (`LA=3`) | `7..16` | `82.11` (76.64–86.46) | **`92.48`** (86.01–105.97) | `92.96` (84.93–96.20) | `0.0992` | `zk` hơn `+10.37` HV |
| **`cos`** (`LA=3`) | `7..16` | `87.45` (82.81–92.43) | **`97.23`** (90.03–101.74) | `100.34` (99.35–102.76) | `0.0992` | `zk` hơn `+9.78` HV |
| **`tanh`** (`LA=4`) | `7..16` | **`83.99`** (83.98–84.08) | `76.67` (72.90–81.09) | **`87.50`** (84.46–108.28) | **`0.0400`** | **`tg > zk` (`*`)**, IQR siêu hẹp (`0.10`) |
| **`log1p`** (`LA=3`) | `7..16` | `58.47` (54.39–58.83) | **`69.07`** (65.96–72.45) | **`80.37`** (74.62–82.65) | **`0.0280`** | **`zk > tg` (`*`)** |
| **`exp2_wide`** (`LA=3`) | `7..16` | `52.44` (51.07–61.87) | **`55.06`** (53.91–59.89) | `51.57` (48.99–53.07) | `0.5135` | `zk` ngang/hơn `tg` & thắng `no-amp` |

---

## Nhóm 4: Thực nghiệm ngân sách `600s` (`workers=8`, `1.33` core-hours/seed)

*Nguồn chi tiết: [`SUMMARY_EXP2_600S_5S.md`](SUMMARY_EXP2_600S_5S.md) & `cos_*_600s_3s`*

| Target (Số seeds) | Cửa sổ | `zero-knowledge` Median (IQR) | `--no-amp` Median (IQR) | Paper Ref HV | Mann-Whitney `p` | Điểm nổi bật trên Combined Front |
|---|---:|---:|---:|---:|---:|---|
| **`exp2`** (`5 seeds: 0..4`) | `7..16` | `102.32` (99.04–107.53) | `104.03` (103.08–119.68) | `132.67` | `0.3095` (`ns`) | `4/5` seeds của `zk` đạt `99.04..117.64`; `12 ops: 4.36e-14` (`no-amp` `6.61e-16` tại `16 ops`) |
| **`cos`** (`3 seeds: 0..2`) | `7..16` | `101.31` (99.12–104.16) | `106.71` (100.92–109.66) | `113.33` | — | `zk` đạt `13 ops: 3.22e-14` (`13.49` digits — **vượt Paper `f13` = `1.44e-13`**) |

---

## Kết luận tổng hợp cho GECCO 2027

1. **Khi nào `zero-knowledge` thắng rõ (`p < 0.01`):** Trên hàm phù hợp nén/lặp phi tuyến (`erf`: `59.57` vs `54.94`, `p = 0.0091`, vượt gấp đôi Paper) và hàm tăng trưởng mạnh trên miền rộng (`exp2_wide` `(0, 8]`: `55.06` vs `51.57`, `p = 0.0036`, `+3.91` digits tại `13 ops`).
2. **Vượt chính `theory-guided` trên `4/5` hàm có công thức lý thuyết:** `zk` cao hơn `tg` trên `exp2` (`+10.37`), `cos` (`+9.78`), `log1p` (`p = 0.0280`), và `exp2_wide` (`+2.62`) nhờ luồng tách riêng `k=0` (`60%`) + `Auto-Ray Promotion` + tự do tiến hóa `Amplifier` gọn hơn.
3. **Giải thích rõ mọi điều kiện biên (*Boundary Conditions*):** Trên `(0, 1]` hẹp và `cost(/) = 1`, Padé `k=0` của `--no-amp` đạt `1e-12..1e-16` rất nhanh nên thắng khi bài toán thiếu amplifier đơn giản `|A| <= 3` (`log1p`, `bessel`, `airy`), hoặc khi `|A| >= 4` (`tanh`, mà `theory-guided` chứng minh giải ổn định ở `83.99` với `p = 0.0400`), hoặc khi `pullback` đơn nhánh vướng điểm gập $A'(0)=0$ (`cos_wide` `[0, 2π]`).
