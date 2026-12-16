# LadderGP: Lập trình Di truyền Nhận thức Khuếch đại cho Xấp xỉ Gọn các Hàm Siêu việt — Báo cáo Tổng hợp Dự án (GECCO 2027)

> **Tóm tắt định vị:** Báo cáo này hợp nhất toàn bộ thiết kế thuật toán, quy ước đo lường, dữ liệu thực nghiệm và chứng minh toán học của dự án LadderGP phục vụ bài nộp **GECCO 2027** (hạn tóm tắt `18/01/2027`, bản đầy đủ `25/01/2027`). Kết quả thực nghiệm cho thấy bức tranh hai mặt nhất quán: trên các hàm chuẩn miền hẹp trong `float64`, tìm kiếm không khuếch đại (`FlatGP`) ngang bằng hoặc vượt trội hơn (`4/7` hàm, $p_{\mathrm{Holm}} \le 0.0113$); ngược lại, cơ chế khuếch đại tiến hóa tạo lợi thế rõ rệt và có ý nghĩa thống kê khi mục tiêu vượt trần làm tròn `float64` ở độ chính xác mở rộng `106-bit double-double` tại ngân sách chuẩn `300s` (lặp lại trên 10 held-out seed `100..109`, $p_{\mathrm{Holm}} = 0.0421$, Cliff's $\delta = +0.660$) và khi cần thu hẹp miền xấp xỉ rộng cho $2^x$ — thể hiện qua hiện tượng đảo dấu rõ từ `(0, 1]` sang toàn bộ dải `(0, 2]..(0, 16]` ($\Delta\mathrm{HV} = +3.49$ đến $+13.13$, $\delta = +0.780$ đến $+1.000$, lặp lại trên held-out `exp2_wide` `100..109` với $p_{\mathrm{Holm}} = 0.0423$). Đồng thời, kiểm chứng liên tục bằng Taylor Model bậc 10 xác nhận `304/310` (`98.1%`) chương trình đỉnh sạch cực điểm và chứng minh cận chặt tới `2.82e-19` (`18.55` chữ số).

---

## 1. Bối cảnh Bài toán và Khái niệm Hệ thống

### 1.1. Bài toán xấp xỉ hàm siêu việt và khoảng trống từ AutoNumerics-Zero

Mục tiêu của bài toán là tự động tìm các chương trình số học ngắn gọn chỉ sử dụng các phép toán phần cứng cơ bản $\{+, -, \times, \div\}$ (bổ sung $\sqrt{\cdot}$ riêng cho hàm Bessel $I_{1/2}$) để xấp xỉ một hàm siêu việt cho trước $g(x)$ trên một đoạn bị chặn $D$, đánh đổi giữa hai mục tiêu: **số phép toán** ($c$) và **độ chính xác** ($a = -\log_{10} E$, tương ứng số chữ số thập phân chính xác). Kết quả trên miền hẹp (như $(0,1]$ cho $2^x$ hay $[0, \pi/2]$ cho $\cos x$) có thể mở rộng ra toàn trục thực $\mathbb{R}$ bằng *range reduction*.

Nghiên cứu tiền nhiệm **AutoNumerics-Zero** (Real et al., ICML 2026) chứng minh lập trình di truyền (Genetic Programming) xuất phát từ chương trình rỗng có thể tìm ra công thức $2^x$ ở $10$ phép toán chính xác tới `5.4e-15` (~$14.3$ chữ số), nhưng tiêu tốn khoảng **$6{,}000$ core-days** (~$1.44 \times 10^5$ core-hours). Phân tích giải phẫu các chương trình in trong bài báo gốc cho thấy nguyên nhân chính: toàn bộ Pareto front `7..10` phép toán của $2^x$ thực chất chỉ là **một lõi hữu tỉ `7` phép toán duy nhất theo sau bởi $k = 0, 1, 2, 3$ bước bình phương lặp**. Vì AutoNumerics-Zero dùng đồ thị tính toán phẳng (*flat DAG*) và tối ưu hằng số không đạo hàm CMA-ES nên mỗi bậc $k$ phải được tiến hóa lại từ đầu một cách độc lập.

### 1.2. Các biến thể tìm kiếm: `LadderGP-evolved`, `FlatGP` và `LadderGP-seeded`

Để tham số hóa cấu trúc lặp một cách tường minh mà không đưa trước công thức toán học của hàm mục tiêu, một cá thể trong LadderGP được biểu diễn bởi bộ ba $(C, A, k)$ thực thi hàm hợp:

$$f_k(x; \theta, \beta) = A_{\beta_k}\!\left(\cdots A_{\beta_1}(C(x; \theta))\cdots\right), \qquad k \in \{0, \dots, K\}, \qquad \mathrm{cost}(f_k) = |C| + k \cdot |A|$$

trong đó:
- **Lõi $C(x; \theta)$** (*core DAG*): đồ thị tính toán có hướng không chu trình (DAG) biểu diễn hàm cơ sở với bộ tham số $\theta$.
- **Bộ khuếch đại $A(y; \beta)$** (*amplifier DAG*): DAG nhỏ một đầu vào ($|A| \le L_A$, mặc định $L_A = 3$) khởi tạo từ hàm đồng nhất ($A(y) = y$), biến đổi qua cùng tập đột biến ngẫu nhiên như lõi (thêm/xóa/nối lại nút), không được cấp trước bất kỳ đồng nhất thức toán học nào.
- **Số tầng lặp $k$**: khi $k = 0$, $f_0 \equiv C$, thu về đúng không gian chương trình phẳng của AutoNumerics-Zero. Đánh giá một cặp cấu trúc $(C, A)$ đồng thời sinh ra cả một *tia* (*ray*) gồm $K+1$ ứng viên $k = 0, \dots, K$ đưa vào archive.

Dựa trên biểu diễn này, báo cáo đối chiếu ba cấu hình thuật toán dùng chung một lõi động cơ tìm kiếm (`proposed/laddergp/search.py`):
1. **`LadderGP-evolved`** *(cờ CLI `--mode zero-knowledge`)*: Hệ thống đầy đủ có cả lõi $C$ và bộ khuếch đại $A$ tiến hóa, phân bổ $60\%$ luồng đánh giá cho luồng lõi ($k=0$) và $40\%$ cho luồng khuếch đại ($k>0$). *(Lưu ý thuật ngữ: khác với "zero-knowledge" trong bài báo gốc vì LadderGP đưa vào cấu trúc lặp chương trình bậc cao như một tiên nghiệm về biểu diễn phần mềm, không phải tiên nghiệm về toán học).*
2. **`FlatGP (no-amp)`** *(cờ CLI `--no-amp`)*: **Baseline đối chứng phẳng tuyệt đối công bằng.** `FlatGP` tắt hoàn toàn bộ khuếch đại ($k \equiv 0$, $A \equiv \mathrm{id}$, tắt phép gấp `fold` và thăng hạng tự động), nhưng **chia sẻ chính xác cùng toàn bộ các cải tiến kỹ thuật khác của LadderGP**: cùng bộ tối ưu hằng số Jacobian giải tích Levenberg–Marquardt (`LM`) + tái trọng số `Lawson`, cùng cơ chế lọc `Racing` hai tầng, cùng `Fingerprint` khử trùng lặp, và cùng **`Dual-niche Archive`** (duy trì hai ngách riêng cho đa thức thuần túy và hàm hữu tỉ có phép chia, chọn cá thể cha mẹ theo tỷ lệ `50/50`). Mọi khác biệt giữa `LadderGP-evolved` và `FlatGP` vì vậy chỉ phản ánh tác động thuần túy của gen khuếch đại.
3. **`LadderGP-seeded`** *(cờ CLI `--mode theory-guided`)*: Biến thể có khởi tạo quần thể bằng các mẫu bộ khuếch đại giải tích đã biết (ví dụ $y^2$ hoặc $y^2 - \beta$) với hằng số tự do để đánh giá xem việc "mớm sẵn cấu trúc lặp" có thắng được việc tự tiến hóa từ đầu hay không.

### 1.3. Các thành phần tối ưu trong vòng trong (đối tượng của Component Ablation)

- **Levenberg–Marquardt giải tích (`LM`):** Vòng tối ưu hằng số liên tục dùng Jacobian chính xác tính theo chế độ tiến (forward-mode tangent) thay cho CMA-ES không đạo hàm (`AN0`) hoặc thuật toán `Powell` (`--no-lm`).
- **Tái trọng số Lawson (`Lawson`):** Cập nhật trọng số mẫu bình phương tối thiểu lặp theo độ lớn sai số dư nhằm xấp xỉ nghiệm minimax ($L_\infty$) thay cho nghiệm bình phương tối thiểu thông thường (`--no-lawson`).
- **Sàng lọc hai tầng (`Racing`):** Đánh giá sơ bộ nhanh ứng viên trên $48$ nút Chebyshev ($20$ bước) trước khi đầu tư trọn vẹn $300$ nút; tắt bằng `--no-race`.
- **Khởi tạo ấm nghịch đảo (`Pull-back`):** Giải ngược $g_k = A^{-k} \circ g$ bằng phương pháp Newton 1 chiều để ước lượng nghiệm khởi đầu cho tầng kế tiếp mà không bị khuếch đại sai số dư; tắt bằng `--no-pullback`.
- **Nhận dạng họ hàm (`Fingerprint`):** Tính bất biến hạng Jacobian trên trường nguyên tố để phát hiện hằng số dư thừa và tái sử dụng nghiệm đã fit của các DAG cùng họ; tắt bằng `--no-fp`.

---

## 2. Giao thức Thực nghiệm và Định nghĩa Thông số trong Bảng

Toàn bộ kết quả trong các bảng sau tuân thủ một giao thức đánh giá thống nhất:
- **Hàm mục tiêu, Miền ($D$) và Chỉ số lỗi (`rel` vs `abs`):** Độ chính xác của chương trình $f$ đối với hàm mục tiêu $g$ được đánh giá trên tập kiểm tra độc lập dày **$U = 100{,}001$ điểm** (`unseen_test`), tách biệt hoàn toàn với tập huấn luyện và tập kiểm định nội bộ trong quá trình tìm kiếm:
  - *Lỗi tương đối (`rel`)*: $E_{\mathrm{rel}} = \max_{x \in U} |f(x) - g(x)| / |g(x)|$, áp dụng cho $2^x$, $\tanh x$, $\ln(1+x)$ (các hàm dương trên miền xét, đảm bảo số chữ số có nghĩa sau range reduction).
  - *Lỗi tuyệt đối (`abs`)*: $E_{\mathrm{abs}} = \max_{x \in U} |f(x) - g(x)|$, áp dụng cho $\cos x$, $\operatorname{erf}(x)$, $\operatorname{Ai}(-7x)$, $I_{1/2}(x)$ (các hàm có nghiệm $0$ hoặc tiệm cận $0$ trên miền xét).
  - *Độ chính xác quy đổi sang chữ số thập phân (`digits`)*: $a(c) = -\log_{10} E_U(c)$ tại tổng chi phí $c$ phép toán.
- **Siêu thể tích rời rạc (`HV`):** Thước đo tổng hợp toàn Pareto front trong cửa sổ độ chính xác cao $[c_{\min}..c_{\max}]$ là **tổng chiều cao đường bao độ chính xác tích lũy không giảm** theo từng bước chi phí nguyên $c$:

$$\mathrm{HV}(c_{\min}..c_{\max}) = \sum_{c = c_{\min}}^{c_{\max}} a^*(c), \qquad a^*(c) = \max\!\left(0,\; \max_{1 \le c' \le c} \left(-\log_{10} E_U(c')\right)\right)$$

Cửa sổ $[c_{\min}..c_{\max}]$ bám sát vùng ứng dụng thực tế của bài báo gốc (`7..16` cho `exp2`, `cos`, `tanh`, `log1p`, `exp2_wide`, `cos_wide`; `5..16` cho `erf`; `6..16` cho `bessel`; `10..20` cho `airy`). Giá trị `HV(7..16) = 100` có nghĩa đường bao Pareto đạt trung bình $10.0$ chữ số chính xác trên $10$ mức phép toán từ $7$ đến $16$.
- **Ngân sách & Tập Seed:** Ngân sách chuẩn là `300s × 8 workers = 0.67 core-hours/seed` (với $K=4, L_A=3, c_{\max}=16$ ở `float64`, trừ khi ghi chú khác). Các thí nghiệm kiểm chứng độc lập sử dụng **tập held-out `100..109`** ($N=10$) tách biệt với tập phát triển `0..9`.
- **Chỉ số thống kê trong bảng:**
  - `Med (IQR)`: Trung vị và khoảng tứ phân vị ($Q_{25}\text{--}Q_{75}$) qua $N$ seed độc lập.
  - `p_raw` và `p_Holm (m)`: Giá trị $p$ thô từ kiểm định phi tham số Mann–Whitney U hai phía, và giá trị $p$ sau hiệu chỉnh đa kiểm định **Holm–Bonferroni** cho họ gồm $m$ phép so sánh ($\alpha = 0.05$; `ns` = không có ý nghĩa thống kê).
  - `Cliff's δ [95% CI]`: Độ lớn tác động phi tham số trong $[-1, +1]$ ($\delta > 0$ nghĩa là nhóm đầu có xu hướng cao hơn nhóm đối chứng; $\delta = +1.0$ nghĩa là $100\%$ cặp seed của nhóm đầu thắng nhóm sau), kèm khoảng tin cậy Bootstrap $95\%$ ($B=4{,}000$).
  - `Union` vs `Median`: Cột `Union` (hay *Đỉnh Union Front*) là đường bao hợp nhất tốt nhất qua tất cả $N$ seed — phản ánh khả năng tìm được cấu trúc xuất sắc ở seed tốt nhất, **không dùng để so sánh ngang hàng 1-1** với baseline chạy tất định một lần; mọi so sánh 1-1 đều dùng `Median`.
- **Tham số `Paper HV`, Baseline người làm & Baseline ngoài:**
  - `Paper HV`: Chỉ tính trên các hàm mà AutoNumerics-Zero công bố front đa điểm (`exp2`: `132.67` ở cửa sổ `7..16`, hoặc `152.21` ở toàn dải `2..16` trên `test(4001)`; `cos`: `113.33`; `bessel`: `123.67`); bỏ qua trên `erf` và `airy` vì bài báo chỉ in duy nhất $1$ chương trình mỗi hàm.
  - `Human Baselines`: 5 họ xấp xỉ giải tích cổ điển (`Poly Minimax`, `Padé [L/M]`, `Rational Minimax`, `Continued Fractions`, và `Scaling-and-Squaring` kết hợp `Padé` hoặc `Minimax`).
  - `AN0-reimpl` & `PyOperon`: `AN0-reimpl` là bản cài lại không gian phẳng $k=0$ dùng CMA-ES không Jacobian (chưa chạy trực tiếp mã nguồn phân tán gốc của AN0); `PyOperon` là công cụ GP cây biểu thức tối ưu theo hàm mất mát `float32` (cộng tùy chọn tinh chỉnh lại hằng số bằng LM `float64`). Cả hai chạy ở đúng cùng ngân sách `300s × 8 workers`.
- **Độ chính xác mở rộng `106-bit dd`, `Max ULP` và Chứng minh Interval (`IV`, `POLE/FAIL`):**
  - `106-bit dd`: Chế độ dùng số học double-double (~$31$ chữ số thập phân) ở khâu tinh chỉnh cuối (`dd_polish`) và đánh giá `unseen_test`. Thí nghiệm này định vị cho **thư viện toán học độ chính xác mở rộng (`double-double`, `quad`)**, không dùng để thay thế `float64` chuẩn vì $1$ phép toán `dd` tốn chi phí thực thi gấp $\sim 10\text{--}20\times$ `float64`. Báo cáo ghi song song cả sai số trong `dd` và sai số khi thực thi đúng chương trình đó trong `float64`.
  - `Max ULP`: Sai số lớn nhất đo theo đơn vị *Units-in-the-Last-Place* của chuẩn IEEE-754 `float64` ($1\text{ ULP}$ = khoảng cách tới số `float64` gần nhất kế tiếp), giúp lượng hóa mức khuếch đại sai số làm tròn qua $k$ tầng lặp.
  - `IV Bound (ô)` & `POLE/FAIL`: Cận trên sai số liên tục nghiêm ngặt trên toàn miền chứng minh bằng **Taylor Model bậc 10** (`mpmath.iv`, $60$ chữ số, chia nhánh thích nghi tối đa `ô` hộp con). Nếu mẫu số của phép chia triệt tiêu tại một điểm trong miền liên tục mà lưới lấy mẫu rời rạc vô tình bước qua, hệ thống đánh dấu `POLE/FAIL`.

---

## 3. Kết quả Thực nghiệm

### 3.1. Bảy hàm chuẩn miền gốc (`float64`, `300s`), mở rộng `600s` và miền rộng (`Wide-Domain`)

Bảng 1 tổng hợp hiệu năng giữa `LadderGP-evolved` và `FlatGP (no-amp)` trên `7/7` hàm chuẩn ở điều kiện `float64` tiêu chuẩn, cùng các mở rộng thời gian (`600s`) và miền rộng (`exp2_wide`, `cos_wide`).

| Target (Miền) | Lỗi | Ngân sách (`N`) | Cửa sổ | `LadderGP-evolved` Med (IQR) | `FlatGP (no-amp)` Med (IQR) | Paper `HV`* | `p_raw` | `p_Holm` | Cliff's $\delta$ [95% CI] | Kết luận & Đỉnh Union (`evolved` vs `FlatGP`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`erf`** `(0.0005, 2]` | `abs` | `300s` (`10`) | `5..16` | **`59.57`** (57.98–62.45) | `54.94` (53.99–56.18) | `-` | `0.0091` | **`0.0273`** | `+0.700 [+0.26, +1.00]` | **`evolved (*)`**: `16op` **8.14** vs `7.15` dig |
| **`exp2`** `(0.00025, 1]` | `rel` | `300s` (`10`) | `7..16` | `92.48` (86.01–105.97) | `92.96` (84.93–96.20) | `132.67` | `0.9097` | `0.9097` | `+0.040 [-0.48, +0.56]` | Hòa (`ns`): `16op` `13.47` vs `14op` **14.56** |
| **`cos`** `[0, π/2]` | `abs` | `300s` (`10`) | `7..16` | `97.23` (90.03–101.74) | `100.34` (99.35–102.76) | `113.33` | `0.2730` | `0.5461` | `-0.300 [-0.78, +0.24]` | Hòa (`ns`): `14op` `13.29` vs `15op` **14.89** |
| **`tanh`** `(0.00025, 1]` | `rel` | `300s` (`10`) | `7..16` | `76.67` (72.90–81.09) | **`87.50`** (84.46–108.28) | `-` | `0.0017` | **`0.0085`** | `-0.840 [-1.00, -0.52]` | **`FlatGP (**)`**: `12op` `9.94` vs `15op` **14.73** |
| **`log1p`** `(0.00025, 1]` | `rel` | `300s` (`10`) | `7..16` | `69.07` (65.96–72.45) | **`80.37`** (74.62–82.65) | `-` | `0.0028` | **`0.0113`** | `-0.800 [-1.00, -0.48]` | **`FlatGP (*)`**: `14op` `9.36` vs `15op` **11.68** |
| **`bessel`** `(0.00025, 1]` | `abs` | `300s` (`10`) | `6..16` | `65.68` (62.10–71.20) | **`94.30`** (87.37–104.84) | `123.67` | `0.0004` | **`0.0026`** | `-0.940 [-1.00, -0.76]` | **`FlatGP (**)`**: `16op` `9.90` vs `14op` **15.05** |
| **`airy`** `(0.00025, 1]` | `abs` | `300s` (`10`) | `10..20` | `15.98` (15.37–16.01) | **`20.37`** (19.81–21.57) | `-` | `0.0002` | **`0.0013`** | `-1.000 [-1.00, -1.00]` | **`FlatGP (**)`**: `18op` `1.84` vs `20op` **2.94** |
| **`exp2` (600s)** | `rel` | `600s` (`5`) | `7..16` | `102.32` (99.04–107.53) | `104.03` (103.08–119.68) | `132.67` | `0.3095` | `-` | `-0.440 [-1.00, +0.28]` | Không giao nhau tại `float64` (`13.36` vs `15.18`) |
| **`cos` (600s)** | `abs` | `600s` (`3`) | `7..16` | `101.31` (96.93–107.01) | `106.71` (95.12–112.61) | `113.33` | `-` | `-` | `-` | `13op`: `3.22e-14 (13.49)` vs `16op`: `14.60` |
| **`exp2_wide`** `(0, 8]` (`0..9`) | `rel` | `300s` (`10`) | `7..16` | **`55.06`** (53.91–59.89) | `51.57` (48.03–53.03) | `-` | `0.0036` | **`0.0057`** | `+0.780` | **`evolved (**)`**: `13–14op` `10.47` dig |
| **`exp2_wide` held-out** (`100..109`) | `rel` | `300s` (`10`) | `7..16` | **`62.53`** (59.02–68.17) | `53.75` (51.71–55.39) | `-` | `0.0211` | **`0.0423`** | `+0.620 [+0.12, +1.00]` | **`evolved (*)`**: `16op` **`11.67` (`IV`)** vs `8.37` |
| **`cos_wide`** `[-π, π]` | `abs` | `300s` (`10`) | `7..16` | `52.64` (50.62–54.46) | **`59.56`** (57.41–63.86) | `-` | `0.0028` | **`0.0057`** | `-0.800 [-1.00, -0.46]` | **`FlatGP (**)`**: `15op` **10.80** vs `16op` `8.67` |

**Nhận xét chính:** Ở `0.67 core-hours/seed` trên miền hẹp `float64`, `FlatGP (no-amp)` thắng có ý nghĩa ở `4/7` hàm (`tanh`, `log1p`, `bessel`, `airy`) và hòa trên `exp2`, `cos` (dù tăng lên `600s`). Lý do là trên miền hẹp, các xấp xỉ hữu tỉ thuần túy đã đủ nhanh để tiến sát sàn `float64` (`~15` chữ số), nên dành `40%` ngân sách cho luồng `k > 0` làm giảm thông lượng tìm lõi. Ngoại lệ dương thuộc về `erf` (gắn với tỷ lệ dùng `k>0` `48.4%–59.6%` trên bộ provenance `N=10`) và đặc biệt là **dải miền rộng của $2^x$**.

**Quét độ rộng miền `exp2` từ `(0, 1]` đến `(0, 16]` (`300s`, `HV(7..16)`):** Bổ sung `exp2_w2`, `exp2_w4`, `exp2_w16` (`N=5`) ghép cùng `exp2` `(0, 1]` và `exp2_wide` `(0, 8]` (`N=10`) cho thấy quy luật đảo dấu dứt khoát ngay khi miền vượt `(0, 1]`:

| Target | Miền | N (`zk/no`) | `evolved` Med (IQR) | `FlatGP` Med (IQR) | `ΔHV` | `p_raw` | `p_Holm` (`m=5`) | Cliff's $\delta$ [95% CI] | `k>0` (`c>=7`) | `IV` Sạch |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `exp2` | `(0, 1]` | `10/10` | `92.48` (86.01–105.97) | `92.96` (84.93–96.20) | `-0.48` | `0.9097` | `0.9097` | `+0.040 [-0.48, +0.56]` | `91.3%–100%` | `100/100` |
| `exp2_w2` | `(0, 2]` | `5/5` | **`84.93`** (78.82–98.71) | `71.80` (67.28–72.60) | **`+13.13`** | `0.0317` | `0.0952` | **`+0.840 [+0.36, +1.00]`** | `32/35` (`91.4%`) | `10/10` |
| `exp2_w4` | `(0, 4]` | `5/5` | **`68.00`** (62.24–91.20) | `56.04` (53.56–59.14) | **`+11.96`** | `0.0317` | `0.0952` | **`+0.840 [+0.36, +1.00]`** | `36/37` (`97.3%`) | `10/10` |
| `exp2_wide` | `(0, 8]` | `10/10` | **`55.06`** (53.91–59.89) | `51.57` (48.99–53.07) | **`+3.49`** | `0.0036` | **`0.0181`** | **`+0.780 [+0.42, +1.00]`** | `96.3%–100%` | `68/70` |
| `exp2_w16` | `(0, 16]` | `5/5` | **`44.30`** (44.19–55.82) | `34.34` (31.55–39.67) | **`+9.97`** | `0.0079` | **`0.0317`** | **`+1.000 [+1.00, +1.00]`** | `47/47` (`100.0%`) | `10/10` |

### 3.2. Nghiên cứu Loại bỏ Thành phần (Component Ablations & Seeded Mode)

Bảng 2 đánh giá đóng góp thực tế của từng cơ chế trong kiến trúc: khởi tạo mẫu giải tích `LadderGP-seeded` ($N=5$, `m=5`) và loại bỏ từng thành phần hệ thống trên `4` hàm (`19` cụm chạy, `N=10 vs N=10`, hiệu chỉnh Holm toàn họ `m=19`).

| Biến thể Ablation | Target | Full / Evolved (`IQR`) | Biến thể Ablation (`IQR`) | Delta Med | `p_raw` | `p_Holm` | Cliff's $\delta$ [95% CI] |
|---|---|---:|---:|---:|---:|---:|---|
| **`seeded` (`--mode theory-guided`, N=5)** | `exp2` (`LA=3`) | `90.57` (87.23–108.17) | `82.11` (76.64–86.46) | `-8.46` | `0.0952` | `0.3810` | `-0.680 [-1.00, -0.04]` |
| **`seeded` (`--mode theory-guided`, N=5)** | `cos` (`LA=3`) | `88.77` (87.90–100.09) | `87.45` (82.81–92.43) | `-1.32` | `0.5476` | `1.0000` | `-0.280 [-1.00, +0.52]` |
| **`seeded` (`--mode theory-guided`, N=5)** | `tanh` (`LA=4`) | `76.60` (74.43–82.35) | `83.99` (83.98–84.08) | `+7.39` | `0.2222` | `0.6667` | `+0.520 [-0.20, +1.00]` |
| **`seeded` (`--mode theory-guided`, N=5)** | `log1p` / `exp2_wide` | `71.04` / `54.92` | `58.47` / `52.44` | `-12.57` / `-2.48` | `0.056` / `0.841` | `0.278` / `1.00` | `-0.760` / `-0.120` |
| **Powell thay LM (`--no-lm`, N=10)** | `exp2` | `92.48` (86.01–105.97) | **`49.10`** (47.29–51.17) | **`-43.38`** | `0.0002` | **`0.0035`** | **`-1.000 [-1.00, -1.00]`** |
| **Powell thay LM (`--no-lm`, N=10)** | `exp2_wide` | `55.06` (53.91–59.89) | **`23.90`** (21.85–26.15) | **`-31.16`** | `0.0002` | **`0.0035`** | **`-1.000 [-1.00, -1.00]`** |
| **Powell thay LM (`--no-lm`, N=10)** | `cos` | `97.23` (90.03–101.74) | **`34.41`** (30.20–38.13) | **`-62.82`** | `0.0002` | **`0.0035`** | **`-1.000 [-1.00, -1.00]`** |
| **Powell thay LM (`--no-lm`, N=10)** | `erf` | `59.57` (57.98–62.45) | **`28.92`** (27.53–33.50) | **`-30.64`** | `0.0002` | **`0.0035`** | **`-1.000 [-1.00, -1.00]`** |
| **No Lawson (`--no-lawson`, N=10)** | **`exp2`** | `92.48` (86.01–105.97) | **`115.11`** (110.87–115.89) | **`+22.64`** | `0.0017` | **`0.0256`** | **`+0.840 [+0.52, +1.00]`** |
| **No Lawson (`--no-lawson`, N=10)** | `wide` / `cos` / `erf` | `55.06 / 97.23 / 59.57` | `62.49 / 102.62 / 65.78` | `+7.43 / +5.38 / +6.21` | `0.089..0.427` | `1.0000` | `+0.220 .. +0.460` |
| **No Racing (`--no-race`, N=10)** | `exp2` / `wide` / `cos` / `erf` | `92.48 / 55.06 / 97.23 / 59.57` | `113.33 / 59.80 / 94.17 / 58.54` | `+20.86 / +4.74 / -3.06 / -1.03` | `0.026..0.623` | `0.3605..1.0` | `+0.600` .. `-0.220` |
| **No Pull-back (`--no-pullback`, N=10)** | `exp2` / `wide` / `cos` | `92.48 / 55.06 / 97.23` | `111.06 / 55.45 / 89.85` | `+18.58 / +0.39 / -7.39` | `0.026..0.734` | `0.3605..1.0` | `+0.600` .. `-0.300` |
| **No Fingerprint (`--no-fp`, N=10)** | `exp2` / `wide` / `cos` / `erf` | `92.48 / 55.06 / 97.23 / 59.57` | `96.51 / 60.90 / 94.25 / 57.06` | `+4.03 / +5.84 / -2.99 / -2.50` | `0.104..0.623` | `1.0000` | `-0.340 .. +0.440` |

**Kết luận Ablation:** Duy nhất **LM giải tích** là thành phần nền tảng bắt buộc ($p_{\mathrm{Holm}} = 0.0035$, $\delta = -1.000$ trên cả `4/4` hàm khi bỏ LM). Ngược lại, tắt `Lawson` giúp thông lượng tìm kiếm tăng mạnh trên `exp2` ở ngân sách `300s` ($+22.64$ HV, $p_{\mathrm{Holm}} = 0.0256$). `Racing`, `Pull-back` và `Fingerprint` không tạo cải thiện có ý nghĩa thống kê sau Holm ở `300s` ($p_{\mathrm{Holm}} \ge 0.3605$) và sẽ không được khẳng định là đóng góp hiệu năng chính trong bài báo.

### 3.3. Thí nghiệm Độ chính xác mở rộng `106-bit Double-Double` (`exp2`, `cos`, Đường cong `60–1200s`)

Do tắt `Lawson` cải thiện rõ thông lượng trong `300s`, toàn bộ cặp thí nghiệm `dd` chạy công bằng với cờ `--no-lawson --precision dd` ở cả hai nhánh `LadderGP-evolved` và `FlatGP`. Bảng 3, Bảng 4 và Bảng 5 tóm tắt hiệu năng, sự tách rời giữa độ chính xác `dd` và thực thi `float64`, cùng 5 cấu trúc AST hội tụ độc lập.

| Thí nghiệm `dd` (`--no-lawson`) | `LadderGP-evolved (dd)` Med (IQR) | `FlatGP (no-amp, dd)` Med (IQR) | `p_raw` | `p_Holm` (`m=3`) | Cliff's $\delta$ [95% CI] | Đỉnh Combined (`evolved` vs `FlatGP`) |
|---|---:|---:|---:|---:|---|---|
| **`exp2 300s` (`K=6`, dev `0..4`, `N=5`)** `HV(7..16)` | **`128.03`** (128.03–128.03) | `91.48` (88.43–93.08) | `0.0079` | — *(tập phát triển)* | `+1.000 [+1.00, +1.00]` | `17.39` vs `11.50` dig (`22/22` dùng `k>0`) |
| **`exp2 300s` (`K=6`, held-out `100..109`, `N=10`)** `HV(7..16)` | **`123.79`** (112.38–130.03) | `102.97` (98.57–105.89) | `0.0140` | **`0.0421`** | **`+0.660 [+0.20, +1.00]`** | Đỉnh từng seed: **`17.39`** vs `12.77` (`p=0.0022`) |
| **`exp2 300s` (`K=6`, held-out `100..109`, `N=10`)** `HV(11..16)` | **`88.08`** | `68.89` | `0.0010` | — *(vùng `>10` ops)* | **`+0.880 [+0.62, +1.00]`** | Union Peak: `16op 18.55` vs `14op 15.07` |
| **`exp2 1200s` (`K=7`, `0..9`, `N=10`)** `HV(7..16)` | `131.02` (122.27–131.60) | `125.93` (123.29–127.82) | `0.1859` | **`0.1859` (`ns`)** | `+0.360 [-0.24, +0.88]` | Đỉnh từng seed: **`17.97`** vs `15.76` (`p=0.0257`) |
| **`cos 300s` (`K=6`, `0..4`, `N=5`)** `HV(7..16)` | `103.73` (100.36–106.80) | `103.47` (101.00–108.04) | `0.8413` | `0.8413` (`ns`) | `-0.120 [-0.76, +0.68]` | `FlatGP` đạt `15.98` dig @ `16 ops` |

| Số phép toán (`ops`) | `evolved (dd)` (`300s` / `1200s`, `dig`) | Cùng AST chạy `float64` (`Max ULP`) | `FlatGP (dd)` (`300s` / `1200s`, `dig`) | `exp2_refit` (`mp60`, 7-op core) |
|---:|---:|---:|---:|---:|
| `7` | `1.97e-08` (`7.71`) / `1.96e-08` (`7.71`) | `~1.97e-08` (`7.71`) | `1.97e-08` (`7.71`) / `7.71` | `5.64e-10` (`9.25`) |
| `10` | `4.30e-12` (`11.37`) / `4.30e-12` (`11.37`) | `4.21e-12` (`11.38`) | `9.33` / `12.79` | `7.41e-15` (`14.13`) |
| `11` | `2.69e-13` (`12.57`) | `7.22e-12` (`11.14`) | `9.87` / `13.17` | `2.33e-16` (`15.63`) |
| `14` | `6.56e-17` (`16.18`) | `5.25e-14` (`13.28`) | `11.50` / `16.03` | `8.91e-22` (`21.05`) |
| `15` | **`4.05e-18` (`17.39`)** *(0..4, 300s)* | **`2.08e-13` (`12.68`, `1.49e3 ulp`)** | `-` / `15.85` | `-` |
| `16` | **`2.80e-19` (`18.55`)** *(5/10 @ 1200s)* | **`4.15e-13` (`12.38`, `3.08e3 ulp`)** | `-` / `16.08` (`8.37e-17`) | `-` |

| Seed (`exp2 dd`) | `HV(7..16)` | `ops` (`|C|, |A|, k`) | `dd` dig (`IV` Bound) | `f64` dig (`Max ULP`) | Dạng cấu trúc Core & Amp tiến hóa độc lập |
|---|---:|---|---:|---:|---|
| `300s s0` | `128.03` | `15` (`5, 2, 5`) | `17.39` (`4.104e-18`) | `12.68` (`1.49e3`) | `c4 / (c2/x + c3 + x) - c1` \| `y^4` (`y^1024`) |
| `300s s1` | `118.09` | `16` (`6, 2, 5`) | `17.39` (`4.099e-18`) | `12.68` (`1.49e3`) | `c2 / ((c4 + c2/x)*c3 + x) - c1` \| `y^4` (`y^1024`) |
| `300s s2` | `128.03` | `15` (`5, 2, 5`) | `17.39` (`4.104e-18`) | `12.68` (`1.49e3`) | `c4 + c3 / (c1 - c2/x - x)` \| `y^4` (`y^1024`) |
| `300s s3` | `130.44` | `15` (`5, 2, 5`) | `17.39` (`4.104e-18`) | `12.68` (`1.49e3`) | `c4 + c3 / (c2/x + x + c1)` \| `y^4` (`y^1024`) |
| `300s s4` | `128.03` | `16` (`6, 2, 5`) | `17.39` (`4.102e-18`) | `12.68` (`1.49e3`) | `v1=x+x; c1/(v1 + c2/v1 - c3) + c4` \| `y^4` (`y^1024`) |
| `1200s s2, s4` | `131.60` | `16` (`6, 2, 5`) | **`18.55`** (`2.85e-19`) | `12.38` (`3.08e3`) | `(c3/(x + c1 - c2/x) - c4)^2` \| `y^4` (`y^2048`) |
| `1200s s3` | `131.60` | `16` (`7, 3, 3`) | **`18.55`** (`2.82e-19`) | `12.38` (`3.08e3`) | `(c4 + c3/(c2 - (x + c1/x)))^4` \| `y^8` (`y^2048`) |

- **Đường cong theo ngân sách `60s–1200s` (`exp2 dd, K=7, N=10`):** Các mốc snapshot bất biến trên $100{,}001$ điểm `dd` ghi nhận `HV(7..16)` (`evolved` vs `FlatGP`) là: `60s` (`76.13` vs `78.86`, `p=0.4274`), `150s` (`97.34` vs `94.75`, `p=0.6776`), `300s` (`118.95` vs `112.21`, `p=0.3847`), `600s` (`119.55` vs `121.56`, `p=0.8501`), `900s` (`130.44` vs `125.63`, `p=0.3075`), và `1200s` (`131.02` vs `125.93`, `p=0.1859`). Hai dải IQR chồng lấn từ `600s` vì `2/10` seed `evolved` kẹt quanh `~105` trong khi `FlatGP` leo lên ngưỡng `~15.76` chữ số ở `<= 14 ops`. Dù vậy, ở trần độ chính xác, `5/10` seed `evolved` vượt lên **`18.55` chữ số** tại `16 ops` trong khi `FlatGP` bị chặn dưới `16.08` (`PeakDigits` `17.97` vs `15.76`, `p_raw=0.0257`, `delta=+0.600`).
- **Khoảng cách tới công thức làm tay (`exp2_refit`):** Dù tái tạo chính xác họ Bernoulli $1/u - 1/2 + u/12$ với tỷ số $c_4/c_2 = \ln 2 / 1024$ đúng $16$ chữ số, `evolved dd` vẫn thấp hơn `exp2_refit (mp60)` khoảng $4.9$ chữ số ở $14$ phép toán (`16.18` vs `21.05`). Chạy trực tiếp `dd_polish` trên lõi `7`-op đối xứng đạt `21.13` chữ số ở `14 ops`, xác nhận điểm nghẽn nằm ở **tìm kiếm cấu trúc DAG lõi chia sẻ biến `u`**, không phải ở bộ fit `dd`.

![Đường cong HV exp2 dd theo thời gian 60s-1200s](exp2_dd_time_curve.png)

### 3.4. Đối chiếu Baseline Người làm (5 họ giải tích) và Baseline Ngoài

Bảng 6 đối chiếu `LadderGP-evolved` và `FlatGP` với 5 họ baseline người làm chuẩn mực trên cả `9/9` hàm mục tiêu, còn Bảng 7 đối chiếu với `AN0-reimpl` và `PyOperon` ở cùng ngân sách `300s × 8 workers` (`N=5`, `--use-lawson`).

| Target (cửa sổ) | Poly Minimax | Padé `[L/M]` | Rational Minimax | Continued Frac | S&S (Padé) | S&S (Minimax) | `evolved` Med / Union* | `FlatGP` Med / Union* | Paper `HV`* (`cmin..16`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`exp2`** (`7..16`) | `70.24` | `67.80` | `81.77` | `79.41` | `74.05` | **`95.86`** | `92.48 / 113.43` | `92.96 / 120.31` | `132.67` *(2..16: `152.21`)* |
| **`cos`** (`7..16`) | `85.10` | `66.47` | `86.56` | `49.66` | `64.01` | `82.10` | `97.23 / 110.78` | **`100.34 / 112.13`** | `113.33` |
| **`erf`** (`5..16`) | `43.89` | `31.91` | `51.88` | `29.66` | `-` | `-` | **`59.57 / 71.52`** | `54.94 / 62.17` | `-` |
| **`tanh`** (`7..16`) | `54.86` | `73.69` | **`96.79`** | `84.37` | `54.93` | `70.54` | `76.67 / 92.78` | `87.50 / 123.91` | `-` |
| **`log1p`** (`7..16`) | `48.39` | `36.09` | `69.99` | `29.91` | `28.84†` | `33.74†` | `69.07 / 81.34` | **`80.37 / 90.54`** | `-` |
| **`bessel`** (`6..16`) | `90.27` | `81.90` | **`95.87`** | `63.35` | `-` | `-` | `65.68 / 88.90` | `94.30 / 122.95` | `123.67` |
| **`airy`** (`10..20`) | `13.48` | `3.46` | `12.02` | `3.11` | `-` | `-` | `15.98 / 17.37` | **`20.37 / 23.85`** | `-` |
| **`exp2_wide`** (`7..16`) | `22.20` | `11.22` | `27.94` | `12.09` | `34.38` | **`56.11`** | `55.06 / 77.05` | `51.57 / 56.60` | `-` |
| **`cos_wide`** (`7..16`) | **`60.05`** | `30.94` | `56.13` | `7.93` | `49.72` | `57.92` | `52.64 / 65.06` | `59.56 / 73.95` | `-` |

| Target (`cmin..16`) | `evolved` (`N=5`) | `FlatGP` (`N=5`) | `AN0-reimpl (CMA-ES, k=0)` | `PyOperon (raw)` | `PyOperon (+f64 polish)` | Đỉnh (`AN0-r` / `PyOp` / `+f64`) | Thống kê vs GP (`N=5`) |
|---|---:|---:|---:|---:|---:|---|---|
| **`exp2`** (`7..16`) | **`90.57`** (87.23–108.17) | `84.44` (82.88–96.67) | `29.21` (28.29–30.12) | `61.83` (54.80–62.25) | `65.10` (61.49–66.80) | `3.22` @ 4 / `8.08` @ 14 / `8.88` @ 14 | `p_raw=0.0079`, $\delta = +1.000$ |
| **`cos`** (`7..16`) | `88.77` (87.90–100.09) | **`99.83`** (96.33–100.23) | `27.48` (26.02–28.34) | `39.38` (39.25–39.51) | `39.93` (39.75–40.08) | `2.98` @ 6 / `5.55` @ 16 / `5.60` @ 16 | `p_raw=0.0079`, $\delta = +1.000$ |
| **`erf`** (`5..16`) | **`59.91`** (56.99–61.14) | `54.95` (54.93–56.33) | `29.25` (27.34–32.13) | `37.74` (36.41–41.66) | `38.35` (37.13–42.90) | `2.71` @ 7 / `6.92` @ 15 / `7.03` @ 15 | `p_raw=0.0079`, $\delta = +1.000$ |
| **`exp2_wide`** (`7..16`) | **`54.92`** (52.41–59.02) | `51.85` (47.19–52.68) | `10.27` (9.52–12.50) | `9.85` (8.38–10.31) | `18.94` (18.77–19.89) | `1.56` @ 8 / `3.47` @ 16 / `4.46` @ 16 | `p_raw=0.0079`, $\delta = +1.000$ |

**Lưu ý diễn giải:** So sánh 1-1 theo trung vị cho thấy trên miền hẹp `float64` ở ngân sách nhỏ, baseline giải tích thủ công (`S&S Minimax` trên `exp2`, `Rational Minimax` trên `tanh`/`bessel`, `Poly Minimax` trên `cos_wide`) vẫn ngang hoặc cao hơn GP; trên `exp2_wide`, trung vị `55.06 ≈ 56.11` mang ý nghĩa *tự tái khám phá được* Scaling-and-Squaring mà không cần tri thức trước. Với `AN0-reimpl` và `PyOperon` ở `N=5`, tất cả `12/12` cặp đều đạt $\delta = +1.000$ ($p_{\mathrm{raw}} = 0.0079$, tương ứng $p_{\mathrm{Holm}} = 0.0317$ theo từng bộ 4 hàm, hoặc $0.0952$ nếu gộp chung $m=12$) — ưu thế chủ yếu bắt nguồn từ bộ tối ưu `LM` giải tích thay vì CMA-ES hay `float32`.

---

## 4. Kiểm chứng Interval Chặt (`DEG=10, dps=60`) và Chẩn đoán Cơ chế

Kiểm tra cực điểm bằng Taylor Model bậc 10 trên toàn bộ **`310` `best_program` riêng biệt có lưu AST** ([`AUDIT_POLES_AND_DD.md`](AUDIT_POLES_AND_DD.md)) cho **`304/310` (`98.1%`) sạch cực điểm** và **`6/310` (`1.9%`) `POLE/FAIL`**: `exp2` `0/100` (`0%`), `exp2_w2/w4/w16` `0/30` (`0%`), `exp2_wide` `2/70` (`2.9%`: `PyOperon s3` và held-out `evolved s104`), `erf` `1/40` (`2.5%`), `cos` `3/60` (`5.0%`), `tanh` `0/5` (`IV 7.38–12.57` dig), và `log1p` `0/5` (`IV 6.83–8.52` dig, xác minh sau khi sửa lỗi `_tm_log1p`). Trên bộ JSON `N=10` có lưu provenance (`nolawson`, `nofp`, `norace`, `nopb`) và hai cụm chẩn đoán mới (`tanh`, `log1p`, `N=5`), tỷ lệ điểm Pareto ở vùng $c \ge c_{\min}$ sử dụng $k > 0$ là: `exp2` **`91.3%–100.0%`**, `exp2_w2/w4/w16` **`91.4%–100.0%`**, `exp2_wide` **`96.3%–100.0%`**, `cos` **`62.3%–86.2%`**, `erf` **`48.4%–59.6%`**, `log1p` **`40.5%`** (`17/42`), `tanh` **`30.8%`** (`12/39`), và `exp2 dd (1200s)` đạt **`29/29` (`100%`)**.

| Chương trình kiểm chứng | Lỗi thực / `dd` (`dig`) | Lỗi chạy `float64` (`dig`) | Max ULP (`f64`) | Không cực điểm (`IV`) | Cận Proof Interval (`IV` `dig`, ô) |
|---|---:|---:|---:|:---:|---:|
| Paper `exp2` (`10 ops`, `[0.00025, 1]`) | `3.523e-15` (`14.45`) | `5.11e-15` (`14.29`) | `23.0 ulp(f)` | Có | **`3.523e-15` (`14.45`, `191`)** |
| Paper `cos` (`11` / `13 ops`) | `6.147e-13` / `1.438e-13` | `6.16e-13` / `1.44e-13` | `2.77e3` / `647 ulp(1)` | Có | **`6.188e-13` (`12.21`) / `1.439e-13` (`12.84`)** |
| Paper `erf` (`5 ops`) | `4.648e-03` (`2.33`) | `4.65e-03` (`2.33`) | `2.09e13 ulp(1)` | Có | **`4.648e-03` (`2.33`, `191`)** |
| **`exp2 dd 300s`** (`s0..s4`, `15–16 ops`, `y^1024`) | `4.05e-18..4.10e-18` (`17.39`) | **`2.08e-13` (`12.68`)** | `1.49e3 ulp(f)` | Có | **`4.099e-18..4.104e-18` (`17.39`, `225`)** |
| **`exp2 dd 1200s`** (`s2..s4`, `16 ops`, `y^2048`) | **`2.80e-19..2.81e-19` (`18.55`)** | **`4.15e-13` (`12.38`)** | `3.08e3 ulp(f)` | Có | **`2.816e-19..2.850e-19` (`18.55`, `327–331`)** |
| **`exp2 / cos / erf` main peaks** (`nolawson`) | `1.48e-14 / 6.94e-15 / 2.92e-09` | `3.17e-14 / 8.22e-15 / 2.92e-09` | `201 / 35.5 / 1.32e7` | Có | **`13.82` / `14.15` / `8.53` dig** |
| **`exp2_w2 / w4 / w16`** (`zk`, `5/5` mỗi miền) | — | — | — | `15/15` Có | `8.66–14.15` / `6.68–12.91` / `6.61–11.35` |
| **`exp2_wide`** (`nolawson s9` / `h10s s105` / `s104`) | `1.09e-13 / 2.22e-12 / 5.17e-13` | `3.35e-13 / 2.22e-12` | `2060 / 1.90e4 / 3920` | Có / Có / **`s104` `POLE`** | **`1.092e-13` (`12.96`) / `2.137e-12` (`11.67`, `s105`)** |
| **`tanh` / `log1p`** (`zk_diag`, `5/5` mỗi hàm) | — | — | — | `10/10` Có | `7.38–12.57` (`tanh`) / `6.83–8.52` (`log1p`) |

---

## 5. Tổng kết Đóng góp `(C1)–(C4)`, Hạn chế và Trạng thái GECCO 2027

- **Khung 4 đóng góp cho bài đầy đủ 8 trang:**
  - **(C1)** Tham số hóa `(C, A, k)` tự tái tạo cấu trúc *Laurent bậc thấp + bình phương sâu* từ đầu, tạo lợi thế HV có ý nghĩa ở ngân sách `300s` trên `exp2 106-bit dd` (lặp lại trên held-out `100..109`: $p_{\mathrm{Holm}} = 0.0421$, $\delta = +0.660$) và nâng trần đỉnh hậu-float64 lên `18.55` chữ số (`IV <= 2.85e-19`) tại `1200s` (dù khoảng cách HV thu hẹp ở `1200s`, $p = 0.1859$).
  - **(C2)** Chứng minh thực nghiệm với $N=10$ rằng **LM giải tích** là nền tảng bắt buộc của tìm kiếm chi phí thấp ($p_{\mathrm{Holm}} = 0.0035$), trong khi `racing`, `pull-back` và `fingerprint` không mang lại chênh lệch HV có ý nghĩa ở `300s`.
  - **(C3)** Tự khám phá lại Scaling-and-Squaring trên miền rộng của $2^x$: đảo dấu dứt khoát từ `(0, 1]` sang toàn bộ dải `(0, 2]..(0, 16]` ($\Delta\mathrm{HV} = +3.49$ đến $+13.13$, $\delta = +0.780$ đến $+1.000$, với `91.4%–100%` dùng `k>0`), lặp lại trên held-out `exp2_wide` `100..109` ($p_{\mathrm{Holm}} = 0.0423$, $\delta = +0.620$), cùng giới hạn trung thực trên `cos dd <= 16 ops` ($p = 0.8413$).
  - **(C4)** Báo cáo trung thực kết quả âm có kiểm định trên miền hẹp `float64` (`FlatGP` thắng `4/7` hàm; tỷ lệ `k>0` giảm còn `30.8%–40.5%` ở `tanh`/`log1p`), so sánh đầy đủ 5 họ baseline người làm và audit cực điểm `304/310` (`98.1%`) AST.
- **Hạn chế còn tồn tại:** (i) Kết quả quét `(0, 2]`, `(0, 4]`, `(0, 16]` mới chạy ở mức `N=5` (tuy `(0, 1]` và `(0, 8]` đã có `N=10` + held-out); (ii) `3` hàm `bessel`, `airy`, `cos_wide` của bản `v0.1` chưa chạy lại để lưu `front_structures`/`best_program` ([`../experiments/run_optional_batch.py`](../experiments/run_optional_batch.py)); (iii) chưa chạy mã phân tán gốc của AutoNumerics-Zero.
