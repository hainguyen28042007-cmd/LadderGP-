# PULSE: Pull-back Ladder Screening and Evolution

Thuật toán đề xuất cho bài nộp GECCO 2027. Mã: `proposed/laddergp/screen.py` (sàng lọc,
danh mục) và `proposed/laddergp/pulse.py` (tìm kiếm). Chạy bằng
`python -m laddergp search --mode pulse --K 6 ...`.

## 1. Ý tưởng một câu

Khuếch đại không cần được *tiến hoá*: chọn bộ khuếch đại là một bài toán rời rạc nhỏ, giải được
**trước khi tìm kiếm** bằng cách kéo ngược mục tiêu qua bộ khuếch đại và đo xem mục tiêu kéo ngược
dễ xấp xỉ đến đâu. Ngân sách tiến hoá chỉ dành cho lõi.

Với ladder L = (A, β, k), mọi chương trình có dạng f = A_β^k ∘ C, nên lõi C phải xấp xỉ
**mục tiêu kéo ngược** h_L = A_β^{-k} ∘ g. LadderGP tiến hoá đồng thời C, A và k, và báo cáo
cho thấy cái giá của việc đó: mất 40% ngân sách cố định cho luồng k>0, thua FlatGP ở 4/7 hàm,
và gồm nhiều thành phần mà ablation không chứng minh được giá trị. PULSE tách bài toán làm hai:

| | LadderGP | PULSE |
|---|---|---|
| Chọn A, β, k | đột biến A, đánh giá cả tia k = 0..K cho mọi con | sàng lọc thư viện A theo front dự đoán của h_L |
| Tìm kiếm | một GP trên (C, A, k) với tỉ lệ luồng cố định | một GP *phẳng* trên C cho mỗi ladder trong danh mục |
| Phân bổ ngân sách | 60/40 cố định | successive halving theo HV biên thực tế |
| Khi khuếch đại vô ích | vẫn tốn 40% ngân sách | thu về đúng tìm kiếm phẳng với toàn bộ ngân sách |

## 2. Thuật toán

```
PULSE(g, D, budget B, cmax, library size L_A, portfolio size m, threshold τ)
  𝒜 ← enumerate all non-affine single-input programs with ≤ L_A ops, ≤ 1 constant
       (target-agnostic, deduplicated semantically; cached)                   # 531 for L_A = 3
  # --- 1. Screen (target-specific, inside the budget) ---
  for A in 𝒜:  s(A) ← max_β  HV_fast( F(A, β, k₀) )                            # stage 1, coarse β grid
  for A in top-8 by s, k = 1..K:  refine β locally;  F_L ← F(A, β*, k)           # stage 2, full surrogate
  # F(A,β,k): for each core family R(x), R(x²), x·R(x²) (+0/+1/+2 ops) and rational type (n,m),
  #           weighted minimax fit of h = A^{-k}∘g with weight |d(A^k)/dh| / |g|,
  #           composed back through A^k, error measured end-to-end against g
  # --- 2. Select ---
  P ← {flat};  while |P| < m:  L* ← argmax_L HV(F_P ∪ F_L) − HV(F_P);  stop if gain < τ;  P ← P ∪ {L*}
  # --- 3. Evolve ---
  seed every ladder L ∈ P with the Horner cores of F_L
  successive halving over P (⌈log₂|P|⌉+1 rounds, last round 40% of the budget):
      each active ladder runs a flat core-GP for its time slice:
        parent ← binary tournament (gap to the ladder's own front) from
                 per-cost elites (50%) | near-front pool of distinct structures (45%) |
                 empty program (5%);
        child ← mutate(parent);  refit θ, β end-to-end by LM (multi-start incl. pull-back);
        Lawson polish only for archive candidates
      survivors ← top half by marginal HV contribution to the union archive
  return union archive of all ladders
```

## 3. Ba tính chất (dùng cho phần lý thuyết của bài)

1. **Truyền sai số.** Với f = A^k∘C và C = h + δ: f − g = (A^k)'(h)·δ + O(δ²). Trọng số
   `|d(A^k)/dh| / |g|` trong surrogate chính là hệ số này, nên fit h có trọng số tương đương
   với tối thiểu hoá bậc một sai số đầu-cuối của f. Ngoài ra front dự đoán được **đo trực tiếp**
   trên f đã ghép, không dùng xấp xỉ bậc một.
2. **Danh mục là bài toán facility location.** HV rời rạc của hợp các front là
   Σ_c max_{L∈P} a_L(c) với a_L(c) ≥ 0, tức monotone submodular theo P. Do đó chọn tham lam đạt
   xấp xỉ (1 − 1/e) của danh mục tối ưu cùng kích thước (Nemhauser et al., 1978).
3. **Quy về tìm kiếm phẳng.** Nếu không ladder nào có lợi ích biên dự đoán ≥ τ, thì P = {flat}
   và PULSE trở thành tìm kiếm phẳng (có gieo hạt) với ngân sách B − t_screen
   (t_screen ≈ 15–19 s với 8 worker, khoảng 5–6% của 300 s).

## 4. Những gì bị loại bỏ khỏi LadderGP (và vì sao)

Đột biến bộ khuếch đại, đánh giá cả tia k = 0..K, descending pull-back pass, fold/unfold,
positive-k reservoir, auto-ray promotion, modular crossover, dual-niche selection, racing và
fingerprint. Ablation N=10 cho thấy racing, pull-back và fingerprint không có ý nghĩa sau Holm
(p_Holm ≥ 0.36). Các thành phần còn lại phục vụ việc tiến hoá A, mà PULSE thay bằng sàng lọc.
Chỉ giữ lại: **LM giải tích** (thành phần duy nhất có ý nghĩa, p_Holm = 0.0035) và Lawson dạng
lazy (vì Lawson thường trực làm giảm HV).

## 5. Ablation cần có trong bài

| Nhánh | Cờ | Câu hỏi |
|---|---|---|
| `pulse_noscreen` | `--no-screen` | Lợi ích đến từ ladder hay chỉ từ lõi gieo hạt? |
| `pulse_nohalving` | `--no-halving` | Successive halving có hơn chia đều không? |
| `pulse_noseeds` | `--no-seeds` | Bắt đầu từ chương trình rỗng (gần tinh thần zero-knowledge của AN0) |
| sàng lọc thuần | (front dự đoán, không GP) | GP thêm được gì so với lõi cổ điển + ladder? |

Runner: `experiments/run_search_techniques.py --phase pulse_main` (PULSE, LadderGP, FlatGP × 9
hàm × seed 100..109; `airy` dùng `cmax=20`, 8 hàm kia `cmax=16`), `--phase pulse_ablation`,
và `--phase screen_only`. Phải chạy **một search tại một thời điểm** (`--jobs 1`).

## 6. Kết quả chính thức (N=10, held-out seeds 100..109, 300 s × 8 workers)

Toàn bộ bảng đầy đủ (kèm IQR, `p_Holm`, Cliff's δ, chẩn đoán screening và chứng minh cực điểm `TaylorModel`) nằm trong [`results/SUMMARY_SEARCH_TECHNIQUES_300s.md`](../results/SUMMARY_SEARCH_TECHNIQUES_300s.md) và [`results/AUDIT_POLES_PULSE.md`](../results/AUDIT_POLES_PULSE.md).

| Hàm (cửa sổ) | PULSE Med | FlatGP Med | `LadderGP-AOS` (`full`) | Legacy Med | `screen_only` | `p_Holm` (`vs Flat` / `vs full`) | `final k>0` |
|---|---:|---:|---:|---:|---:|---|---:|
| `exp2` (`7..16`) | **115.81** | 98.03 | 102.44 | 101.71 | 103.49 | **0.0016** / **0.0108** | **9/10** |
| `cos` (`7..16`) | **111.15** | 98.90 | 95.73 | 92.00 | 100.31 | **0.0016** / **0.0016** | 0/10 |
| `erf` (`5..16`) | **68.12** | 58.17 | 66.20 | 57.72 | 57.51 | **0.0068** / 0.3718 | 0/10 |
| `tanh` (`7..16`) | **115.76** | 86.05 | 74.94 | 69.26 | 109.28 | **0.0016** / **0.0016** | 0/10 |
| `log1p` (`7..16`) | **74.78** | 72.28 | 64.13 | 67.93 | 48.78 | 0.3075 / **0.0016** | 0/10 |
| `bessel` (`6..16`) | **116.11** | 102.66 | 79.82 | 78.85 | 26.90 | 0.1779 / **0.0023** | 0/10 |
| `airy` (`10..20`) | **27.08** | 22.17 | 16.68 | 16.52 | 15.38 | **0.0108** / **0.0016** | 0/10 |
| `exp2_wide` (`7..16`) | 74.55 | 52.26 | **84.59** *(IQR 58.3–84.6)* | 59.03 | 63.12 | **0.0016** / 0.4727 | **10/10** |
| `cos_wide` (`7..16`) | **81.77** | 73.71 | 68.38 | 65.63 | 65.40 | **0.0016** / **0.0016** | 0/10 |

Kết quả đối chiếu `LadderGP-AOS` (`full`), ablation (`N=10`, Holm `m=4`) và kiểm chứng cực điểm:
- **Đối đầu `PULSE` vs `LadderGP-AOS` (`full`, Holm `m=9`):** PULSE thắng có ý nghĩa trên **`7/9` hàm** (`p_Holm ≤ 0.0108`, `δ = +0.780..+1.000`), hòa trên `erf` (`+1.91`, `p_Holm = 0.3718`) và `exp2_wide` (`-10.04`, `p_Holm = 0.4727`, nơi `full` có IQR rất rộng `58.29–84.62` còn PULSE ổn định `71.72–81.32`). Bản thân `full` đạt `0/9` thắng có ý nghĩa trước `legacy` và vẫn thua `flat` trên `6/9` hàm (`bessel` `-22.84`, `p_Holm = 0.0061`) do bandit AOS đóng băng sớm (`restarts = 0`).
- **Đóng góp độc lập của khuếch đại (`pulse` vs `pulse_noscreen`):** trên `exp2_wide`, PULSE thắng **`+14.63` HV (`p_Holm = 0.0040`, Cliff's `δ = +0.880`)** ngay cả khi `flat` cũng được gieo cùng các lõi Horner; trên `exp2` dương `+5.86` (`p_Holm = 0.1779`); trên `tanh`/`erf` hòa đúng như lý thuyết.
- **Khởi tạo từ lõi rỗng (`pulse_noseeds`, target-agnostic không hạt giống):** vẫn đạt trung vị cao hơn cả `legacy` và `flat` trên **4/4 hàm** (`exp2`: `118.35`, `exp2_wide`: `68.97`, `erf`: `61.01`, `tanh`: `104.71`); gieo lõi Horner cộng thêm có ý nghĩa ở `erf` (`+7.11`, `p_Holm = 0.0007`) và `tanh` (`+11.05`, `p_Holm = 0.0108`).
- **Đóng góp của GP (`pulse` vs `screen_only`):** **`90/90` runs** (`10/10` trên cả 9 hàm) vượt `screen_only` từ `+6.48` đến `+89.21` HV.
- **Successive halving (`pulse` vs `pulse_nohalving`):** nhỉnh hơn nhẹ khi `portfolio > 1` (`exp2` `+2.78`, `exp2_wide` `+1.83`, `ns` sau Holm).
- **Chứng minh cực điểm liên tục (`TaylorModel DEG=10, dps=60`):** **`195/197` (`99.0%`) sạch cực điểm**, trong đó **PULSE chính đạt `70/70` (`100.0%`)** sạch tuyệt đối (`2` ca `POLE/FAIL` đều nằm ở `pulse_noseeds`).

### Các phương án đã thử và bị loại (nên nêu ngắn trong bài)
- **Chỉ một elite cho mỗi mức chi phí:** trên tanh, GP bị kẹt trong lưu vực của lõi Horner
  (72.7 so với FlatGP 90.1). Thêm pool gần front cũng không đủ (72.8).
- **Coi khởi tạo {gieo hạt, từ rỗng} là arm của successive halving:** chọn sai cả hai chiều
  (tanh 69.3, bessel 76.5), vì hiệu năng sớm dự đoán kém hiệu năng cuối.
- **Cách sửa đúng gốc:** thêm họ R(x²), x·R(x²) vào surrogate. HV dự đoán cho tanh tăng
  42 → 109, và HV đạt được tăng 72.7 → 112.8.

## 7. Định vị và rủi ro

- **Đóng góp:** (i) mục tiêu kéo ngược như một bộ dự đoán *trước tìm kiếm* về việc khi nào khuếch
  đại có lợi, kèm sàng lọc trên thư viện bộ khuếch đại liệt kê đầy đủ; (ii) chọn danh mục
  submodular có bảo đảm; (iii) quy về FlatGP khi khuếch đại vô ích. Đóng góp (i) cũng giải thích
  được kết quả hai mặt của LadderGP (thắng ở miền rộng, thua ở miền hẹp), thay vì chỉ báo cáo nó.
- **Zero-knowledge:** gieo lõi Horner là tri thức xấp xỉ cổ điển nhưng không phụ thuộc hàm mục
  tiêu; thư viện bộ khuếch đại thì hoàn toàn không phụ thuộc hàm mục tiêu. Cần báo cáo
  `--no-seeds` để so trực tiếp với AN0.
- **Giới hạn:** chỉ hỗ trợ `f64` (chưa có `dd`); thư viện giới hạn 1 hằng số và ≤ 3 phép toán;
  với hàm như `log1p`, khuếch đại ở đầu ra không giúp được, cần giảm phạm vi ở đầu vào
  (ngoài phạm vi bài này).
