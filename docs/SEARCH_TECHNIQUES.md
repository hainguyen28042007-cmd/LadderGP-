# Kỹ thuật tìm kiếm bổ sung cho LadderGP (hướng GECCO 2027)

Cả ba kỹ thuật đều là cờ CLI, **mặc định tắt**: khi không bật, luồng số ngẫu nhiên và
hành vi trùng với cấu hình `legacy` (`v0.3.5`, lưu tại Git tag `v0.3.5`).
Mã nằm trong `proposed/laddergp/search.py`, có self-test trong `python -m laddergp tests`.

> **Kết quả thực nghiệm (9 hàm × 10 seeds, held-out `100..109`):** `LadderGP-AOS` (`full = --aos --lazy-lawson --stagnation 60`) không giải quyết được bài toán miền hẹp (`0/9` thắng có ý nghĩa trước `legacy`, thua `flat` `6/9` do bandit đóng băng sớm với `restarts=0`), và thua **PULSE** có ý nghĩa trên **7/9** hàm (`p_Holm ≤ 0.0108`). Xem chi tiết tại [`results/SUMMARY_SEARCH_TECHNIQUES_300s.md`](../results/SUMMARY_SEARCH_TECHNIQUES_300s.md) và [`docs/PULSE.md`](PULSE.md).

## 1. Động cơ, lấy từ kết quả nền `v0.3.5`

| Quan sát (`v0.3.5`) | Nguyên nhân | Kỹ thuật |
|---|---|---|
| FlatGP thắng có ý nghĩa ở 4/7 hàm miền hẹp (`tanh`, `log1p`, `bessel`, `airy`) | Tỉ lệ đề xuất cố định 60/40 dành ngân sách cho luồng `k>0` ngay cả khi khuếch đại không có lợi | **AOS** |
| LadderGP thắng trên `exp2_w2..w16`, `exp2_wide`, `dd` | Ở đây luồng khuếch đại mới là nơi tạo ra cải thiện | **AOS** (dồn ngân sách vào luồng khuếch đại) |
| Tắt Lawson tăng HV `exp2` +22.64 (`p_Holm=0.0256`) | Lawson (6 vòng) làm chậm mọi lần fit, kể cả những ứng viên sẽ bị loại | **Lazy Lawson** |
| 2/10 seed `evolved` kẹt ~105 HV (`exp2 dd`) | Quần thể hội tụ sớm quanh một họ cấu trúc | **Immigrants khi trì trệ** |

## 2. Các kỹ thuật

### 2.1 Adaptive Operator Selection: `--aos`
- **Arm** (luồng biến đổi): `core_k0` (luồng lõi phẳng), `crossover` (lõi elite × bộ khuếch đại),
  `core_mut`, `amp_mut`, `fold_unfold`. Ở chế độ `theory-guided` không dùng `core_k0`.
- **Bộ chọn:** Adaptive Pursuit (Thierens, GECCO 2005), `p_min=0.03`, `α=β=0.15`. Phân bổ ban đầu
  là phép chiếu affine của tỉ lệ cố định cũ (60/20/13.6/4.4/2%), nên lúc bắt đầu hành vi gần với LadderGP cũ.
  Khi chưa có tín hiệu thưởng (mọi `q ≤ 0`), phân bổ được giữ nguyên.
- **Credit:** `ΔHV(1..cmax)` của archive (tính trên lưới kiểm định nội bộ, không dùng tập unseen U)
  nhân với `t̄_eval / t_eval`, tức mức tăng HV trên mỗi lần đánh giá có chi phí trung bình. Nhờ đó
  một ray khuếch đại tốn thời gian phải tạo ra mức tăng tương xứng mới được ưu tiên. Reward bị
  chặn ở 10, và được gán đúng arm kể cả khi worker trả kết quả bất đồng bộ.
- **Pilot (1 seed, không dùng để kết luận):** `tanh` 60 s → `p_core_k0 = 0.88` (tự co về FlatGP);
  `exp2_wide` 90 s → `p_amp_mut = 0.88`, `p_core_k0 = 0.03`. Hai chiều phân bổ ngược nhau đúng như giả thuyết.

### 2.2 Lazy Lawson: `--lazy-lawson`
Mọi lần fit trong tìm kiếm dùng LM thuần (như `--no-lawson`). Sau khi đánh giá đầy đủ, chỉ những
rung có sai số nằm trong `10^0.15 ×` envelope của archive (toàn cục hoặc ngách) mới được polish
bằng LM + 6 vòng Lawson (300 nút). Kết quả polish chỉ được giữ nếu điểm kiểm định tốt hơn.
Chỉ áp dụng ở `f64`; ở `dd` đã dùng `--no-lawson` sẵn. Thống kê:
`lazy_lawson_polish`, `lazy_lawson_improved`.

### 2.3 Random immigrants khi trì trệ: `--stagnation SEC`
Nếu HV archive không tăng trong `SEC` giây: xoá pool gần front (archive vẫn giữ nguyên), reset AOS
về phân bổ ban đầu, và trong `SEC/2` giây tiếp theo 30% số con được nuôi từ chương trình rỗng
(gốc). Thống kê: `stagnation_restarts`, `immigrants`.

## 3. Giả thuyết và giao thức

- **H1 (chính):** `LadderGP-AOS` (`full`) không thua FlatGP trên bất kỳ hàm nào và thắng có ý nghĩa
  trên miền rộng. Tức là AOS loại bỏ được mặt trái của khuếch đại mà vẫn giữ mặt lợi.
- **H2:** `full` > `legacy` trên các hàm miền hẹp mà legacy đang thua.
- **H3 (ablation):** mỗi kỹ thuật riêng lẻ (`aos`, `lazy`, `stag`) so với `legacy`.

Runner: `experiments/run_search_techniques.py`. Thiết lập: seed held-out `100..109`, vì pilot dùng
seed 0; `300s × 8 workers`, `K=4`, `LA=3`, `cmax=16`. Thống kê: Mann–Whitney hai phía, Holm theo
từng họ so sánh, Cliff's δ kèm CI bootstrap. Báo cáo ghi ra
`results/SUMMARY_SEARCH_TECHNIQUES_300s.md`, cập nhật sau mỗi 10 lần chạy và resume được.

| Phase | Arm × target × seed | Số lần chạy | Thời gian (`--jobs 1`) | (`--jobs 2`) |
|---|---|---:|---:|---:|
| `main` | `full, legacy, flat` × 9 × 10 | 270 | ~22.5 h | ~11.3 h |
| `ablation` | `aos, lazy, stag` × 4 × 10 | 120 | ~10 h | ~5 h |

`--jobs 2 --workers 8` dùng hết 16 luồng logic. Nếu máy chỉ có 8 lõi vật lý thì nên dùng `--jobs 1`,
vì hai job tranh lõi sẽ làm sai ngân sách wall-clock của từng seed (dù tất cả arm đều bị ảnh hưởng như nhau).

```powershell
python experiments/run_search_techniques.py --phase main --jobs 1 --workers 8
python experiments/run_search_techniques.py --phase ablation --jobs 1 --workers 8
python experiments/run_search_techniques.py --report-only
```

## 4. Rủi ro và việc tiếp theo
- Credit dựa trên ΔHV thường thưa và giảm dần cuối run. Pursuit giữ `p_min`, nên không arm nào bị
  tắt hẳn, nhưng phân bổ có thể "đóng băng" sớm. Nếu kết quả cho thấy vấn đề này, cân nhắc
  sliding-window credit hoặc DMAB (Fialho et al., 2008).
- Có thể thêm thí nghiệm `exp2 --precision dd --no-lawson --aos` để kiểm tra H1 ở độ chính xác mở rộng.
- Lần chạy legacy/FlatGP mới trên seed `100..109` thay cho số liệu per-seed cũ, vốn không còn trong
  `results/`. Các median đã công bố vẫn dùng được để đối chiếu xem kết quả có lặp lại không.
