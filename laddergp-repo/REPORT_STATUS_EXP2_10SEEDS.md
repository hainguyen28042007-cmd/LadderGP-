# Báo cáo tình trạng LadderGP và thực nghiệm exp2

Ngày lập báo cáo: 30/11/2026

## 1. Phạm vi và nguồn dữ liệu

Báo cáo đối chiếu proposal_laddergp.pdf, Paper.pdf về AutoNumerics-Zero, code hiện tại trong thư mục `laddergp/`, và các JSON/hình đã lưu trong `figures/`.

Hai PDF là tài liệu tham khảo, không phải chỉ dẫn thao tác cho code.

## 2. Kết luận điều hành

Code hiện tại đã trở thành một prototype chạy end-to-end: tạo core/amplifier, fit hằng số, đánh giá nhiều rung, lưu Pareto/search front và tổng hợp nhiều seed. Self-test, compile và smoke test đều đã pass.

Tuy nhiên, kết quả hiện tại chưa đủ để khẳng định các claim chính của proposal:

1. Đây là theory-guided exp2 search vì code khởi tạo và lọc amplifier theo dạng squaring lý thuyết.
2. Front hiện tại chưa tái tạo được front 2^x của Paper gốc ở operation count 7–10.
3. Sai số hiện tại là sampled estimate, chưa phải interval-certified bound.
4. Bộ thực nghiệm chưa đủ targets, baselines, ablations và matched-compute protocol như proposal.

Trạng thái phù hợp nhất hiện nay: **prototype thuật toán chạy được, bằng chứng thực nghiệm mới ở mức pilot**.

## 3. Những gì đã làm được

- Biểu diễn core DAG, amplifier DAG và số lần lặp `k`.
- Ray evaluation: một cấu trúc tạo ra nhiều điểm theo các rung.
- LM/Lawson fitting, pull-back warm start, racing và fingerprint bucket.
- Archive theo operation count và discrete hypervolume.
- Lưu front sau từng seed và front hợp nhất bằng Matplotlib.
- Xử lý runtime overflow khi tính float32 ULP.
- Sửa lỗi chỉ số hằng số cố định trong `fixed_const_indices()`.

Các phần chính nằm trong [search.py](laddergp/search.py), [fitting.py](laddergp/fitting.py), [fingerprints.py](laddergp/fingerprints.py), [dag.py](laddergp/dag.py), [plots.py](laddergp/plots.py) và [cli.py](laddergp/cli.py).

## 4. Tình trạng lần chạy gần nhất

### 4.1 Phạm vi seed

File [exp2_10seeds_front.json](figures/combined/exp2_10seeds_front.json) ghi:

- `seed_count = 10`;
- các seed thực tế là `0, 1, ..., 9`;
- không có file `exp2_seed_010_front.json`.

Vì vậy, nếu “seed = 10” nghĩa là 10 lần chạy thì dữ liệu đúng. Nếu nghĩa là một run đơn với giá trị seed 10 thì run đó chưa được lưu.

### 4.2 Hypervolume

| Seed | Hypervolume |
|---:|---:|
| 0 | 48.5800 |
| 1 | 58.7167 |
| 2 | 58.2858 |
| 3 | 50.2271 |
| 4 | 59.2569 |
| 5 | 54.5057 |
| 6 | 52.3586 |
| 7 | 50.3799 |
| 8 | 48.6926 |
| 9 | 50.1986 |

Tóm tắt:

- median: **51.3692**;
- IQR: **50.2057–57.3408**;
- mean ± sample SD: **53.1202 ± 4.2530**;
- min–max: **48.5800–59.2569**;
- seed tốt nhất: **seed 4**.

Độ dao động giữa seed đáng kể, nên không được chỉ báo cáo seed tốt nhất.

### 4.3 Front hợp nhất

Front trong [exp2_10seeds_front.json](figures/combined/exp2_10seeds_front.json) là sampled maximum relative error:

| Operations | Current combined sampled error |
|---:|---:|
| 7 | 7.511e-6 |
| 8 | 4.786e-8 |
| 9 | 4.408e-8 |
| 10 | 1.333e-8 |
| 11 | 3.330e-9 |
| 12 | 2.151e-9 |
| 14 | 5.065e-11 |
| 15 | 1.566e-11 |

Hình tương ứng: [exp2_10seeds_pareto_front.png](figures/combined/exp2_10seeds_pareto_front.png) và [exp2_10seeds_search_front.png](figures/combined/exp2_10seeds_search_front.png).

## 5. So sánh với Paper và proposal

| Operations | Paper proof bound | Proposal sampled refit | Current combined sampled front |
|---:|---:|---:|---:|
| 7 | 8.417e-10 | 5.7e-10 | 7.511e-6 |
| 8 | 1.360e-11 | 9.0e-12 | 4.786e-8 |
| 9 | 2.150e-13 | 1.4e-13 | 4.408e-8 |
| 10 | 5.400e-15 | 2.2e-15 | 1.333e-8 |

So với Paper, front hiện tại kém khoảng:

- 8,924 lần tại 7 operations;
- 3,519 lần tại 8 operations;
- 205,006 lần tại 9 operations;
- 2,469,022 lần tại 10 operations.

Đây chưa phải so sánh hoàn toàn đồng nhất: Paper dùng proof bound, proposal dùng fixed-structure multiprecision refit, còn kết quả hiện tại là sampled search output. Tuy vậy, khoảng cách lớn cho thấy search hiện tại chưa đạt mục tiêu tái tạo front 2^x.

## 6. Những điểm cần lưu ý

### 6.1 Claim zero-knowledge chưa khớp hoàn toàn

Trong [search.py](laddergp/search.py), search exp2 khởi tạo `theory_square_amp()` và loại amplifier không thuộc dạng lý thuyết. Kết quả nên được gọi là **theory-guided** cho đến khi có một nhánh không dùng prior này.

### 6.2 Chưa có chứng nhận sai số

Các kết quả là maximum trên evaluation grid, không chứng minh sai số trên toàn miền `(0, 1]`. Không nên gọi chúng là proven bounds.

### 6.3 Hypervolume không tính toàn bộ front

Hypervolume dùng `cmax=12`, trong khi front có điểm tới 15 operations. Các điểm trên 12 được lưu/vẽ nhưng không đóng góp vào hypervolume. Quy ước này phải giữ cố định khi so sánh.

### 6.4 Budget chưa matched với proposal/Paper

Code hiện tại chạy tuần tự một process. Proposal mô tả budget theo core-hours trên nhiều core. Vì vậy wall-clock của 10 seed chưa thể dùng để tuyên bố giảm compute so với Paper nếu chưa ghi rõ CPU, số core, BLAS threads và tổng core-hours.

### 6.5 Thiếu metadata reproducibility

Các JSON front chưa lưu budget, commit hash, Python/NumPy/SciPy version, CPU và thời gian thực tế từng seed.

## 7. Những phần chưa đạt trong proposal

- Chưa có interval arithmetic certification.
- Chưa có precision escalation đầy đủ cho search headline.
- Chưa có proof float32 ULP trên toàn miền input.
- Chưa có benchmark throughput phần cứng.
- Chưa đủ bảy target.
- Chưa có đầy đủ baseline AutoNumerics-Zero, PySR, Operon và matched-budget.
- Chưa có đầy đủ ablation cho ray evaluation, pull-back và inner-loop fitter.
- Chưa có bootstrap interval hoặc kiểm định thống kê.

## 8. Đánh giá cuối cùng

**Về thuật toán:** ý tưởng core–amplifier–ray hợp lý và pipeline cốt lõi đã hoạt động.

**Về thực nghiệm:** batch 10 seed chứng minh hệ thống chạy ổn định, nhưng chưa chứng minh ưu thế so với AutoNumerics-Zero. Seed 4 là tốt nhất nhưng không đại diện cho toàn bộ batch.

**Mức độ sẵn sàng cho paper:** chưa sẵn sàng cho claim chính của proposal. Hiện phù hợp để viết preliminary/pilot result.

## 9. Việc cần làm tiếp theo

1. Chạy baseline amplifier-disabled với cùng seed và budget.
2. Chạy bản exp2 không dùng `theory_square_amp()`.
3. Lưu metadata đầy đủ cho từng run.
4. Bổ sung targets, baselines và ablations.
5. Certification các headline programs bằng interval arithmetic hoặc phương pháp tương đương.
6. Báo cáo median/IQR hoặc bootstrap, không chỉ best seed.

### Câu kết luận có thể dùng trong bản thảo

> LadderGP hiện đã có prototype end-to-end cho amplifier-aware genetic programming, gồm ray evaluation, pull-back fitting, racing, fingerprinting và tổng hợp Pareto fronts. Trên batch 10 seed cho exp2, hệ thống chạy ổn định và đạt median discrete hypervolume 51.37. Tuy nhiên, batch hiện tại chưa tái tạo được front 2^x của AutoNumerics-Zero ở 7–10 operations, và kết quả mới là sampled estimates chưa được certification. Do search exp2 hiện còn dùng prior squaring, kết quả nên được xem là theory-guided preliminary evidence thay vì bằng chứng cho zero-knowledge method.

