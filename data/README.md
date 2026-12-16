# Dữ liệu so sánh (comparison data, bộ rút gọn)

Dữ liệu và kết quả dùng để so sánh LadderGP/PULSE với baseline. Các file trong `external/` được
sao chép nguyên trạng từ repo gốc (xem [`../baseline/repos/REPOS.md`](../baseline/repos/REPOS.md)
cho commit; SR4MDL và SRBench lấy từ các commit `a79f526` và `2aabbb6`) và giữ license của repo đó.

```text
data/
  laddergp_baselines/      Bản sao kết quả baseline nội bộ (nguồn: results/baselines/)
  external/
    autonumerics_zero/     AN0: baselines.py, graph_examples.py, ground_truth.py, config đếm phép toán,
                           error_bound_proofs/*.cpp (chương trình exp2 f2..f10 đã công bố + chứng minh MRE)
    imcts/                 iMCTS-SR (NeurIPS 2025): kết quả theo bộ benchmark + imcts_blackbox_summary.csv
    sr4mdl/                MDLformer (ICLR 2025): kết quả đầy đủ black-box / white-box (csv.gz)
    srbench/docs_csv/      SRBench: bảng tổng hợp, pareto, thông tin dataset (CSV nhỏ)
```

## Ghi chú

- **Liên quan trực tiếp nhất:** `external/autonumerics_zero/`, cùng bài toán xấp xỉ hàm theo số
  phép toán và cùng lưới `unseen_test` với `an0_published`.
- **Khác metric:** kết quả SR (SRBench, SR4MDL, iMCTS) đo trên dữ liệu hồi quy (R², tỉ lệ tìm lại
  công thức), không cùng metric với LadderGP (sai số tương đối lớn nhất theo số phép toán). Dùng
  chúng cho bối cảnh related work, hoặc chạy lại PySR/Operon/iMCTS trên các hàm mục tiêu của LadderGP.
- **Đã bỏ:** kết quả TPSR, dữ liệu LLM-SR, LLM-SRBench và hai file feather lớn của SRBench (~99 MB).
- `laddergp_baselines/` là bản sao; các script vẫn ghi vào `results/baselines/`.
