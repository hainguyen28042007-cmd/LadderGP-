# Chẩn đoán `k > 0` & kiểm tra cực điểm trên nhánh bổ sung (`zk_diag_300s_5s`)

> **Phạm vi:** Hoàn tất `2/5` hàm (`tanh`, `log1p`, mỗi hàm `5 seeds × 300s`); `3` hàm còn lại (`bessel`, `airy`, `cos_wide`) được chấp nhận bỏ qua khi dừng mẻ tùy chọn. Tỷ lệ `POLE/FAIL` của `log1p` được xác minh lại sau khi sửa lỗi ép kiểu `mpf * mpi` trong `_tm_log1p` của `experiments/certify_programs.py`.

| Target | N | Điểm front `c>=cmin` dùng `k>0` | Toàn front `k>0` | `best_program` `k>0` | Không cực điểm (`IV`) | `POLE/FAIL` | Cận `IV` (`digits`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `tanh` | `5` | `12/39` (`30.8%`) | `13/70` (`18.6%`) | `3/5` | `5/5` | `0/5` | IV `7.38–12.57` |
| `log1p` | `5` | `17/42` (`40.5%`) | `22/72` (`30.6%`) | `3/5` | `5/5` | `0/5` | IV `6.83–8.52` |
