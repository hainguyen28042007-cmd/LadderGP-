# Papers tham khảo / baseline (bộ rút gọn, cập nhật 2026-12-16)

Mỗi hướng nghiên cứu giữ một đại diện, ưu tiên công trình gần đây và chạy được làm baseline.
Hạng hội nghị theo CORE (A*, A), tạp chí theo SJR (Q1). Repo nằm trong
[`../baseline/repos/`](../baseline/repos/REPOS.md), dữ liệu so sánh trong [`../data/`](../data/README.md).

| Hướng | File | Paper | Venue (hạng) | Repo / data | Dùng trong bài |
|---|---|---|---|---|---|
| Cùng bài toán | `2026_ICML_AutoNumerics-Zero_Real.pdf` | Real et al., *AutoNumerics-Zero* (arXiv 2312.08472) | ICML 2026 (A*) | `autonumerics_zero`, `data/external/autonumerics_zero` | Baseline chính; các chương trình in trong bài và chứng minh cận sai số |
| GP symbolic regression | `2023_arXiv_PySR_Cranmer.pdf` | Cranmer, *PySR / SymbolicRegression.jl* (2305.01582) | arXiv, chưa bình duyệt | `PySR` | Baseline GP chạy được, phổ biến nhất |
| GP symbolic regression | (không có PDF arXiv) | Burlacu et al., *Operon C++* | GECCO 2020 Companion (A) | `pyoperon` | Baseline GP đã có trong bảng baseline ngoài |
| Tìm kiếm cây | `2025_NeurIPS_iMCTS-SR_PKU.pdf` | *Improving MCTS for Symbolic Regression* (2509.15929) | NeurIPS 2025 (A*) | `MCTS-4-SR`, `data/external/imcts` | SOTA tìm kiếm gần nhất, chạy được (C++) |
| Neural-guided search | `2025_ICLR_SR4MDL_MDLformer_Yu.pdf` | Yu et al., *SR via MDLformer-guided search* (2411.03753) | ICLR 2025 (A*) | `data/external/sr4mdl` | Đại diện transformer/pretrain (related work) |
| Liệt kê vét cạn | `2025_NatComputSci_PSRN-PSE_Ruan.pdf` | Ruan et al., *Parallel symbolic enumeration* (2407.04405) | Nature Comput. Sci. 2025 (Q1) | — | So sánh với việc PULSE liệt kê thư viện bộ khuếch đại |
| RL / lai | `2022_NeurIPS_uDSR_Landajuela.pdf` | Landajuela et al., *Unified Deep Symbolic Regression* | NeurIPS 2022 (A*) | — | Đại diện họ DSR (related work) |
| LLM-guided evolution | `2025_ICLR_LLM-SR_Shojaee.pdf` | Shojaee et al., *LLM-SR* (2404.18400) | ICLR 2025 (A*) | — | Đại diện LLM + tiến hoá chương trình (thay cho cả FunSearch) |
| Benchmark / giao thức | `2021_NeurIPS-DB_SRBench_LaCava.pdf` | La Cava et al., *SRBench* (2107.14351) | NeurIPS 2021 D&B (A*) | `data/external/srbench` (bảng CSV) | Chuẩn giao thức thống kê, bối cảnh benchmark |
| Thư viện toán số học | `2021_PLDI_RLIBM-32_Lim.pdf` | Lim & Nagarakatte, *RLIBM-32* (2104.04043) | PLDI 2021 (A*) | — | Hướng libm có cận sai số (related work) |

Đã bỏ khỏi bộ rút gọn (vẫn có thể trích dẫn từ trí nhớ nếu cần): TPSR, E2E Transformer, DSR,
LLM-SRBench, FunSearch, RLIBM-ALL, RLIBM-Prog.

Hạng venue lấy từ trang proceedings/arXiv; nên kiểm tra lại trên CORE portal và SJR trước khi nộp.
