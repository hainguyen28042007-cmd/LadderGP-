# Repo baseline bên ngoài (bộ rút gọn, shallow clone 2026-12-15)

Chỉ giữ các repo dùng để chạy hoặc tham chiếu trực tiếp trong thí nghiệm. Các thư mục con bị
`.gitignore` bỏ qua (mỗi thư mục có `.git` riêng). Đây là mã của bên thứ ba: chưa được cài hay
chạy; hãy cài trong môi trường ảo riêng. Để tái tạo:
`git clone https://github.com/<repo> <thư mục>` rồi `git checkout <commit>`.

| Thư mục | GitHub | Commit | Paper | Vai trò |
|---|---|---|---|---|
| `autonumerics_zero` | google-deepmind/autonumerics_zero | 8acf6c8 | AutoNumerics-Zero (ICML 2026) | Baseline chính: không gian tìm kiếm, cost model, chứng minh cận sai số; chạy thật qua `baseline/run_an0_official.py` |
| `operon` / `pyoperon` | heal-research/operon & pyoperon | d4b53a63 / dbbf47b | Operon (GECCO 2020) | Baseline GP đã chạy cả bản `f32` (`run_external.py`) và bản tự build native `f64` (`run_operon_f64_wsl.py`) |
| `PySR` | MilesCranmer/PySR | a306393 | PySR (arXiv 2023) | Probe kiểm tra độ nhạy `Float64` (`run_external.py --methods pysr`) |
| `eggp` | folivetti/eggp | main | rEGGression / eggp (GECCO 2025) | Probe kiểm tra độ nhạy e-graph GP (`run_external.py --methods eggp`) |
| `MCTS-4-SR` | PKU-CMEGroup/MCTS-4-SR | 1a67eef | iMCTS-SR (NeurIPS 2025) | Tham khảo tìm kiếm cây SOTA (ngoài phạm vi chạy chính) |

Đã bỏ: LLM-SR, llm-srbench, SR4MDL, PSRN, TPSR, symbolicregression, deep-symbolic-optimization,
srbench, funsearch, rlibm. Các repo này hoặc cần LLM/GPU/mô hình pretrain nên không chạy được ở
ngân sách `300s × 8 CPU`, hoặc chỉ dùng cho phần related work.
