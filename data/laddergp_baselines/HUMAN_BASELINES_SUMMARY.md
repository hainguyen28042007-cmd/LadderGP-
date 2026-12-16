# Tổng hợp Baseline Người Làm (*Human-Crafted Numerical Baselines*)

> **Quy ước công bằng tuyệt đối:** Mọi baseline người làm đều được dựng thành DAG `laddergp.dag.Prog` tường minh (`{+, -, *, /, sqrt}`), đếm đúng số phép toán nguyên `prog.cost()`, và đánh giá trong `float64` trên đúng lưới kiểm tra `unseen_test(100_001)` (`100,001` điểm) như LadderGP. Riêng `HV` của `LadderGP-evolved` và `FlatGP` hiển thị cả **Median (10 seeds)** lẫn **Combined Front (gộp 10 seeds)** để so sánh ngang hàng với phương pháp tất định.

## 1. Bảng tổng hợp `HV(cmin..cmax)` trên 9 hàm mục tiêu

| Target (cửa sổ) | Poly Minimax | Padé `[L/M]` | Rational Minimax | Continued Frac | S&S (Padé) | S&S (Minimax) | `LadderGP-evolved` Med / Union | `FlatGP (no-amp)` Med / Union | Paper HV* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `exp2` (`7..16`) | 70.24 | 67.80 | 81.77 | 79.41 | 74.05 | 95.86 | 92.48 / 113.43 | 92.96 / 120.31 | 132.67 |
| `cos` (`7..16`) | 85.10 | 66.47 | 86.56 | 49.66 | 64.01 | 82.10 | 97.23 / 110.78 | 100.34 / 112.13 | 113.33 |
| `erf` (`5..16`) | 43.89 | 31.91 | 51.88 | 29.66 | - | - | 59.57 / 71.52 | 54.94 / 62.17 | - |
| `tanh` (`7..16`) | 54.86 | 73.69 | 96.79 | 84.37 | 54.93 | 70.54 | 76.67 / 92.78 | 87.50 / 123.91 | - |
| `log1p` (`7..16`) | 48.39 | 36.09 | 69.99 | 29.91 | 28.84† | 33.74† | 69.07 / 81.34 | 80.37 / 90.54 | - |
| `bessel` (`6..16`) | 90.27 | 81.90 | 95.87 | 63.35 | - | - | 65.68 / 88.90 | 94.30 / 122.95 | 123.67 |
| `airy` (`10..20`) | 13.48 | 3.46 | 12.02 | 3.11 | - | - | 15.98 / 17.37 | 20.37 / 23.85 | - |
| `exp2_wide` (`7..16`) | 22.20 | 11.22 | 27.94 | 12.09 | 34.38 | 56.11 | 55.06 / 77.05 | 51.57 / 56.60 | - |
| `cos_wide` (`7..16`) | 60.05 | 30.94 | 56.13 | 7.93 | 49.72 | 57.92 | 52.64 / 65.06 | 59.56 / 73.95 | - |

> † Lưu ý `log1p`: phép rút gọn nửa đối số giải tích $\ln(1+x) = 2\ln(1 + (\sqrt{1+x}-1))$ sử dụng `sqrt` (nằm ngoài tập toán tử `{+, -, *, /}` mặc định của LadderGP trên `log1p`).
> * `Paper HV` chỉ hiển thị cho các hàm có Pareto front đa điểm (`exp2`, `cos`, `bessel`).

## 2. Chi tiết từng hàm & Điểm tối ưu theo phương pháp

### Target `exp2` (`rel` error, miền `(0.00025, 1]`, cửa sổ `7..16`)

| Phương pháp | `HV(cmin..cmax)` | `HV(1..cmax)` | Điểm chính xác nhất (`ops`, `err`, `digits`) | Cấu trúc tiêu biểu |
|---|---:|---:|---|---|
| Poly Minimax | **70.24** | 83.42 | `16 ops`: `4.31e-09` (`8.37` dig) | `horner_x deg=8` |
| Padé [L/M] | **67.80** | 77.63 | `15 ops`: `1.54e-10` (`9.81` dig) | `[3/4]@x0=0.5_x` |
| Rational Minimax | **81.77** | 90.92 | `15 ops`: `1.65e-12` (`11.78` dig) | `[4/3]_x` |
| Continued Fraction | **79.41** | 86.82 | `16 ops`: `1.67e-15` (`14.78` dig) | `Euler exp2 CF N=5` |
| Scaling+Squaring (Padé) | **74.05** | 80.85 | `16 ops`: `4.65e-13` (`12.33` dig) | `k=5 Pade[2/3]` |
| Scaling+Squaring (Minimax) | **95.86** | 107.13 | `15 ops`: `2.80e-14` (`13.55` dig) | `k=3 poly(6)` |

### Target `cos` (`abs` error, miền `[0, 1.571]`, cửa sổ `7..16`)

| Phương pháp | `HV(cmin..cmax)` | `HV(1..cmax)` | Điểm chính xác nhất (`ops`, `err`, `digits`) | Cấu trúc tiêu biểu |
|---|---:|---:|---|---|
| Poly Minimax | **85.10** | 96.24 | `13 ops`: `2.83e-12` (`11.55` dig) | `even_x2 m=6` |
| Padé [L/M] | **66.47** | 72.45 | `16 ops`: `1.71e-11` (`10.77` dig) | `even_x2 [5/2]` |
| Rational Minimax | **86.56** | 92.28 | `16 ops`: `9.35e-14` (`13.03` dig) | `even_x2 [2/5]` |
| Continued Fraction | **49.66** | 54.30 | `16 ops`: `1.41e-09` (`8.85` dig) | `Thiele_x2 N=6` |
| Scaling+Squaring (Padé) | **64.01** | 65.37 | `16 ops`: `2.94e-13` (`12.53` dig) | `k=2 evenPade[5/0]` |
| Scaling+Squaring (Minimax) | **82.10** | 84.21 | `16 ops`: `7.99e-14` (`13.10` dig) | `k=3 evenPoly(4)` |

### Target `erf` (`abs` error, miền `(0.0005, 2]`, cửa sổ `5..16`)

| Phương pháp | `HV(cmin..cmax)` | `HV(1..cmax)` | Điểm chính xác nhất (`ops`, `err`, `digits`) | Cấu trúc tiêu biểu |
|---|---:|---:|---|---|
| Poly Minimax | **43.89** | 47.70 | `16 ops`: `6.11e-07` (`6.21` dig) | `odd_x*P(x^2) m=7` |
| Padé [L/M] | **31.91** | 33.46 | `13 ops`: `4.94e-05` (`4.31` dig) | `odd_erf(x)/x [2/3]` |
| Rational Minimax | **51.88** | 52.84 | `15 ops`: `6.36e-08` (`7.20` dig) | `odd_x*R(x^2) [2/4]` |
| Continued Fraction | **29.66** | 31.10 | `15 ops`: `8.67e-05` (`4.06` dig) | `Thiele_x N=6` |
| Scaling+Squaring (Padé) | - | - | *Không áp dụng* | - |
| Scaling+Squaring (Minimax) | - | - | *Không áp dụng* | - |

### Target `tanh` (`rel` error, miền `(0.00025, 1]`, cửa sổ `7..16`)

| Phương pháp | `HV(cmin..cmax)` | `HV(1..cmax)` | Điểm chính xác nhất (`ops`, `err`, `digits`) | Cấu trúc tiêu biểu |
|---|---:|---:|---|---|
| Poly Minimax | **54.86** | 64.37 | `16 ops`: `2.60e-08` (`7.59` dig) | `odd_x*P(x^2) m=7` |
| Padé [L/M] | **73.69** | 79.23 | `15 ops`: `2.15e-12` (`11.67` dig) | `odd_tanh(x)/x [3/3]` |
| Rational Minimax | **96.79** | 102.12 | `15 ops`: `1.15e-14` (`13.94` dig) | `odd_x*R(x^2) [1/5]` |
| Continued Fraction | **84.37** | 91.39 | `16 ops`: `8.46e-15` (`14.07` dig) | `Lambert depth=7` |
| Scaling+Squaring (Padé) | **54.93** | 54.93 | `15 ops`: `5.61e-11` (`10.25` dig) | `k=1 oddPade[2/2]` |
| Scaling+Squaring (Minimax) | **70.54** | 73.13 | `15 ops`: `1.73e-13` (`12.76` dig) | `k=1 oddRat[2/2]` |

### Target `log1p` (`rel` error, miền `(0.00025, 1]`, cửa sổ `7..16`)

| Phương pháp | `HV(cmin..cmax)` | `HV(1..cmax)` | Điểm chính xác nhất (`ops`, `err`, `digits`) | Cấu trúc tiêu biểu |
|---|---:|---:|---|---|
| Poly Minimax | **48.39** | 58.30 | `15 ops`: `1.05e-06` (`5.98` dig) | `x*P(x) deg=7` |
| Padé [L/M] | **36.09** | 40.19 | `15 ops`: `7.61e-06` (`5.12` dig) | `[4/3]@x0=0` |
| Rational Minimax | **69.99** | 78.12 | `16 ops`: `3.68e-11` (`10.43` dig) | `x*R(x) [3/4]` |
| Continued Fraction | **29.91** | 34.17 | `16 ops`: `3.68e-05` (`4.43` dig) | `Gauss log1p depth=5` |
| Scaling+Squaring (Padé) *(dùng `sqrt`)* | **28.84** | 30.26 | `14 ops`: `2.87e-04` (`3.54` dig) | `k=1 sqrt-halve Pade[1/4]` |
| Scaling+Squaring (Minimax) *(dùng `sqrt`)* | **33.74** | 33.74 | `11 ops`: `3.08e-04` (`3.51` dig) | `k=1 sqrt-halve u*rat[2/1]` |

### Target `bessel` (`abs` error, miền `(0.00025, 1]`, cửa sổ `6..16`)

| Phương pháp | `HV(cmin..cmax)` | `HV(1..cmax)` | Điểm chính xác nhất (`ops`, `err`, `digits`) | Cấu trúc tiêu biểu |
|---|---:|---:|---|---|
| Poly Minimax | **90.27** | 97.85 | `15 ops`: `1.13e-13` (`12.95` dig) | `sqrt(x)*P(x^2) m=6` |
| Padé [L/M] | **81.90** | 85.94 | `16 ops`: `2.10e-13` (`12.68` dig) | `sqrt(x)*R(x^2) [4/2]` |
| Rational Minimax | **95.87** | 98.49 | `16 ops`: `8.44e-15` (`14.07` dig) | `sqrt(x)*R(x^2) [1/5]` |
| Continued Fraction | **63.35** | 65.46 | `15 ops`: `2.56e-10` (`9.59` dig) | `Thiele_x2 N=5` |
| Scaling+Squaring (Padé) | - | - | *Không áp dụng* | - |
| Scaling+Squaring (Minimax) | - | - | *Không áp dụng* | - |

### Target `airy` (`abs` error, miền `(0.00025, 1]`, cửa sổ `10..20`)

| Phương pháp | `HV(cmin..cmax)` | `HV(1..cmax)` | Điểm chính xác nhất (`ops`, `err`, `digits`) | Cấu trúc tiêu biểu |
|---|---:|---:|---|---|
| Poly Minimax | **13.48** | 17.08 | `20 ops`: `8.11e-03` (`2.09` dig) | `horner_x deg=10` |
| Padé [L/M] | **3.46** | 3.92 | `17 ops`: `4.02e-01` (`0.40` dig) | `[2/6]@x0=0` |
| Rational Minimax | **12.02** | 14.58 | `19 ops`: `1.00e-02` (`2.00` dig) | `[5/4]_x` |
| Continued Fraction | **3.11** | 4.27 | `12 ops`: `4.92e-01` (`0.31` dig) | `Thiele_x N=5` |
| Scaling+Squaring (Padé) | - | - | *Không áp dụng* | - |
| Scaling+Squaring (Minimax) | - | - | *Không áp dụng* | - |

### Target `exp2_wide` (`rel` error, miền `(0.00025, 8]`, cửa sổ `7..16`)

| Phương pháp | `HV(cmin..cmax)` | `HV(1..cmax)` | Điểm chính xác nhất (`ops`, `err`, `digits`) | Cấu trúc tiêu biểu |
|---|---:|---:|---|---|
| Poly Minimax | **22.20** | 23.46 | `16 ops`: `8.76e-05` (`4.06` dig) | `horner_x deg=8` |
| Padé [L/M] | **11.22** | 11.42 | `16 ops`: `4.44e-03` (`2.35` dig) | `[3/4]@x0=4` |
| Rational Minimax | **27.94** | 28.82 | `15 ops`: `1.94e-05` (`4.71` dig) | `[4/3]_x` |
| Continued Fraction | **12.09** | 12.09 | `16 ops`: `1.47e-03` (`2.83` dig) | `Euler exp2 CF N=5` |
| Scaling+Squaring (Padé) | **34.38** | 34.89 | `16 ops`: `1.17e-07` (`6.93` dig) | `k=5 Pade[3/2]` |
| Scaling+Squaring (Minimax) | **56.11** | 58.30 | `16 ops`: `5.96e-11` (`10.22` dig) | `k=5 rat[3/2]` |

### Target `cos_wide` (`abs` error, miền `[-3.142, 3.142]`, cửa sổ `7..16`)

| Phương pháp | `HV(cmin..cmax)` | `HV(1..cmax)` | Điểm chính xác nhất (`ops`, `err`, `digits`) | Cấu trúc tiêu biểu |
|---|---:|---:|---|---|
| Poly Minimax | **60.05** | 64.15 | `15 ops`: `4.77e-10` (`9.32` dig) | `even_x2 m=7` |
| Padé [L/M] | **30.94** | 31.09 | `16 ops`: `9.45e-07` (`6.02` dig) | `even_x2 [5/2]` |
| Rational Minimax | **56.13** | 57.35 | `16 ops`: `3.32e-11` (`10.48` dig) | `even_x2 [5/2]` |
| Continued Fraction | **7.93** | 7.93 | `16 ops`: `6.29e-03` (`2.20` dig) | `Thiele_x2 N=6` |
| Scaling+Squaring (Padé) | **49.72** | 50.68 | `16 ops`: `5.98e-11` (`10.22` dig) | `k=3 evenPade[4/0]` |
| Scaling+Squaring (Minimax) | **57.92** | 58.88 | `16 ops`: `5.32e-11` (`10.27` dig) | `k=4 evenPoly(3)` |

