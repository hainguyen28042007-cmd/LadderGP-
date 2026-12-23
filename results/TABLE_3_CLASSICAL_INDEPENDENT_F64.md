# Table 3 — Independent Deterministic Classical Baselines (`C1–C4`)

- **Implementation:** [`baseline/classical_independent.py`](../baseline/classical_independent.py) — 100% standalone numerical analysis implementation sharing **zero code** with `pulse.py` or `screen.py`.
- **Families:**
  - `C1`: Taylor / Maclaurin polynomials + Horner evaluation.
  - `C2`: Minimax polynomial & rational approximation (Remez / Differential Correction) converted to canonical monic Euclidean continued fractions (`xR(x)` for `log1p`, $\sqrt{x}R(x^2)$ for `bessel`).
  - `C3`: Chebyshev interpolation & barycentric AAA rational approximation converted to `P/Q`.
  - `C4`: Standalone Scaling-and-Squaring (`f(x) = (r(x/2^k))^(2^k)` for `exp2`/`exp2_wide`, double-angle `2y^2 - 1` for `cos`/`cos_wide`, `2y/(1+y^2)` for `tanh`).
- **Strict op-set & pole filtering:** Uses only `{+, -, *, /}` (`sqrt` only for `bessel`/`airy`); no out-of-set range reduction (`floor`, bit-shifts). Every candidate on the 7 non-`sqrt` targets is pole-filtered via degree-10 `TaylorModel` (`dps=60`).
- **Definition of `Best Classical (Valid)`:** **Pareto union** across all valid (`TaylorModel PASS`) programs from `C1–C4` (hence `Best` can exceed the best single family column when different families win at different op counts $c$).

## Pole-Filtered Hypervolume Across All 9 `f64` Targets + `exp2 dd`

| Target | Window | `C1` Taylor | `C2` Minimax CF | `C3` AAA | `C4` S&S | **Best Classical (Valid Union)** | Poles Excluded |
|---|---:|---:|---:|---:|---:|---:|---:|
| `exp2` | 7..16 | 46.35 | 104.03 | 45.91 | 112.53 | **113.26** | 3 |
| `cos` | 7..16 | 64.75 | 113.59 | 105.23 | 98.00 | **114.67** | 2 |
| `erf` | 5..16 | 2.13 | 75.95 | 58.43 | 0.00 | **75.95** | 3 |
| `tanh` | 7..16 | 22.78 | 121.72 | 117.87 | 90.36 | **126.47** | 3 |
| `log1p` | 7..16 | 9.09 | 90.92 | 49.39 | 0.00 | **90.92** | 0 |
| `bessel` | 6..16 | 80.66 | 123.86 | 113.84 | 0.00 | **125.60** | 0 |
| `airy` | 10..20 | 0.00 | 19.81 | 10.91 | 0.00 | **19.81** | 0 |
| `exp2_wide` | 7..16 | 4.47 | 43.80 | 10.50 | 78.15 | **78.15** | 4 |
| `cos_wide` | 7..16 | 28.82 | 82.52 | 14.24 | 80.05 | **88.66** | 3 |
| `exp2 (106-bit dd)` | 7..16 | — | — | — | **103.88** *(Padé-at-0, 17.96 dig)* | **103.88** | 0 |

Reproduce: `python baseline/classical_independent.py`
