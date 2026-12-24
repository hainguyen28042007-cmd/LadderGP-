# *A Priori* H4 Slope Law Verification (`cos`, `tanh`) & AN0 Shared-DAG Core Analysis

This report records two targeted analytical studies supporting the **GECCO 2027 Track GP** paper:
1. **Strict *a priori* verification of the Ray Slope Law (H4)** on two new function families (`cos` with $|A|=3, \alpha_{\text{amp}}=2$ and `tanh` with $|A|=4, \alpha_{\text{amp}}=1$), pre-registered and committed in [`docs/PREREGISTRATION_H4_COS_TANH.md`](../docs/PREREGISTRATION_H4_COS_TANH.md) (`edd0851`) **before** writing or executing `experiments/verify_h4_apriori_cos_tanh.py`.
2. **Algebraic & representational analysis of AN0's 7-op shared-DAG core (`u = x + c3/x`)**, quantifying why `PULSE-Ray` (monic CF seeds) trails AN0 at $c \le 10$ and why tree-based GP (`Operon`, `PySR`) suffers an exponential op blowup (`79` tree ops for AN0's `10`-op DAG).

---

## 1. *A Priori* Pre-Registered H4 Verification (`12/12 PASS`)

Formula pre-registered at commit `edd0851`:
$$s_{\text{ray}}(q, \beta, |A|, \alpha_{\text{amp}}) = \frac{(q - \alpha_{\text{amp}})\log_{10}(\beta)}{|A|} \quad [\text{digits/op}].$$

Executed via `python experiments/verify_h4_apriori_cos_tanh.py` (raw JSON: `figs/confirm_200_209/H4_APRIORI_COS_TANH.json`):

| Family (`|A|`, $\alpha_{\text{amp}}$) | Domain | Core in $x^2$ | Order $q$ | Pred $s_{\text{ray}}$ | Emp $s_{\text{ray}}$ (`k=3..7`) | Rel Err | $R^2$ | Status (`±2%`) | `f64` Peak (`k*`) | `f64` Post-Floor [dig/rung] |
|---|---|---|---:|---:|---:|---:|---:|:---:|---:|---:|
| `cos` (`|A|=3, α=2`) | `[0, π/2]` | `[1/1]` | 6 | 0.40137 | 0.40142 | `+0.012%` | 1.000000 | **PASS** | 10.88 (`k=8`) | **`-0.577`** |
| `cos` (`|A|=3, α=2`) | `[0, π/2]` | `[2/1]` | 8 | 0.60206 | 0.60219 | `+0.022%` | 1.000000 | **PASS** | 12.23 (`k=5`) | **`-0.596`** |
| `cos` (`|A|=3, α=2`) | `[0, π/2]` | `[2/2]` | 10 | 0.80275 | 0.80286 | `+0.015%` | 1.000000 | **PASS** | 13.27 (`k=4`) | **`-0.604`** |
| `cos` (`|A|=3, α=2`) | `[0, 4π]` | `[1/1]` | 6 | 0.40137 | 0.40434 | `+0.739%` | 0.999974 | **PASS** | 9.46 (`k=10`) | — |
| `cos` (`|A|=3, α=2`) | `[0, 4π]` | `[2/1]` | 8 | 0.60206 | 0.61029 | `+1.367%` | 0.999912 | **PASS** | 10.86 (`k=8`) | **`-0.579`** |
| `cos` (`|A|=3, α=2`) | `[0, 4π]` | `[2/2]` | 10 | 0.80275 | 0.80998 | `+0.902%` | 0.999962 | **PASS** | 11.49 (`k=7`) | **`-0.588`** |
| `tanh` (`|A|=4, α=1`) | `(0, 2]` | `[0/1]` | 5 | 0.30103 | 0.30139 | `+0.120%` | 0.999999 | **PASS** | 14.99 (`k=12`) | — |
| `tanh` (`|A|=4, α=1`) | `(0, 2]` | `[1/1]` | 7 | 0.45154 | 0.45178 | `+0.052%` | 1.000000 | **PASS** | 15.05 (`k=10`) | — |
| `tanh` (`|A|=4, α=1`) | `(0, 2]` | `[1/2]` | 9 | 0.60206 | 0.60224 | `+0.029%` | 1.000000 | **PASS** | 15.16 (`k=6`) | **`-0.012`** |
| `tanh` (`|A|=4, α=1`) | `(0, 8]` | `[0/1]` | 5 | 0.30103 | 0.30160 | `+0.189%` | 0.999998 | **PASS** | 15.10 (`k=12`) | — |
| `tanh` (`|A|=4, α=1`) | `(0, 8]` | `[1/1]` | 7 | 0.45154 | 0.45226 | `+0.159%` | 0.999999 | **PASS** | 15.16 (`k=8`) | **`+0.013`** |
| `tanh` (`|A|=4, α=1`) | `(0, 8]` | `[1/2]` | 9 | 0.60206 | 0.60295 | `+0.148%` | 0.999999 | **PASS** | 15.17 (`k=6`) | **`-0.001`** |

### Key Conclusions from *A Priori* H4 Verification
1. **12/12 pre-registered slope predictions pass** within `+0.01%` to `+1.37%` ($R^2 \ge 0.99991$), validating H4 across two new amplifier costs ($|A| \in \{3, 4\}$) and the quadratic sensitivity exponent $\alpha_{\text{amp}} = 2$.
2. **`float64` rounding-floor asymmetry explains screening behavior on `cos` and `tanh`:**
   - On `cos`, $A_{\cos}'(1) = 4$ causes `float64` accuracy to degrade at **`-0.58` to `-0.60` digits/rung** (matching the predicted $-2\log_{10}(2) = -0.602$), capping double-angle `cos` at `10.88–13.27` digits on `[0, π/2]`—explaining from first principles why pull-back screening selects `P = {flat}` on narrow `cos`.
   - On `tanh`, $A_{\tanh}(y) = 2y/(1+y^2)$ is numerically contractive in relative error (`~0.00` dig/rung rounding loss past $k^*$, holding `15.16` digits through $k=12$), yet its high rung cost $|A|=4$ limits slope to `0.30–0.60` dig/op—explaining why flat odd CF wins on narrow `(0, 2]`.

---

## 2. Structural & Algebraic Analysis of AN0's 7-Op Shared-DAG Core (`u = x + c3/x`)

Executed via `python experiments/analyze_an0_shared_dag.py` (raw JSON: `figs/confirm_200_209/AN0_SHARED_DAG_ANALYSIS.json`).

### 2.1 Representation Blowup: Shared DAG vs. Expression Trees (`Operon`, `PySR`)
AN0's `exp2` front (`c = 7..10`) reuses BOTH the internal subexpression $u = x + c_3 / x$ (fan-out 2) and each repeated squaring output $y_{j+1} = y_j \times y_j$ (fan-out 2):

| AN0 Program (`exp2`) | `c_DAG` | `c_Tree` (no sharing) | Tree Overhead | `# Consts` | Unseen `f64` Digits | Shared Nodes (`fan-out`) |
|---|---:|---:|---:|---:|---:|---|
| Core $k=0$ | 7 | 9 | `+2` | 5 | 9.08 | 1 (`u`, fan-out 2) |
| Core + 1 squaring | 8 | 19 | `+11` | 5 | 10.88 | 2 (`u`, $y_0$) |
| Core + 2 squarings | 9 | 39 | `+30` | 5 | 12.68 | 3 (`u`, $y_0$, $y_1$) |
| Core + 3 squarings | **10** | **79** | **`+69`** | 5 | 14.29 | 4 (`u`, $y_0$, $y_1$, $y_2$) |

Any purely tree-based GP system (`Operon`, `PySR`) must synthesize a **79-operation tree** to express the exact same function AN0 evaluates in **10 DAG operations**.

### 2.2 Why AN0's 7-Op Core Outperforms Monic `[3/3]` CF at $c \le 10$
Substituting $u = x + c_3/x = (x^2 + c_3)/x$ into AN0's 7-op core $g(x) = 1 + \frac{2a}{-a + u + c_1/u}$ yields a **palindromic type `(4, 4)` rational function**:
$$g(x) = \frac{x^4 + a x^3 + (2c_3 + c_1)x^2 + a c_3 x + c_3^2}{x^4 - a x^3 + (2c_3 + c_1)x^2 - a c_3 x + c_3^2} = \frac{P_4(x)}{P_4(-x)}.$$
- A general `(4, 4)` monic Euclidean CF requires **`9` DAG ops** (`2n + 1`), whereas AN0's shared subexpression $u = x + c_3/x$ folds this palindromic `(4, 4)` family into **`7` DAG ops** (saving **2 ops**).
- Exact multiprecision (`dps=80`) evaluation of the closed-form AN0 core vs. diagonal Padé approximants on `[0, 1]` shows:
  - **Asymptotic Taylor order at $x \to 0$:** exact $q = 7.0000$ (matching `[3/3]` Padé's $O(x^7)$ order, because the palindromic constant-term relation $c_3^2$ constrains one degree of freedom relative to `[4/4]` Padé—hence its empirical H4 slope is $1.806$ dig/op, not $2.408$).
  - **Leading $|x^7|$ error constant:** AN0 7-op = **`8.293e-8`** vs. exact `[3/3]` Padé = **`7.626e-7`** (**`9.20×` smaller error**, i.e., a uniform **`+0.97` digits** at every rung $k = 0..4$ for the *exact same* 7-op DAG cost!).

| Rung $k$ | Cost `7+k` | AN0 7-op Closed-Form (`u=x+c3/x`) | Exact `[3/3]` Padé (7-op CF) | Exact `[2/2]` Padé (5-op CF, `5+k`) | Exact `[4/4]` Padé (9-op CF, `9+k`) |
|---:|---:|---:|---:|---:|---:|
| 0 | 7 | **7.08** | 6.11 (`-0.97`) | 3.64 (`c=5`) | 8.83 (`c=9`) |
| 1 | 8 | **8.89** | 7.92 (`-0.97`) | 4.85 (`c=6`) | 11.24 (`c=10`) |
| 2 | 9 | **10.69** | 9.73 (`-0.96`) | 6.06 (`c=7`) | 13.65 (`c=11`) |
| 3 | 10 | **12.50** | 11.54 (`-0.96`) | 7.27 (`c=8`) | 16.06 (`c=12`) |
| 4 | 11 | **14.31** | 13.34 (`-0.97`) | 8.47 (`c=9`) | 18.47 (`c=13`) |

- **Implication for GP & E-Graph SR:** Standard monic Euclidean CF (`cf_core`) is a canonical *linear chain* without internal DAG fan-out; it cannot express palindromic shared-variable factorizations like $u = x + c_3/x$ in 7 ops. Discovering such factored DAG forms naturally connects numerical program synthesis to **e-graph / algebraic equivalence search** (`rEGGression`, de França & Kronberger 2025) and **exhaustive small-op Pareto enumeration** (Fong & Motani 2025).
