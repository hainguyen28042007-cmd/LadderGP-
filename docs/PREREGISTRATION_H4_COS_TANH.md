# Pre-Registration: *A Priori* Verification of Ray Slope Law (H4) on `cos` and `tanh`

- **Date:** 2026-12-24
- **Status:** **PRE-REGISTERED BEFORE EXECUTION** (committed prior to running `experiments/verify_h4_apriori_cos_tanh.py`)
- **Purpose:** Extend the Ray Slope Law (H4), previously checked post-hoc only on $2^x$ with $A(y)=y^2$ ($\beta=2, |A|=1, \alpha_{\text{amp}}=1$), to **two independent function families** with distinct amplifier costs $|A| \in \{3, 4\}$ and a new derivative amplification exponent $\alpha_{\text{amp}} = 2$.

---

## 1. General Law (H4)

For a local rational core $C(u)$ of Taylor truncation order $q$ (i.e., $|C(u) - g(u)| = O(|u|^q)$ as $u \to 0$) composed with $k$ applications of an exact functional-equation amplifier $A$ having domain contraction factor $\beta$, arithmetic op cost $|A|$ in $\{+, -, \times, /\}$, and derivative sensitivity growth $\|(A^{(k)})'\|_\infty = \Theta(\beta^{\alpha_{\text{amp}} k})$, the asymptotic accuracy gain per additional arithmetic op (before hitting the finite-precision rounding floor) is:

$$s_{\text{ray}}(q, \beta, |A|, \alpha_{\text{amp}}) = \frac{(q - \alpha_{\text{amp}}) \log_{10}(\beta)}{|A|} \quad [\text{digits / op}], \qquad \Delta_{\text{rung}} = (q - \alpha_{\text{amp}}) \log_{10}(\beta) \quad [\text{digits / rung}].$$

---

## 2. Exact *A Priori* Predictions Committed Before Execution

### Family A: $\cos(x)$ with Double-Angle Amplifier $A_{\cos}(y) = 2y^2 - 1$
- **Parameters:** $\beta = 2$, $|A| = 3$ ops ($y_1 = y \times y,\; y_2 = y_1 + y_1,\; y_3 = y_2 - 1$).
- **Amplification exponent:** Differentiating $A_{\cos}^{(k)}(\cos u) = \cos(2^k u)$ yields
  $$\left|(A_{\cos}^{(k)})'(\cos(x / 2^k))\right| = 2^k \left|\frac{\sin x}{\sin(x / 2^k)}\right| \sim 4^k \left|\frac{\sin x}{x}\right| \implies \mathbf{\alpha_{\text{amp}} = 2}.$$
- **Even Padé rational cores $C_{d,m}(u) = P_d(u^2) / Q_m(u^2)$:** Local order $q = 2(d + m) + 2$.
- **Evaluation domain & metric:** Max absolute error on $x \in [0, \pi/2]$ (standard `cos`) and $x \in [0, 4\pi]$ (wide stress domain), evaluated in high precision (`mpmath dps=80`) across rungs $k = 2..8$ (asymptotic regime where $R/2^k \ll 1$) and also in `float64` to verify the rounding floor.

| Core Type $(d, m)$ in $x^2$ | Local Order $q$ | Predicted $\Delta_{\text{rung}}$ [dig/rung] | Predicted $s_{\text{ray}}$ [dig/op] | Pre-Registered Pass Tolerance |
|---|---:|---:|---:|---|
| `[1/1]` in $x^2$ (`[2/2]` even) | 6 | **`1.20412`** | **`0.40137`** | Within `±2%` across $k = 3..7$, $R^2 \ge 0.9999$ |
| `[2/1]` in $x^2$ (`[4/2]` even) | 8 | **`1.80618`** | **`0.60206`** | Within `±2%` across $k = 3..7$, $R^2 \ge 0.9999$ |
| `[2/2]` in $x^2$ (`[4/4]` even) | 10 | **`2.40824`** | **`0.80275`** | Within `±2%` across $k = 3..7$, $R^2 \ge 0.9999$ |

- **Additional *a priori* `float64` rounding-floor prediction for `cos`:** Because $\alpha_{\text{amp}} = 2$, `float64` rounding error after $k$ steps grows as $\Theta(4^k \epsilon_{\text{mach}})$, losing **`0.602` digits per rung** once truncation falls below the rounding floor ($k \ge k^*$).

---

### Family B: $\tanh(x)$ with Double-Angle Amplifier $A_{\tanh}(y) = \frac{2y}{1 + y^2}$
- **Parameters:** $\beta = 2$, $|A| = 4$ ops ($y_1 = y + y,\; y_2 = y \times y,\; y_3 = 1 + y_2,\; y_4 = y_1 / y_3$).
- **Amplification exponent:** Differentiating $A_{\tanh}^{(k)}(\tanh u) = \tanh(2^k u)$ yields
  $$\left|(A_{\tanh}^{(k)})'(\tanh(x / 2^k))\right| = 2^k \frac{\operatorname{sech}^2(x)}{\operatorname{sech}^2(x / 2^k)} \sim 2^k \operatorname{sech}^2(x) \implies \mathbf{\alpha_{\text{amp}} = 1}$$
  for both max absolute error and max relative error (since $\operatorname{sech}^2(x) x^q / \tanh(x)$ is bounded as $x \to 0$ and peaks at a fixed $x^* > 0$ independent of $k$).
- **Odd Padé rational cores $C_{d,m}(u) = u \cdot P_d(u^2) / Q_m(u^2)$:** Local order $q = 2(d + m) + 3$.
- **Evaluation domain & metric:** Max relative error (matching benchmark `tanh`) on $x \in (0, 2]$ and $x \in (0, 8]$, evaluated in `mpmath dps=80` across rungs $k = 2..8$ and in `float64` to verify the rounding floor.

| Core Type $(d, m)$ in $x^2$ | Local Order $q$ | Predicted $\Delta_{\text{rung}}$ [dig/rung] | Predicted $s_{\text{ray}}$ [dig/op] | Pre-Registered Pass Tolerance |
|---|---:|---:|---:|---|
| `[0/1]` in $x^2$ (`[1/2]` odd) | 5 | **`1.20412`** | **`0.30103`** | Within `±2%` across $k = 3..7$, $R^2 \ge 0.9999$ |
| `[1/1]` in $x^2$ (`[3/2]` odd) | 7 | **`1.80618`** | **`0.45154`** | Within `±2%` across $k = 3..7$, $R^2 \ge 0.9999$ |
| `[1/2]` in $x^2$ (`[3/4]` odd) | 9 | **`2.40824`** | **`0.60206`** | Within `±2%` across $k = 3..7$, $R^2 \ge 0.9999$ |

- **Additional *a priori* `float64` rounding-floor prediction for `tanh`:** Because $\alpha_{\text{amp}} = 1$ (and for large $x$, $\operatorname{sech}^2(x) \ll 1$ actually damps error near saturation while error peaks at small/moderate $x$), `float64` rounding loss past $k^*$ is at most **`0.301` digits per rung** ($\log_{10} 2$), half the degradation rate of `cos` (`0.602` digits per rung).

---

## 3. Pre-Registered Falsification Criteria
H4 is considered **confirmed *a priori*** on a family iff:
1. All 3 rational core orders fit linear slopes across $k = 3..7$ (`mpmath dps=80`) within **`±2%`** of the exact predicted $s_{\text{ray}}$ above with $R^2 \ge 0.9999$.
2. The `float64` post-floor degradation slope on `cos` (`~-0.60` dig/rung) is roughly **2× steeper** than on `tanh` (`~-0.30` dig/rung), directly confirming $\alpha_{\text{amp}}(\cos) = 2$ vs. $\alpha_{\text{amp}}(\tanh) = 1$.
3. Any deviation exceeding `±2%` will be reported transparently without altering the pre-registered formula or tolerances.
