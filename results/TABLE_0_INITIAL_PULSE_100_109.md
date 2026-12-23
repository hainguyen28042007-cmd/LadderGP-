# Table 0 — Initial Algorithm Results (`PULSE` Horner, `Legacy`, `FlatGP`, `AOS` on `seeds 100..109`)

> **Role in Study (Historical / Diagnostic Baseline):** These are the initial evaluation results of the original **PULSE (Horner seeding, fixed `(A, k)` per branch)** algorithm prior to the `PULSE-Ray` (`7422ec0`) upgrade. Because diagnosing the bimodal `84.59` `LadderGP-AOS (full)` runs on `exp2_wide` (`seeds 100..109`) revealed the ray-structure insight that motivated `PULSE-Ray`, **`seeds 100..109` are treated as historical/diagnostic only**. All final confirmation claims for `PULSE-Ray` are evaluated on the untouched, pre-registered seed set **`200..209`** (see [`TABLE_1_MAIN_9TARGETS_F64_200_209.md`](TABLE_1_MAIN_9TARGETS_F64_200_209.md)).

Full original statistical tables and pole audit remain preserved in [`SUMMARY_SEARCH_TECHNIQUES_300s.md`](SUMMARY_SEARCH_TECHNIQUES_300s.md) and [`AUDIT_POLES_PULSE.md`](AUDIT_POLES_PULSE.md).

## Initial 9-Target Medians (IQR) — `300s × 8` CPU, `seeds 100..109`, `N = 10`

| Target | Window | `legacy` (LadderGP v1) | `flat` (old FlatGP) | `full` (LadderGP-AOS) | `pulse` (Initial Horner) | `screen_only` (Horner) | Progression to `PULSE-Ray` (`200..209` Raw / Cert) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `exp2` | 7..16 | 101.71 (98.11–104.86) | 98.03 (95.02–100.57) | 102.44 (94.75–109.49) | **115.81** (114.77–121.95) | 103.49 | 132.31 / **129.14** |
| `cos` | 7..16 | 92.00 (88.97–99.66) | 98.90 (95.22–104.53) | 95.73 (91.69–97.66) | **111.15** (109.00–112.12) | 100.31 | 118.45 / **111.79** |
| `erf` | 5..16 | 57.72 (56.61–61.92) | 58.17 (57.35–60.48) | 66.20 (61.64–68.03) | **68.12** (66.29–68.80) | 57.51 | 77.75 / **77.75** |
| `tanh` | 7..16 | 69.26 (64.44–71.83) | 86.05 (75.10–102.42) | 74.94 (67.99–82.51) | **115.76** (114.69–116.19) | 109.28 | 129.15 / **129.15** |
| `log1p` | 7..16 | 67.93 (67.21–69.50) | 72.28 (68.98–78.44) | 64.13 (61.47–69.19) | **74.78** (74.31–76.95) | 48.78 | 74.25 / **74.25** |
| `bessel` | 6..16 | 78.85 (67.05–82.19) | 102.66 (102.03–112.44) | 79.82 (72.94–89.66) | **116.11** (113.70–117.71) | 26.90 | 100.56 (Raw, bimodal) |
| `airy` | 10..20 | 16.52 (15.90–18.69) | 22.17 (17.83–23.77) | 16.68 (16.36–17.56) | **27.08** (25.30–28.46) | 15.38 | 26.40 (Raw) |
| `exp2_wide` | 7..16 | 59.03 (53.79–78.29) | 52.26 (51.25–53.90) | **84.59** (58.29–84.62) | 74.55 (71.72–81.32) | 63.12 | 91.68 / **90.53** |
| `cos_wide` | 7..16 | 65.63 (62.92–68.35) | 73.71 (70.65–75.21) | 68.38 (66.78–70.77) | **81.77** (81.18–83.03) | 65.40 | 92.91 / **92.31** |

### Key Diagnostic Lessons from Initial `100..109` Results
1. **Why `PULSE-Ray` was created:** On `exp2_wide`, 2/10 bimodal `AOS (full)` runs reached `~84.7` HV via a single 5-op core + free squaring ray `k = 1..K`, whereas initial `PULSE` locked `(A, k)` per branch (`74.55`). Re-running `AOS` showed wall-clock instability (median `60.90` on rerun vs `84.59` initially).
2. **Baseline fairness lesson:** Old `flat` (`FlatGP`) used an unoptimized Lawson configuration compared to `PULSE`; in the `200..209` confirmation study, `flat` is replaced by **`flat_clean`** (identical code path and Lazy Lawson policy as `PULSE-Ray`, with screening and CF seeds disabled).
3. **Trade-off of CF vs Horner on `bessel`:** Initial Horner `pulse` reached `116.11` on `bessel`, whereas pure rational CF seeding in `PULSE-Ray` (`100.56`) suffers bimodality (`65–71` vs `105–123`) because `cf_core` omits $\sqrt{x}R(x^2)$.
