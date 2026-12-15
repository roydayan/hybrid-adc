# Behavioural model of the hybrid ADC

A coarse stage picks a bucket, then that bucket's SAR digitizes the sample within
its own range. The code is in `src/hybrid_adc/adcmodel/`:

| File | Role |
|---|---|
| `config.py` | Parameters (all *assumed*) and `derive()`, which computes the *derived* design. Standard library only |
| `model.py` | Vectorised NumPy model, `adc(v, cfg, rng) -> (code, value)`, built from replaceable blocks |
| `theory.py` | Closed-form error budget, ENOB, DNL/INL, wrong-bucket rate, clipping, energy/area/latency. Standard library only |
| `selfcheck.py` | Monte Carlo of `model.py` compared with `theory.py`, adding one non-ideality at a time |

```python
import numpy as np
from hybrid_adc.adcmodel import ADCModelConfig, Effects
from hybrid_adc.adcmodel.model import adc

cfg = ADCModelConfig(edges=[0.0, 0.05, 1.0], bits=[6, 8])    # any layout, by config only
code, value = adc(np.random.uniform(0, 1, 10**6), cfg, np.random.default_rng(0))
ideal = ADCModelConfig(effects=Effects.ideal())               # every non-ideality off
```

```
python -m hybrid_adc.adcmodel.selfcheck --params     # derived design, cost, then all checks
```

Units are SI. Symbols: K buckets with edges e_0 < … < e_K. Bucket k has N_k bits and
M_k = 2^N_k codes. Its SAR range is [lo_k, hi_k], with LSB_k = (hi_k − lo_k)/M_k and
V_ref,k = M_k·LSB_k. C_u is the unit capacitor. Z is a standard normal variable,
Φ and φ are its CDF and PDF, and (x)_+ = max(x, 0).

## 1. Architecture

```
 v ──► sample ──► coarse: K−1 comparisons with t_j ──► bucket k
                          │
                          └► SAR_k: N_k comparisons on [lo_k, hi_k] ──► sar code c ──► reconstruct ──► (code, value)
```

- **Sampling.** Every SAR's capacitor DAC (CDAC) samples the input (bottom-plate
  sampling), because the bucket is not known yet. The coarse comparators sample it on
  their own capacitor C_s.
- **Coarse stage.** `flash` uses K−1 comparators in one step; the bucket is the number of
  comparators that output 1, which tolerates bubbles. `sar` uses one comparator for a binary
  search over the thresholds, ⌈log2 K⌉ steps, all sharing one offset. The thresholds come
  from a reference with `coarse.bits` of resolution over [e_0, e_K].
- **SAR k.** A binary-weighted CDAC: C_i = 2^i·C_u for i < N_k, plus one dummy C_u, so
  C_arr = M_k·C_u. An **offset capacitor** C_off = |n_off|·C_u moves the range start to lo_k.
  It switches 0 → V_ref at the start of the conversion (n_off > 0), or V_ref → 0 (n_off < 0).
  A differential CDAC starts at mid-scale, so a range symmetric about zero needs no offset
  capacitor.
- **Reconstruction.** value = lo_k + (c + ½)·LSB_k. The global code is Σ_{j<k} M_j + c.
- **Overlap.** Each SAR range reaches past its bucket edges by m_j at internal edge j, so a
  slightly wrong coarse decision is still converted correctly. Without overlap, a wrong
  decision clips the sample.

## 2. Blocks: ideal transfer, then each non-ideality

Each non-ideality has a switch in `cfg.effects`. The model draws an `Instance` (one chip's
static errors), then runs `coarse_decide → sar_convert → reconstruct`. Any block can be
replaced: `convert(v, cfg, rng, coarse=ideal_coarse)`.

### 2.1 Coarse decision

| | Equation |
|---|---|
| Ideal | k = #{j : v > e_j} |
| Threshold quantization | t_j = e_0 + round((e_j − e_0)/LSB_c)·LSB_c, LSB_c = (e_K − e_0)/2^B_c; μ_j = t_j − e_j |
| Offset (static, per comparator; shared in `sar` mode) | os_j ~ N(0, σ_os,c²), σ_os,c = A_VT/√(WL) |
| Noise (fresh each decision) | n ~ N(0, σ_n,c²), σ_n,c² = n_d·kT/C_s + σ_cmp,c² |
| Decision | output 1 if v + n > t_j + os_j. The threshold is effectively e_j + Δ_j, with Δ_j ~ N(μ_j, σ_dec²) and σ_dec² = σ_os,c² + σ_n,c² |
| Wrong bucket at distance u above or below e_j | P_above(u) = Φ((μ_j − u)/σ_dec), P_below(u) = Φ((−μ_j − u)/σ_dec) |
| Overlap (derived default) | m_j = \|μ_j\| + z·σ_dec, with z = `overlap_sigmas` |

A wrong decision is harmless while the other SAR's range still covers v: up to
hi_{j−1} − e_j above the edge, and e_j − lo_j below it.

### 2.2 SAR conversion (bucket k)

| | Equation |
|---|---|
| Range on the LSB grid | lo = n_lo·LSB. If lo/LSB is not an integer: LSB = (hi−lo)/(M−1), n_lo = ⌊lo/LSB⌋ (costs ≤ 1 LSB of span) |
| Offset capacitor | n_off = n_lo − origin, origin = −M/2 (differential) or 0 |
| Ideal decision, bit i | v > (origin + n_off + S + 2^i)·LSB, where S is the sum of the bits kept so far. This gives c = clip(⌊(v − lo)/LSB⌋, 0, M−1) |
| Behavioural decision | v + n_kTC + os + n_cmp,i > V_ref(1+ε)·(origin + s·C_off + Σ_kept C + C_i)/C_arr, using the realised capacitors |
| kT/C (sampled once) | σ_kTC² = n_d·kT·C_Σ/C_arr², with C_Σ = C_arr + C_off + C_p |
| Comparator noise (fresh each decision) | σ_cmp = √(2kTγ·V_ov/(C_L·V_trip)), input-referred ×C_Σ/C_arr |
| Comparator offset (static) | σ_os = A_VT/√(WL), input-referred ×C_Σ/C_arr |
| Capacitor mismatch | C_i = 2^i·C_u·(1 + δ_i), σ(δ_i) = σ_u/√(2^i), σ_u = σ_ref·√(C_ref/C_u). The dummy and C_off follow the same rule |
| Gain error | reference V_ref(1+ε), ε ~ N(0, σ_ref²). It scales every threshold, offset included |
| Parasitic C_p | causes no gain error with bottom-plate sampling (input and DAC are attenuated alike). It only raises the input-referred comparator noise and offset |
| Clipping | the binary search saturates at c = 0 or M−1, so v outside [lo, hi] maps to an end code |

### 2.3 Reconstruction

value = lo_k + (c + ½)·LSB_k, using nominal digital values. No calibration is modelled
yet; with calibration, the static offset and gain terms of §3 would shrink.

## 3. Closed-form estimates (`theory.py`)

All estimates are ensemble averages: over noise and over chip instances, for input
uniform over bucket k's region [e_k, e_{k+1}] of width W_k.

**Transition spread.** Transition c (between codes c−1 and c) sits at
T_c = lo + c·LSB + δ_c, with

  Var δ_c = σ_u²·LSB²·[c + |n_off| + (n_lo² − c²)/M] + σ_os² + σ_ref²·T_c²

The mismatch term comes from Cov(δ_a, δ_b) = σ_u²·LSB²·[(a AND b) − ab/M], since the
threshold is a ratio to the realised C_arr. Without an offset capacitor it reduces to
σ_u²·c(1 − c/M), largest at mid-scale.

**Error power and ENOB per bucket.**

  P_k = P_q + σ_kTC² + σ_cmp² + (LSB/W_k)·Σ_{T_c ∈ region} Var δ_c + P_edge,k
  ENOB_k = N_k − ½·log2(P_k / (LSB_k²/12))

- P_q is the exact quantization MSE over the region (≈ LSB²/12, including partial cells).
- The static term holds for uniform input: shifting transition c by δ adds δ² per cell
  boundary, summed exactly.
- Comparator noise is treated as input noise. A decision flipped by noise moves the output
  to the neighbouring cell of that boundary, as input noise would.
- P_edge,k comes from wrong coarse decisions at the region's edges. Let d = μ − m for the
  side (μ_j above an edge, −μ_j below it) and M_p = E[(d + σ_dec·Z)_+^p]. Then

  W_k·P_edge = M_3/3 + LSB'·M_2/2 + (LSB'²/4 − LSB²/12)·M_1 + (LSB'² − LSB²)/12·(E[(μ + σ_dec·Z)_+] − M_1)

  where LSB' is the other SAR's LSB. The first three terms are the clipped samples, whose
  error is (u − m) + LSB'/2. The last term is the covered samples, which receive the other
  SAR's quantization.

The partial moments are E[(a − Z)_+^p]:

| p | E[(a − Z)_+^p] |
|---|---|
| 0 | Φ(a) |
| 1 | aΦ(a) + φ(a) |
| 2 | (a²+1)Φ(a) + aφ(a) |
| 3 | (a³+3a)Φ(a) + (a²+2)φ(a) |

**DNL/INL** (mismatch only, normalized as a histogram test does). Both are linear
combinations of δ, and their variance follows from the covariance above:

- DNL_c = δ_{c+1} − δ_c − (δ_{M−1} − δ_1)/(M−2)
- INL_c = δ_c − δ_1 − (c−1)/(M−2)·(δ_{M−1} − δ_1)

The worst case is at the MSB transition: σ_DNL ≈ σ_u·√(M−1) and σ_INL ≈ σ_u·√M/2 (in LSB).

**Wrong-bucket probability.** For input uniform over [e_0, e_K]:

  P_wrong = Σ_j (E[(μ_j + σ_dec·Z)_+] + E[(−μ_j + σ_dec·Z)_+]) / (e_K − e_0)

With μ = 0 this is 2·σ_dec·√(2/π) per edge, divided by the width. "Uncovered" errors use
d = ±μ_j − m (on the side's covered distance) in place of ±μ_j.

**Clipping.** For Gaussian input N(0, s²), the error from outside [lo_0, hi_{K−1}] is, per
side, M_2 + LSB·M_1 + LSB²/4·M_0, with M_p = E[(X − hi)_+^p].

## 4. Cost per conversion

| | Model |
|---|---|
| DAC energy, bucket k | E = n_d·V_ref²·C_u·E[Σ_j q_j]. Step j draws q_j = C_new,j − C_on,j·(D_j − D_{j−1})/C_Σ (in C_u, per V_ref): C_new,j is the capacitance switched to V_ref, C_on,j all capacitance on V_ref afterwards, D_j the signed DAC capacitance. With equiprobable independent bits, E[q_j] = C_t − (E[X](C_t − C_p/2) + C_p·C_t/2)/C_Σ for j ≥ 2, with C_t = 2^(N−j), C_p = 2^(N−j+1) and X = P + A + C_t (P = on-reference offset capacitance, E[A] = half the MSBs already decided). A negative C_off adds C_off·V_ref² for its precharge. Without C_off and C_p it equals Σ_i 2^(N+1−2i)(2^i−1)·C_u·V_ref², the known conventional-switching result for a differential array |
| Comparator | E_cmp = k_E·C_L·V_DD² per decision. Coarse: (K−1) decisions (flash) or ⌈log2 K⌉ (sar) |
| SAR logic | E_logic per cycle |
| Sampling | E_s = C_in·V_DD·max\|v\|, with C_in = n_d·(Σ_k C_arr,k + n_c·C_s). This is a bound |
| Total | E = E_s + E_coarse + Σ_k p_k·(E_DAC,k + N_k·(E_cmp + E_logic)), where p_k is the probability of landing in bucket k |
| Area | A = n_d·Σ_k(M_k + \|n_off,k\|)·C_u/ρ_C·α + coarse caps + (K + n_c)·A_cmp + Σ N_k·A_bit |
| Latency | t = t_s + t_coarse + N_k·(t_cmp,k + t_DAC,k + t_logic): t_s = R_in·C_in/n_d·ln(2W/LSB_min); t_cmp = C_L·V_trip/I_D + τ_L·ln(V_DD/(G·LSB/2)) with G = 2V_trip/V_ov; t_DAC = R_sw·C_Σ·ln 2^(N+1) |

The DAC closed form was checked exactly against an enumeration of all codes, including
offset capacitors and parasitics, and against the published formula.

## 5. Assumptions

Every input that is not derived, and every modelling simplification:

| # | Assumption | Value | Why |
|---|---|---|---|
| 1 | Process | generic 28 nm-class CMOS, V_DD = 0.9 V, T = 300 K | typical for compute-in-memory macros; T is a parameter |
| 2 | Threshold-voltage matching | A_VT = 2 mV·µm (for ΔV_T of a pair) | typical of 28 nm bulk (about 1.5–2.5 mV·µm) |
| 3 | Unit-capacitor matching | σ(ΔC/C) = 0.6 % for one 1 fF MOM capacitor, scaling as 1/√C | order of published small MOM-capacitor data (about 0.5–1 % at 1 fF) |
| 4 | Unit capacitor | C_u = 1 fF | near the matching and routing floor. kT/C is not limiting at 6 bits |
| 5 | Capacitor density, layout overhead | 2 fF/µm², ×2 | MOM in several metal layers; overhead for routing, dummies and shielding |
| 6 | Top-plate parasitic | C_p = 0.1·C_arr | routing plus comparator input capacitance |
| 7 | SAR comparator | StrongARM: C_L = 10 fF, V_ov = 0.1 V, V_trip = 0.35 V, γ = 1, W·L = 1 µm², I_D = 50 µA, τ_L = 10 ps, k_E = 4, 25 µm² | a moderately sized dynamic comparator. k_E counts the four nodes it resets |
| 8 | Coarse comparator | same, but C_L = 5 fF, W·L = 0.25 µm², 15 µm² | smaller, since the overlap absorbs its errors |
| 9 | Coarse sampling capacitor | C_s = 20 fF per comparator | keeps its kT/C below its offset |
| 10 | Threshold reference resolution | B_c = 5 bits over [e_0, e_K] | a resistor ladder or small CDAC; the default edges land on it exactly |
| 11 | Reference (gain) error | σ_ref = 0.2 % per SAR | an untrimmed reference buffer or ladder |
| 12 | Overlap | m_j = \|μ_j\| + 4·σ_dec | wrong-and-clipped probability ~10⁻⁸ per sample |
| 13 | Switch and driver resistance | R_sw = 500 Ω, R_in = 1 kΩ | settling estimates only |
| 14 | SAR logic | 30 ps, 15 fJ per cycle; 12 µm² per bit | a few flip-flops per bit in 28 nm |
| 15 | Single-ended-equivalent signal | `differential = True` doubles kT/C power, CDAC area and DAC energy, and starts the CDAC at mid-scale. Mismatch is modelled as one array | a full two-array model would change the mismatch only by a constant factor |
| 16 | Every SAR samples the input; only the chosen one converts | | the bucket is unknown at sampling time. Area and sampling energy pay for all K arrays |
| 17 | Noise sources | top-plate kT/C sampled once; comparator integration-phase noise fresh per decision; coarse noise independent of SAR noise | standard dominant sources. Reset noise, switch noise in the DAC, and reference noise are neglected |
| 18 | Comparator noise acts like input noise | | §3; checked by the Monte Carlo |
| 19 | Ideal settling, no kickback, no metastability, no reference droop | | the latency model sizes the time budget for full settling |
| 20 | Conventional switching, no redundancy inside each SAR | | simplest; redundancy and monotonic switching are later options |
| 21 | Ideal reference efficiency | E_ref = V_ref·Q | a reference buffer would add a factor of about V_DD/V_ref |
| 22 | Sampling energy is a bound | C_in·V_DD·max\|v\| | depends on the input driver |
| 23 | No calibration | | the offset and gain terms show what calibration would remove |

## 6. Derived design for the default configuration

These are the defaults: edges ±62.5 mV and ±0.5 V, 6 bits per bucket, differential.
`python -m hybrid_adc.adcmodel.selfcheck --params` prints this table.

| Quantity | Value | Formula |
|---|---|---|
| SAR comparator noise / offset (at comparator) | 0.49 mV / 2.0 mV | √(2kTγV_ov/(C_L V_trip)) ; A_VT/√(WL) |
| Coarse σ_n,c / σ_os,c | 0.94 mV / 4.0 mV | √(n_d kT/C_s + σ_cmp,c²) ; A_VT/√(WL) |
| Covered distance at each edge | 16.4 mV / 19.3 mV | e_j − lo_j ; hi_{j−1} − e_j |
| σ_u | 0.006 | σ_ref·√(C_ref/C_u) |
| Bucket 0 / 2: range, LSB | ∓[43.2, 504.4] mV, 7.21 mV | sar_grid |
| Bucket 0 / 2: n_off, C_Σ | ∓38 C_u, 108 fF | n_lo − origin ; C_arr + C_off + C_p |
| Bucket 0 / 2: σ_kTC, σ_cmp, σ_os (input-referred) | 0.47, 0.82, 3.39 mV | §2.2 |
| Bucket 1: range, LSB | [−78.9, 78.9] mV, 2.47 mV | sar_grid |
| Bucket 1: n_off, C_Σ | 0, 70.4 fF | |
| Bucket 1: σ_kTC, σ_cmp, σ_os (input-referred) | 0.38, 0.54, 2.20 mV | §2.2 |

ENOB per bucket (theory) as each non-ideality is added:

| Level | Bucket 0 | Bucket 1 (fine) | Bucket 2 |
|---|---|---|---|
| L0 ideal: quantization and clipping | 6.00 | 6.00 | 6.00 |
| L1 + kT/C and comparator noise | 5.86 | 5.56 | 5.86 |
| L2 + capacitor mismatch | 5.83 | 5.55 | 5.85 |
| L3 + comparator offset and gain error | 5.00 | 4.24 | 5.00 |
| L4 + coarse noise and offset | 5.00 | 4.23 | 5.00 |
| L4 with no overlap | 4.95 | 3.87 | 4.94 |

Findings from these numbers:

- In the fine bucket, the uncalibrated SAR comparator offset (2.2 mV, 0.9 LSB) dominates.
  Offset calibration would bring the fine bucket from 4.23 to 5.47 bits. A larger input pair
  would also help: offset ∝ 1/√(WL).
- With 4σ overlap, coarse errors cost almost nothing: P(wrong bucket) = 0.66 %, but
  P(wrong and clipped) ≈ 6·10⁻⁸. Without overlap, 0.5 % of samples are clipped. The overlap
  widens the fine SAR's LSB from 1.95 to 2.47 mV. Because ENOB is relative to each SAR's own
  LSB, compare RMS errors instead:

  | Fine bucket, RMS error | Overlap 4σ | No overlap |
  |---|---|---|
  | Uncalibrated (L4) | 2.43 mV | 2.47 mV |
  | Comparator offset calibrated (L4 without `comparator_offset`) | 1.03 mV | 1.16 mV |

  So the overlap is the better trade, and clearly so once the offset is calibrated.
- Cost per conversion, for uniform input over ±0.5 V: about 0.55 pJ (sampling bound 0.21,
  coarse 0.03, SAR 0.31, mostly comparator and logic energy; the DAC itself takes a few fJ),
  about 940 µm², and a latency of 4.0 ns worst case (sampling 1.55 ns).

## 7. Self-check

`selfcheck.py` runs levels L0–L4, adding one non-ideality at a time. At each level it
measures over 400 instances × 5000 samples per bucket and compares with the closed form:

- ENOB per bucket, at every level.
- Clipping MSE and DAC energy at L0.
- σ of DNL and INL at the MSB transition, by histogram test, at L2.
- P(wrong bucket) and P(wrong and clipped), at L4, with and without overlap.

The tolerance is 3 standard errors of the Monte Carlo estimate plus a small allowance:
0.05 bit for ENOB, 5 % for the spread and rate estimates, 1 % for energy and clipping.

**Status.** The NumPy self-check and `tests/test_adcmodel.py` have not been run yet:
NumPy was not installed where the code was written. The closed forms were checked in pure
Python instead:

- DAC energy against an enumeration of all codes (exact) and the published formula.
- Transition variance, σ_DNL and σ_INL against 20 000 random capacitor draws (within 2 %).
- ENOB at every level and the wrong-bucket rates against a scalar port of `model.py`
  (150 instances × 1500 samples):

| Level | Bucket 0 (theory / MC) | Bucket 1 | Bucket 2 |
|---|---|---|---|
| L0 | 5.997 / 5.998 | 5.996 / 5.995 | 5.997 / 5.999 |
| L1 | 5.861 / 5.862 | 5.556 / 5.555 | 5.861 / 5.859 |
| L2 | 5.830 / 5.823 | 5.551 / 5.551 | 5.849 / 5.846 |
| L3 | 4.997 / 5.059 ± 0.05 | 4.239 / 4.221 ± 0.07 | 5.002 / 5.032 ± 0.06 |
| L4 | 4.997 / 4.953 ± 0.06 | 4.227 / 4.371 ± 0.05 | 5.003 / 4.971 ± 0.05 |
| L4, no overlap | 4.947 / 4.890 ± 0.06 | 3.867 / 3.903 ± 0.07 | 4.943 / 5.028 ± 0.05 |

At L4, P(wrong) was 6.56·10⁻³ (theory) against 6.47·10⁻³ (MC). Without overlap, P(wrong and
clipped) was 5.00·10⁻³ against 5.18·10⁻³.

## 8. Not modelled yet

These are candidates for later steps, one at a time:

- Digital offset and gain calibration per bucket.
- Sharing one CDAC across buckets (the threshold capacitor reused as the offset).
- Redundant SAR steps.
- Monotonic switching.
- Reference-buffer noise and droop.
- Using this model as the `HybridADC` in `src/hybrid_adc/adc.py`, so that network accuracy
  sees these errors.
