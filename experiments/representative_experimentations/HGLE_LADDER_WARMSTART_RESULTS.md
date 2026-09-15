# Small Statevector Ladder — SDP Warm-Start vs Classical Baselines (10–20 nodes)

Warm-start HGLE QAOA on the small statevector ladder, compared **head-to-head against Daniel
Egger's classical QAOA parameter-setting baselines** (TQA, Interpolation, Fourier, Fixed-Angle,
Linear-Ramp). This is the fresh warm-start-vs-Daniel comparison — **no cold-start numbers are
carried into the headline**; the warm−cold contrast is kept as context in §D.

Full grid: `{Vanilla, HGLE, MultiFidelity, Adaptive} × {COBYLA, Trust-Region}`, depths **1/3/5**,
exact statevector (Aer, sampled), 3 instances/size, sizes 10/12/14/16/18/20 (heavy-hex: 12n only).
936 warm-start runs, seed 42, TR cap 50.

- **Warm-start runner** (separate file — `run_warmstart_hgle.py` untouched):
  `qiskit-addon-hgle/integrations/qaoa_training_pipeline/benchmark/run_warmstart_grid.py`
- **Warm-start results:** `qiskit-addon-hgle/results/utility_scaling/warmstart_grid/` —
  per-run JSON tree `<graph>/<size>n/<method>_<opt>_ws/` (p1/p3/p5 together in each leaf), plus
  `warmstart_grid_alldepths.csv` and summary JSON.
- **Comparison report** (this doc's source): produced by the **warm-start twin of the cold-start
  report generator** —
  `integrations/qaoa_training_pipeline/benchmark/generate_warmstart_benchmark_report.py`
  (+ `restructure_warmstart_for_report.py` to stage the runs). Outputs at
  `results/utility_scaling/warmstart_vs_baseline_report/`
  (`WARMSTART_COMPLETE_BENCHMARK_RESULTS.md`, summary JSON, per-graph best-of-depth + per-depth CSVs).

## Conventions (read this first)

- **AR = energy / mean expectation-value AR on both sides** — `(W/2 − ⟨H⟩)/max_cut` for warm
  start, `(energy + W/2)/max_cut` for baselines. This is the apples-to-apples number.
- **Baseline = statevector + opt (SV+opt) only.** TQA/Fixed-Angle/Linear-Ramp use `SV_opt`;
  Interpolation/Fourier use their only statevector variant `SV`. MPS/PP backends and other node
  sizes present in Daniel's tree are **excluded** (statevector matches the warm-start's exact
  evolution).
- **Matched-depth is the fair comparison** (§A) — same p on both sides. Best-of-depth (§C) is
  reported for continuity with the cold-start generator but is **not** apples-to-apples across the
  depth axis: warm start ran only p∈{1,3,5}, while Daniel's SV+opt exists at every p=1…10, so
  best-of-depth flatters the baselines. Read §A, not §C, for the verdict.
- Warm start biases the initial **state** (R_y toward the SDP/GW cut), not the angles — angles
  still start `rng.uniform(-π, π)`. It is orthogonal to Daniel's warm-*angle* initializers and
  could in principle be combined with them.

---

## (A) Matched-depth energy AR — warm-start HGLE vs classical baselines

Pooled mean energy-AR over the shared instances, per depth. **This is the comparison number.**
Bold = best warm-start (HGLE/Vanilla) and best classical baseline in that row.

### Erdős–Rényi (18 instances)

| depth | Van+COB | Van+TR | HGLE+COB | HGLE+TR | MF+COB | MF+TR | Adpt+COB | Adpt+TR | TQA+Opt | Interp | Fourier | FixedAng | LinRamp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p=1 | 85.4 | 82.8 | 92.5 | 93.0 | 92.8 | **93.1** | 92.4 | 92.9 | 78.5 | **78.6** | **78.6** | 78.3 | 76.0 |
| p=3 | 74.7 | 72.1 | 90.8 | 91.1 | 90.5 | **91.3** | 89.4 | 90.6 | 87.8 | **89.1** | 82.4 | 88.8 | 85.3 |
| p=5 | 74.6 | 72.1 | 88.7 | 89.8 | 87.8 | **92.9** | 84.7 | 89.1 | 91.8 | **93.3** | 83.0 | 93.2 | 88.5 |

**Best WS − best classical:** p=1 **+14.5** (93.1 vs 78.6) • p=3 **+2.2** (91.3 vs 89.1) •
p=5 **−0.4** (92.9 vs 93.3).

### Random-Regular (18 instances)

| depth | Van+COB | Van+TR | HGLE+COB | HGLE+TR | MF+COB | MF+TR | Adpt+COB | Adpt+TR | TQA+Opt | Interp | Fourier | FixedAng | LinRamp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p=1 | 91.8 | 92.2 | 92.3 | 92.5 | 92.5 | **92.6** | 92.2 | 92.6 | 77.6 | **78.6** | 78.4 | 78.4 | – |
| p=3 | 86.5 | 88.5 | 88.7 | **91.4** | 90.2 | 90.2 | 87.0 | 91.1 | 89.3 | 86.3 | 83.9 | **89.6** | – |
| p=5 | 86.0 | 88.3 | **91.6** | 91.2 | 91.0 | 91.3 | 89.3 | 91.3 | 92.0 | 89.3 | 82.5 | **94.2** | – |

**Best WS − best classical:** p=1 **+14.0** (92.6 vs 78.6) • p=3 **+1.7** (91.4 vs 89.6) •
p=5 **−2.6** (91.6 vs 94.2).

### Heavy-Hex (12n only, 3 instances)

| depth | Van+COB | Van+TR | HGLE+COB | HGLE+TR | MF+COB | MF+TR | Adpt+COB | Adpt+TR | TQA+Opt | Interp | Fourier | FixedAng | LinRamp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p=1 | 54.3 | 53.2 | 86.5 | 88.8 | 88.7 | 89.2 | 86.9 | **89.5** | – | – | – | – | – |
| p=3 | 54.8 | 57.5 | 85.8 | **90.1** | 90.0 | 90.1 | 87.7 | 89.5 | 79.5 | **82.6** | – | – | – |
| p=5 | 54.3 | 44.0 | 80.7 | 83.8 | 80.1 | **88.7** | 78.1 | 87.2 | 83.2 | **87.2** | – | – | – |

**Best WS − best classical:** p=1 no baseline overlap (best WS 89.5) • p=3 **+7.6** (90.1 vs 82.6) •
p=5 **+1.5** (88.7 vs 87.2).

---

## (B) Reading the results

- **⚠️ The story is depth-dependent — and honest.** At **p=1, warm-start HGLE dominates by ~+14
  pts** on both ER and RR: every HGLE variant sits ~92–93% while all five classical initializers
  are stuck near ~78%. The classical parameter-setting heuristics have almost nothing to set at a
  single layer; the SDP warm-start state already encodes a good cut.
- **The classical baselines catch up with depth.** By p=3 the gap is ~+2 pts; by p=5 Interpolation
  (ER 93.3) and Fixed-Angle (RR 94.2) edge slightly ahead. Those ≤2.6-pt differences are **inside
  the ±5-pt seed-noise floor** — a statistical tie, not a classical win.
- **Heavy-hex is the one clear standout.** On the graph where cold-start HGLE was *worst*,
  warm-start HGLE beats the (sparse) classical baselines by **+7.6 pts at p=3**.
- **The Vanilla contrast is the real signal.** Under the same warm start, **VanillaQAOA collapses**
  (ER p=3 74.7, HH p=5 44.0) while every **HGLE variant holds ~88–93%**. The biased initial state
  pulls plain QAOA's exact-energy optimizer off its optima; HGLE's compression surrogate uses the
  warm state as a genuine head start. This is the transferable finding, restated against classical
  numbers.
- **Bottom line:** at 10–20n, warm-start HGLE is **decisively ahead at p=1** and **competitive-to-
  tied at p=3/p=5** with the best classical initializers — not yet a decisive depth-3/5 win on
  ER/RR. HGLE's value proposition still rests on utility scale (50–100q); this band establishes
  that (a) HGLE benefits from a good warm start where Vanilla does not, and (b) the pipeline is
  sound.

---

## (C) Best-of-depth summary (continuity only — NOT apples-to-apples)

Reproduces the cold-start generator's best-of-depth convention on the fresh warm-start data
(max AR across each method's available depths, then mean). **Caution:** warm start has only
p∈{1,3,5}; Daniel's SV+opt has every p=1…10, so best-of-depth takes the baselines' max over 10
depths vs warm start's max over 3 and thus **flatters the classical side**. Use §A for the verdict.

| Method | ER | RR | HH |
|---|---|---|---|
| VanillaQAOA (COBYLA) | 86.3 | 92.1 | 56.9 |
| VanillaQAOA (TrustRegion) | 83.6 | 92.7 | 57.5 |
| HGLE (COBYLA) | 93.0 | 93.7 | 90.3 |
| HGLE (TrustRegion) | 93.3 | 93.4 | 90.6 |
| MultiFidelityHGLE (COBYLA) | 93.1 | 93.4 | 91.4 |
| MultiFidelityHGLE (TrustRegion) | 93.3 | 93.2 | 90.5 |
| AdaptiveHGLE (COBYLA) | 92.8 | 92.9 | 90.3 |
| AdaptiveHGLE (TrustRegion) | 93.1 | 93.3 | 89.9 |
| TQA+Opt | 95.8 | 96.0¹ | 87.4 |
| Interpolation | 96.7 | 93.6 | 92.4 |
| Fourier | 85.7 | 88.0 | 75.3 |
| Fixed Angle | 93.9 | 94.9 | – |
| Linear Ramp | 95.4 | 95.1 | 90.5 |

¹ RR TQA+Opt best-of-depth pools only 7/18 instances (see coverage). The warm-start `[best_ar]`
reference columns (best single sampled bitstring, ~99–100%) live in the full report, not here —
they are optimistic and must **never** be read against Daniel.

---

## (D) Context — how much the SDP warm start moved HGLE (warm − cold)

Kept for continuity with the cold-start ladder (`HGLE_LADDER_SMALL_RESULTS.md`). Depth-3,
all-graphs/sizes aggregate warm−cold delta by method family (n=26 cells each):

| family | mean Δ | reads as |
|---|---|---|
| **MultiFidelity HGLE** | **+16.2** | consistent large gain — 26/26 cells positive |
| **Adaptive HGLE** | **+7.6** | gains on ER/HH, mixed on RR |
| **Vanilla QAOA** | **−7.5** | warm start *hurts* plain QAOA |

Warm start **flips the cold-start headline**: cold-start Vanilla beat every HGLE variant on ER/RR;
with the SDP warm start, MultiFidelity/Adaptive HGLE lead and Vanilla is the worst family. It also
**tamed the cold-start TR wedges** — at TR cap 50 every 18n/20n combo cleared in seconds.

**Depth trend (all-graphs pooled matched-depth energy-AR):**

| family | p=1 | p=3 | p=5 |
|---|---|---|---|
| Vanilla | 85.4 | 78.6 | 77.8 |
| **MultiFidelity** | **92.5** | **90.5** | **90.3** |
| Adaptive | 92.2 | 89.5 | 88.1 |

The MF-over-Vanilla advantage grows then saturates (+7.1 → +11.9 → +12.4 pts), driven by **Vanilla
collapsing**, not MF improving (MF is depth-flat ~90–92%). **p=1 warm-start MF already captures the
full effect** — the cheapest config to carry (alongside p=3) to the utility-scale sweep.

---

## Coverage (SV+opt baseline selection)

Shared instances a baseline method was found for (pooled across depths). Gaps are genuine data
absences in Daniel's SV+opt set, never silently dropped.

| baseline | ER | RR | HH |
|---|---|---|---|
| TQA+Opt | 18/18 | **7/18** | 3/3 |
| Interpolation | 18/18 | 18/18 | 3/3 |
| Fourier | 18/18 | 18/18 | 3/3 |
| Fixed Angle | 14/18 | 18/18 | **0/3** |
| Linear Ramp | 18/18 | 18/18 | 3/3 |

- **RR TQA+Opt is sparse** (7/18) — its best-of-depth mean in §C is not directly comparable.
- **Heavy-hex has no Fixed-Angle SV+opt**, and no baseline at all at p=1.
- Per-depth coverage is finer-grained still (some ER Fixed-Angle/Linear-Ramp cells thin at p=5) —
  the full per-depth counts are in `WARMSTART_COMPLETE_BENCHMARK_RESULTS.md`.

## Caveats

- **Single seed (42), 3 instances/size, statevector-sampled** (Aer shot noise ~±5 pts). Differences
  <~5 pts at 10–20n are not meaningful; the p=1 +14 signal and the Vanilla collapse are well above it.
- **Heavy-hex is 12n only** — directional.
- **Matched-depth energy AR (§A) is the comparable number.** Best-of-depth (§C) flatters the
  baselines via the 10-vs-3 depth mismatch; `[best_ar]` is optimistic and not comparable to Daniel.

## Next steps

1. Optionally rerun Daniel's SV+opt at RR-TQA and HH Fixed-Angle to close the coverage gaps in §A/§C.
2. Widen to seed 43 + more instances for error bars on the MF/Adaptive gains.
3. Carry **warm-start MultiFidelity** (p=1, alongside p=3) into the 22→100n MPS rungs
   (GPU-decision-blocked) — the method that most benefits from warm start.

*Companions: `HGLE_LADDER_SMALL_RESULTS.md` (cold-start ladder + two-AR-conventions note),
`HGLE_UTILITY_SCALING_PLAN.md` (full plan). Comparison regenerated 2026-08-17 via
`generate_warmstart_benchmark_report.py`; an independent cross-check
(`compare_warmstart_vs_baselines.py`) reproduces the same matched-depth numbers.*
