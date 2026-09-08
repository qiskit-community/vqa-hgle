# Small Statevector Ladder — Results (10–20 nodes)

Produces the **four HGLE combos plus a VanillaQAOA floor** on the same instances:
`{Vanilla, Adaptive, MultiFidelity} × {COBYLA, Trust-Region}`, depth 3, exact statevector,
3 instances per size, sizes 10/12/14/16/18/20. Vanilla folded in 2026-08-11.

- Run: `run_size_ladder.sh` (RUNGS="10 12 14 16 18 20", statevector, PER_SIZE=3, SHOTS=4096)
  — HGLE combos 2026-08-06; vanilla floor added 2026-08-11 (`MODES=vanilla`, TR `--max_iter 30`).
- Results (originals, seed 42): `qiskit-addon-hgle/results/utility_scaling/ladder/<graph>/<size>n/<mode>_<opt>_sv/`
- Revalidation (seed 43, TR cap 10): `results/utility_scaling/ladder_revalidate/...` — see §(A′).
- Baseline-comparison report: `results/utility_scaling/ladder_report/COMPLETE_BENCHMARK_RESULTS.md`
  (+ `COMPLETE_BENCHMARK_SUMMARY.json`, per-graph `*_all_methods_comparison.csv`) — regenerated
  with vanilla rows via `generate_benchmark_report.py`. Revalidation report under
  `results/utility_scaling/ladder_revalidate_report/`.
- Dates: HGLE combos 2026-08-06; VanillaQAOA floor 2026-08-11; independent revalidation 2026-08-13.

## Two AR conventions — and which one to compare against Daniel (IMPORTANT)

There are **two different AR metrics** in play, and they give very different numbers on
the *same* result files. Reconciled 2026-08-06:

- **Best-of-samples (`best_ar`)** — `compute_ar_from_results.compute_ar_from_result_file`
  reloads params → rebuilds the circuit → **samples bitstrings** → takes the **single best**
  bitstring's cut / max_cut. This is optimistic (it's the best draw out of 4096).
- **Expectation-value (energy-based)** — `(W/2 − energy)/max_cut`, i.e. the AR of the
  *whole output distribution's mean*. This equals the **mean** sampled AR.

On one ER-10 MF+COBYLA file: `best_ar = 100.0%`, `mean_ar = 67.7%`, energy-based = 70.7%.
The mean-sample and energy-based numbers agree; best-of-samples is a different (higher) metric.

**Daniel's baselines store an `energy` expectation value** (`/0/energy`, no sampled
bitstrings) and are scored `(energy + W/2)/max_cut` — i.e. **expectation-value**. So the
apples-to-apples comparison against TQA / Interp / Linear-Ramp / Fourier is the
**energy-based** number, produced by `generate_benchmark_report.py`. The best-of-samples
table below is kept for reference but **must not** be compared to Daniel's baselines — it
measures a more favorable quantity the baselines don't use.

### (A) Energy-based mean AR — the number to compare against Daniel

Includes the **VanillaQAOA floor** (plain QAOA, no HGLE surrogate) added 2026-08-11.
**Per node size**, 3 instances each, depth p=3, exact statevector. TR capped at 30 iters
after an uncapped run wedged for 97 min on one RR-18n instance. All values are % AR.

> **Note on scope:** these are the *only* sizes with HGLE/vanilla results — **10–20n for
> ER/RR, 12n for heavy-hex**. There are **no results at 22–100n yet**; those are the pending
> MPS rungs (GPU-decision-blocked). "All graph sizes" in Daniel's benchmark goes to 100n
> (ER/RR) and 144n (heavy-hex) — filling those rows *is* the utility-scaling sweep still to run.

**Erdos-Renyi** — best classical here: Linear-Ramp ~96–98%.

| n | Van+COB | Van+TR | MF+COB | MF+TR | Adpt+COB | Adpt+TR | TQA | Interp | LinRamp | Fourier | FixedAng |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 86.3 | **96.8** | 80.3 | 81.6 | 78.5 | 84.6 | 97.2 | 97.8 | 98.4 | 92.0 | 97.6 |
| 12 | 77.2 | **88.5** | 63.3 | 76.5 | 68.8 | 87.0 | 96.9 | 97.5 | 97.9 | 84.7 | 96.2 |
| 14 | 79.0 | **86.9** | 67.8 | 77.2 | 77.5 | 78.5 | 96.8 | 97.5 | 97.7 | 86.0 | 97.2 |
| 16 | 74.4 | **79.2** | 61.4 | 70.8 | 73.9 | 73.6 | 95.3 | 95.9 | 96.1 | 83.5 | 95.6 |
| 18 | 74.3 | 77.1 | 64.7 | 63.6 | 66.0 | **75.4** | 94.6 | 95.6 | 95.7 | 84.4 | 91.2 |
| 20 | 71.1 | **93.8** | 63.8 | 64.2 | 64.2 | 80.0 | 94.3 | 95.8 | 95.3 | 83.6 | 89.9 |

**Random-Regular** — best classical here: Linear-Ramp ~95–98%.

| n | Van+COB | Van+TR | MF+COB | MF+TR | Adpt+COB | Adpt+TR | TQA | Interp | LinRamp | Fourier | FixedAng |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 94.1 | **98.4** | 76.3 | 80.8 | 97.3 | 94.8 | 96.7 | 98.6 | 97.7 | 93.5 | 96.2 |
| 12 | **91.9** | 91.7 | 67.7 | 85.4 | 89.5 | 90.1 | 95.2 | 92.6 | 96.1 | 85.9 | 95.3 |
| 14 | **92.5** | 92.2 | 84.1 | 79.3 | 89.9 | 89.2 | 93.9 | 91.6 | 94.8 | 87.1 | 93.9 |
| 16 | 93.6 | **94.3** | 80.5 | 91.6 | 91.9 | 91.3 | 94.2 | 91.5 | 95.1 | 86.6 | 94.2 |
| 18 | **94.0** | 93.2 | 78.2 | 90.4 | 92.2 | 91.7 | 94.9 | 92.3 | 95.7 | 87.5 | 95.1 |
| 20 | 88.6 | **89.7** | 74.5 | 80.0 | 87.0 | 88.9 | 94.1 | 94.8 | 95.4 | 87.1 | 94.7 |

**Heavy-Hex** — only 12n exists in this band (best classical: Interp 92.4%).

| n | Van+COB | Van+TR | MF+COB | MF+TR | Adpt+COB | Adpt+TR | TQA | Interp | LinRamp | Fourier |
|---|---|---|---|---|---|---|---|---|---|---|
| 12 | 69.8 | 69.8 | **72.2** | 56.2 | 62.4 | 63.0 | 87.4 | 92.4 | 92.1 | 75.3 |

*(Bold = best HGLE-family or vanilla method at that size; classical baselines shown for reference.)*
Pooled 10–20n means (the earlier one-row-per-graph form): ER Van+TR 87.0, RR Van+TR 93.3, HH MF+COB 72.2.

### (A′) Independent revalidation — seed 43, fresh re-run (2026-08-13)

The entire small band was **re-run from scratch on a different seed (43)** to check
reproducibility. Originals (seed 42) above were left untouched; the re-run wrote to
`results/utility_scaling/ladder_revalidate/` (234 files; originals still 235 — the extra
original is the one documented RR-18n-TR duplicate, absent here). **TR was capped at
`--max_iter 10`** this time (vs 30 originally) after the cap-30 config still wedged for
14 min on RR-20n; the cap-10 re-run cleared *every* historical wedge point (ER/RR 18n & 20n
vanilla+TR) with zero hangs, exit 0, no errors.

**Erdos-Renyi** (seed 43):

| n | Van+COB | Van+TR | MF+COB | MF+TR | Adpt+COB | Adpt+TR |
|---|---|---|---|---|---|---|
| 10 | 84.5 | 89.2 | 78.9 | 82.1 | 73.0 | 88.6 |
| 12 | 81.5 | 80.5 | 72.1 | 71.9 | 76.0 | 80.5 |
| 14 | 77.1 | 74.5 | 67.3 | 67.5 | 70.9 | 79.3 |
| 16 | 77.9 | 72.9 | 62.1 | 66.3 | 76.3 | 72.7 |
| 18 | 72.7 | 83.1 | 64.9 | 69.3 | 66.7 | 76.7 |
| 20 | 79.2 | 77.4 | 65.6 | 63.6 | 64.3 | 64.9 |

**Random-Regular** (seed 43):

| n | Van+COB | Van+TR | MF+COB | MF+TR | Adpt+COB | Adpt+TR |
|---|---|---|---|---|---|---|
| 10 | 100.0 | 95.8 | 94.3 | 83.4 | 93.4 | 95.8 |
| 12 | 93.5 | 87.3 | 85.3 | 73.3 | 82.4 | 86.9 |
| 14 | 93.1 | 88.2 | 77.1 | 83.5 | 90.0 | 86.1 |
| 16 | 95.2 | 89.9 | 82.2 | 83.4 | 83.7 | 89.5 |
| 18 | 94.4 | 89.9 | 82.6 | 75.8 | 83.6 | 89.7 |
| 20 | 92.6 | 87.0 | 78.8 | 76.0 | 82.9 | 86.4 |

**Heavy-Hex** (seed 43, 12n only): Van+COB 53.1, Van+TR 58.2, MF+COB 45.4, MF+TR 41.3,
Adpt+COB 33.7, Adpt+TR 55.6.

**Reproducibility verdict (seed 43 vs seed 42, 78 method×size cells):**
- mean |Δ| = **5.8 pts**, median |Δ| = **4.1 pts**; 66/78 cells within 10 pts, 47/78 within 5.
- **COBYLA columns** (identical config, cap 100 both runs) are the clean reproducibility
  probe: mean Δ = **+1.1 pts**, symmetric around zero → run-to-run seed noise is ~±5 pts on
  ER/RR at this scale. The directional conclusions (vanilla ≈ or > HGLE on ER/RR; HGLE trails
  all classical baselines; RR is HGLE's best graph) **all reproduce**.
- **TR columns** are systematically **−3.9 pts** lower — *not* noise. This is the cap change
  (30→10): fewer trust-region steps → slightly worse optima. So the seed-42 TR numbers above
  are mildly optimistic relative to the cap-10 protocol; use cap-10 for the big sweep and TR/COBYLA
  become directly comparable only within the same cap.
- **Heavy-Hex (12n) dropped hard on the re-run** (−7 to −29 pts). This is the least-trustworthy
  cell in either table: **a single instance** (n=3 = one 12n graph × 3? no — 3 instances but one
  size), depth 3, and heavy-hex is the graph HGLE handles worst. Treat HH-12n as directional-only
  in *both* tables; it is too small an n to survive a seed change.

### (B) Best-of-samples mean AR — reference only, NOT vs Daniel

| Graph | MF+COBYLA | MF+TR | Adpt+COBYLA | Adpt+TR |
|---|---|---|---|---|
| erdos_renyi    | **92.4%** | 89.7% | 88.4% | 83.0% |
| random_regular | **85.1%** | 79.9% | 80.4% | 80.7% |
| heavy_hex (12n only) | 41.3% | **65.5%** | 51.4% | 55.5% |

## Reading the results (energy-based — table A)

- **⚠️ The VanillaQAOA floor BEATS every HGLE variant on ER and RR, and ties on heavy-hex.**
  This is the headline of the fold-in and it is uncomfortable: plain QAOA with *no* HGLE
  surrogate scores ER 87.0% (V+TR) / RR 93.3% (V+TR) — higher than the best HGLE combo on
  those graphs (ER 79.9% Adpt+TR; RR 91.3% Adpt+COBYLA). On heavy-hex vanilla (~69.8%) is
  within noise of the best HGLE (MF+COBYLA 72.2%). **At this scale (10–20 nodes, depth 3,
  statevector), HGLE is not adding value over plain QAOA — it is slightly hurting on ER/RR.**
  Two readings, both worth stating to Sumanta/Daniel:
    1. *Expected-and-fine*: HGLE is a compression/surrogate technique whose payoff is at
       utility scale (50–100q) where exact energy is infeasible; at 18q the surrogate only
       adds approximation error with no compute saving, so vanilla (which optimizes the exact
       energy directly) should win. The floor confirms the pipeline is sound, not that HGLE fails.
    2. *Flag-worthy*: if HGLE still trails vanilla once we reach MPS scale (where vanilla's
       "exact energy" is itself an MPS approximation), that would be a real concern. The small
       band cannot answer this — it's the whole reason to push the ladder up.
- **HGLE also trails every classical baseline at these small sizes, on all three graph types.**
  Best HGLE combo vs best classical: ER 79.9% (Adpt+TR) vs 96.9%; RR 91.3% (Adpt+COBYLA)
  vs 95.8%; heavy_hex 72.2% (MF+COBYLA) vs 92.4%. This is *expected* — the prior ≤21q study
  showed the same, and the classical TQA/Interp/Linear-Ramp methods are strong at small scale.
  HGLE's value proposition is at utility scale (50–100 nodes), which this small band does not
  yet reach.
- **Vanilla+TR is the strongest small-scale method overall** (ER 87.0%, RR 93.3%), reinforcing
  that Trust-Region helps on ER/RR regardless of surrogate — the TR win is real and not an
  HGLE artifact.
- **Trust-Region is a real win on ER/RR** — Adpt+TR (79.9%) beats Adpt+COBYLA (71.5%) on ER;
  MF+TR beats MF+COBYLA on both ER and RR. TR coverage was partial before, so this is new.
- **Random-Regular is HGLE's best graph type here** (Adaptive ~91%, within ~5 pts of the
  baselines). ER is mid. Heavy-hex is weakest, matching the known pattern.
- **On heavy-hex, TR does NOT help** (MF+TR 56.2% < MF+COBYLA 72.2%) — the *opposite* of the
  best-of-samples table, which is exactly why the convention matters: best-of-samples masked
  the distribution-quality gap that the expectation metric exposes.
- **These are single-seed, 3-instance means at depth 3** (heavy_hex only n=3, 12n) —
  directional, not final statistics. Widen instances/seeds for publication-grade error bars.

## Caveats

- **Vanilla floor now present** — `run_adaptive_hgle.py` gained a `vanilla` mode (plain QAOA,
  exact-energy objective, no HGLE surrogate; tagged `VanillaQAOA_{COBYLA|TR}_{SV|MPS}`). The big
  10→100 sweep carries its own floor via `MODES="vanilla adaptive multi_fidelity"`.
- **Vanilla+TR was iteration-capped (`--max_iter 30`).** An uncapped vanilla+TR run wedged at
  99% CPU for ~97 min on a single RR-18n instance (TR probes many exact-statevector evals per
  step and did not hit its cap). The cap resolved it (same instance then finished in <45s). One
  duplicate RR-18n-TR file from the killed run was removed before scoring so no instance is
  double-weighted.
- **AR is energy-based (expectation value)** — the apples-to-apples convention vs Daniel's
  baselines (see the two-conventions section above). The best-of-samples table (B) is reference-only.
- Heavy-hex has instances only at 12n in this band (10n no-ops; no 20n). ER/RR cover 10–20n.

## Next steps

1. ✅ Done — `vanilla` mode added and folded into the report (this update).
2. Run `generate_benchmark_report.py` / `compare_with_benchmarks.py` over
   `results/utility_scaling/ladder` to fold in Daniel's classical baselines at these sizes.
3. GPU decision (`qiskit-aer-gpu`, then confirm `available_devices()` shows `'GPU'`),
   then the 30 → 50 → 100 node MPS rungs with the bond-dimension convergence protocol.

*Companion: `HGLE_RUNNER_EXTENSION_SUMMARY.md` (the runner patch + Aer/GPU notes),
`HGLE_UTILITY_SCALING_PLAN.md` (full plan). Verified 2026-08-06.*
