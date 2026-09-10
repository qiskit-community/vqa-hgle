# Representative HGLE Performance Analysis

Comprehensive empirical comparison of HGLE and its variants against a plain
sample-mean QAOA baseline, covering solution quality (approximation ratio),
wall-clock time, convergence behavior, and circuit-evaluation counts, plus
dedicated noise-robustness and shots-sensitivity sub-experiments. Designed to
run within a hard 3-hour compute budget on the `representative_experimentations`
branch.

**Current results cover MaxCut only.** The 24-qubit MaxCut instances turned
out to run 10-50x slower than the historical estimates below (500-600s per
method rather than seconds), which consumed most of the main-sweep budget on
a single instance size; the 24-qubit point was dropped (`--max_qubits 20`)
and MIS coverage was deferred to a follow-up run to keep the MaxCut analysis
complete and within budget. `run_mis_sweep.py` and the MIS half of
`noise_robustness.py` are implemented and dry-run-verified but have not yet
been run at full scale - see "Extending" below to pick this up.

## What is compared

Ten methods, all built on the same `MaxCutSystem`/`MISSystem` Hamiltonian
construction (`qiskit_addon_hgle.systems`) so all ten see an identical cost
landscape per instance:

1. **VanillaQAOA** - plain sample-mean cost estimator, no HGLE, COBYLA optimizer.
2. **HGLE-SVD** - `LeverageCompression` (SVD-based rank truncation), COBYLA.
3. **HGLE-ParityBasis** - `ParityBasisCompression(rank_mode="exact")` (exact
   Walsh-Hadamard basis, kappa_r = 0), COBYLA.
4. **HGLE-AdaptiveRank** - `AdaptiveRankCompression` (VC-informed rank
   selection via binary search on a kappa threshold, instead of a fixed
   rank fraction), COBYLA.
5. **HGLE-Direct** - `DirectCompression` (zero-compression, full-fidelity
   sample-mean estimator with count-proportional weights), COBYLA. Expected
   to closely resemble VanillaQAOA's AR/eval statistics, since it uses the
   same information at full rank; the results confirm this.
6. **HGLE-Cached** - `CachedCompression` (SVD-caching wrapper that reuses a
   cached decomposition when the feature matrix changes little between
   evaluations), COBYLA. Expected to closely resemble HGLE-SVD's AR/eval
   statistics with only a timing difference; the results confirm this.
7. **HGLE-MultiFidelity** - `AdaptiveMultiFidelityCompression`, blending
   SVD/parity/direct estimators across the optimization trajectory, COBYLA.
8. **AdaptiveHGLE** - Layer 3 self-tuning wrapper, selects its compression
   regime from HES diagnostics, COBYLA.
9. **HGLE-MultiFidelity+TrustRegion** - the multi-fidelity strategy paired
   with `HGLETrustRegion` instead of COBYLA, isolating optimizer effects
   from compression-strategy effects.
10. **HGLE+QFI-TrustRegion** - `LeverageCompression` paired with
    `QFITrustRegion` (`qfi_method="manual_overlap"`, `check_axis_model=True`)
    instead of COBYLA. **See "QFI trust-region robustness verdict" below —
    this method is structurally inapplicable to QAOA and every run is
    flagged accordingly, not a normal head-to-head competitor.**

Methods 4-6 cover the remaining standalone `CompressionStrategy`
implementations in `qiskit_addon_hgle/strategies/` not otherwise exercised by
methods 2, 3, 7. The composable config-driven features in that same package
(`WarmstartConfig`, `LayerCollapseConfig`, `SurrogateConfig`,
`AdaptiveShotsConfig`) are not included here, since they layer onto a base
strategy rather than acting as alternatives to one.

## Problem instances

Loaded from the sibling `QAOA-Parameter-Setting` repository
(`instances/{erdos_renyi,random_regular}/000_{n}nodes_*.json`). Two graph
families per size (Erdos-Renyi ~30% density, random 3-regular), at
n_qubits in {10, 12, 16, 20, 24} - the smallest available instance size in
that dataset is 10 nodes, not 8 (an initial data-availability correction
from the original plan). QAOA depth p=3 throughout.

MaxCut approximation ratio is computed against the exact optimal cut from
`QAOA-Parameter-Setting/data/minmax_cuts/`. MIS has no equivalent
precomputed reference: optimal set size is brute-forced by exhaustive
enumeration for n_qubits <= 20, and for n_qubits > 20 (currently just the
24-qubit point) is taken as the best value found across all six methods on
that instance, since exhaustive enumeration is intractable there.

Circuits run on `AerSimulator(method="statevector")` for n_qubits <= 20 and
`matrix_product_state` (max bond dimension 64) above that, matching the
existing `run_dimacs_graph.py` convention.

## Noise-robustness sub-experiment

A separate, smaller experiment (`noise_robustness.py`) fixes one 10-qubit
MaxCut instance (and, when `--problems` includes `mis`, one 10-qubit MIS
instance, both Erdos-Renyi), and runs four methods (VanillaQAOA, HGLE-SVD,
HGLE-MultiFidelity, AdaptiveHGLE) under three noise conditions. The results
in `results/` were generated with `--problems maxcut` for this pass.

- **ideal** - no noise model.
- **light** - depolarizing error, p=0.001 (1-qubit gates), p=0.01 (2-qubit gates).
- **moderate** - depolarizing error, p=0.005 / p=0.03, plus 2% readout error.

This is genuinely new infrastructure for the repository: no other script
builds an Aer `NoiseModel`. Reports approximation ratio and tail
energy-estimate variance (variance of the last 10 optimizer evaluations)
per method per noise level, to show which methods degrade gracefully.

The instance size was corrected down from an initially planned 16 qubits to
10: a moderate-noise (depolarizing + readout) statevector simulation at 16
qubits took ~39s per method per noise level even at `maxiter=5`, which would
have blown well past this sub-experiment's time budget. At 10 qubits the
full 4-method x 3-level x 2-problem sweep (24 runs) completes in well under
a minute.

## Shots-sensitivity sub-experiment

`shots_sensitivity.py` fixes one 12-qubit Erdos-Renyi MaxCut instance and
sweeps the per-evaluation shot count in {256, 512, 1024, 2048, 4096} for
three representative methods (VanillaQAOA, HGLE-SVD, AdaptiveHGLE),
reporting best/mean AR and tail energy-estimate variance per shot count.
This isolates how much of each method's noise floor comes from finite
sampling (shot noise) as opposed to hardware/simulated gate noise, which the
noise-robustness experiment above holds at a fixed 1024 shots. Cheap by
design (15 runs total, well under a minute), so it fits inside the report
buffer rather than needing its own dedicated time slice.

## QFI trust-region robustness verdict

**Question asked: is HGLE+QFI (`QFITrustRegion`) a robust optimizer for VQA
parameter optimization?** Answer, backed by the data below: **not for QAOA —
it is structurally inapplicable, not merely worse.** This is a negative
result, not a tuning problem.

**Mechanism.** `QFITrustRegion` fits a per-axis model
`C_j(theta_j) = A_j + B_j*cos(theta_j) + D_j*sin(theta_j)` from three probe
evaluations at `(0, +shift, -shift)`, and uses the fitted first-harmonic
coefficient `D_j` as the gradient along that axis. Standard QAOA circuits
enter each parameter through a harmonic that has **zero first-harmonic
content**: the mixer angle `beta` appears as one `RX(2*beta)` per qubit
(pure 4th harmonic), and the cost angle `gamma` is shared across multiple
`RZZ(gamma)` gates (pure 2nd harmonic). The symmetric `+-shift` probe cannot
tell this apart from a converged point — `f(x+shift) == f(x-shift)` exactly,
to floating-point precision (verified to `atol=1e-12` in
`tests/test_qfi_trust_region.py::TestQAOAAxisModelMismatch`) — so the fitted
gradient `D_j` is exactly zero on every axis, at every point, for every QAOA
instance. Without detection, the optimizer silently reports `n_iterations=0,
converged=True` starting from whatever random point it was given: a false
convergence, not a real (if poor) one. `axis_shift` tuning cannot fix this;
it is a harmonic-order mismatch between the ansatz and the probe, not a
step-size issue.

**Fix implemented.** `QFIConfig(check_axis_model=True)` (the setting this
benchmark now always uses for this method) adds a fourth, asymmetric probe
at iteration 1 and raises `qiskit_addon_hgle.AxisModelMismatchError` the
moment the fitted model fails to reproduce it, instead of returning a
misleading result. Confirmed to *not* false-positive on a genuine VQE-style
ansatz (one native rotation gate per parameter) in the same test file.

**Empirical confirmation, this session.** `common.py`'s `HGLE+QFI-TrustRegion`
branch runs with `check_axis_model=True`, catches the error, and records
`axis_model_mismatch=True` on `BenchmarkResult` rather than fabricating an
AR/eval-count number:

- Moderate maxcut sweep (`run_maxcut_sweep.py --max_qubits 16`, all 10
  methods, both graph families, n in {10, 12, 16}): **6/6 (100%)** of the
  `HGLE+QFI-TrustRegion` runs flagged `axis_model_mismatch=True`.
- Seed-robustness check (`seed_robustness.py`, 5 seeds x 2 twelve-qubit
  instances, comparing against VanillaQAOA and HGLE-SVD as a control):
  **10/10 (100%)** of `HGLE+QFI-TrustRegion` runs flagged, vs. `0/10` for
  either control method — confirming the mismatch is a deterministic
  property of the QAOA ansatz structure, not a function of the random
  initialization, seed, instance size, or graph topology. (Reported AR for
  the flagged runs reflects the untouched random `x0`, not an optimized
  point, and should not be read as a solution-quality result.)
- Combined: **16/16 QAOA runs across every configuration tested** hit the
  mismatch. No n=20/24 maxcut points, MIS sweep, or noise/shots re-runs were
  needed to strengthen this conclusion — the failure mode is deterministic
  given the ansatz, not sample-size or noise dependent, so further scale
  would add runtime without adding evidence.

**Bottom line (detection).** `QFITrustRegion`'s exact-sinusoid per-axis
model is a good fit for VQE-style ansätze where each parameter enters
through exactly one native single-qubit rotation (first-harmonic content
by construction), but it is the wrong model class for QAOA's
shared-parameter, higher-harmonic gate structure. The detection mechanism
added this session (a) prevents the optimizer from silently reporting
false convergence, and (b) lets this benchmark (and any other HGLE+QFI
caller) tell the two failure modes apart: "QFI ran and did/didn't help"
versus "QFI's model doesn't apply here at all." For QAOA specifically, the
honest answer to "is it robust" is that robustness isn't the right
question — applicability comes first, and it fails that check on every
instance, seed, and size tested.

**Follow-up (a real fix, not just detection).** A subsequent pass made
`QFITrustRegion` actually *usable* on QAOA rather than only able to detect
that it can't be used: `QFIParams.harmonic_aware=True` /
`QFIConfig.harmonic_aware=True` replaces the fixed 3-probe per-axis
sinusoid fit with an adaptive truncated Fourier-series fit
(`fit_axis_model_adaptive` in
`qiskit_addon_hgle/optimizers/qfi/axis_model.py`) that doubles the fitted
harmonic order per axis, starting from 1, until the gradient estimate
stops changing — using trigonometric interpolation (an exact fit of
`2*H+1` equally-spaced probes, solved as a square linear system, not a
least-squares approximation), so the result is exact once `H` reaches the
axis's true harmonic bandwidth. Verified against finite-difference
reference gradients on real QAOA instances: relative error reaches
floating-point precision once `H` covers the true bandwidth, and cheap
axes (e.g. QAOA's mixer angle, pure 4th harmonic) converge and stop
growing `H` well before expensive axes (shared cost angles on
higher-degree graphs, observed needing `H` up to 16-24) do — see
`tests/test_qfi_trust_region.py::TestHarmonicAwareQAOACompatibility`.

A cheaper *truncated* fit at a small fixed `H` (e.g. `H=1..4`) was tried
first and rejected: it is not merely imprecise but actively unreliable,
because sampling at only `2H+1` points aliases any true harmonic content
above `H` onto the fitted low-order coefficients (a direct consequence of
the sampling theorem), and the resulting gradient's sign was observed to
flip non-monotonically as `H` increased rather than converging smoothly.

**The cost is real and is the main reason this is opt-in.** Because the
required harmonic order scales with graph degree and circuit depth with
no cheap closed-form bound, `harmonic_max` must be set conservatively
high (this session used 16-24). At `H=20`, a single axis costs
`2*20+1 = 41` circuit evaluations to fit — for a depth-3 QAOA instance
(6 parameters), that is ~246 evaluations per outer trust-region
iteration, versus COBYLA's typical 1-3 evaluations per iteration: roughly
an 80-250x multiplier in per-iteration circuit-evaluation cost. This
benchmark's `HGLE+QFI-TrustRegion` method still runs with
`check_axis_model=True` (detection only, `harmonic_aware=False`) rather
than the harmonic-aware fit, so its reported AR/eval-count numbers
continue to reflect the `axis_model_mismatch=True` flag documented above,
not a head-to-head result for the fixed optimizer — enabling
`harmonic_aware=True` here would need its own dedicated
wall-clock-vs-AR comparison against COBYLA before being folded into the
main sweep, since the fix's mathematical correctness does not by itself
establish that paying 80-250x more evaluations per iteration is worth it
for this benchmark's instances.

## QFITrustRegion on MIS with a native-gate VQE ansatz

The QAOA-based `HGLE+QFI-TrustRegion` method above is structurally
inapplicable to `QFITrustRegion` (see the verdict above) — running it on MIS
would just reproduce the same `axis_model_mismatch=True` flag on every
instance, adding no information. `qfi_mis_vqe_eval.py` instead asks the
question the QAOA method can't: **does `QFITrustRegion` help on MIS at all,
paired with an ansatz its axis model actually fits?**

**Setup.** A one-`RY`-per-qubit ansatz (no entanglement, no shared
parameters — the exact model class the per-axis sinusoid fit is designed
for) optimizes the same `MISSystem` Z/ZZ Hamiltonian used by
`run_mis_sweep.py`, via `HGLESampler(config=HGLEConfig(rank_fraction=1.0),
strategy=DirectCompression())` — no lossy compression, to isolate the
optimizer comparison from the separate compression-strategy question above.
Two arms: `QFITrustRegion` (`qfi_method="manual_overlap"`, no
`check_axis_model` — see below) and `COBYLA` (`scipy.optimize.minimize`,
`maxiter=100`), both against the identical ansatz/Hamiltonian/sampler
configuration. 6 instances (`erdos_renyi`/`random_regular`, n in
{10, 12, 16}) x 5 seeds x 2 methods = 60 runs, brute-forced true MIS size as
the AR reference.

`check_axis_model=True` is deliberately **not** used on these runs, unlike
the QAOA method above: spot-checking it on this exact ansatz produced a
false positive (`AxisModelMismatchError` with small residuals, 0.001-0.05,
on every axis) driven by `HGLESampler`'s sampling/reconstruction noise, not
by any real higher-harmonic structure — confirmed by running the identical
check against an exact statevector objective (no `HGLESampler`), where it
passes cleanly with zero residual. `qfi_mis_vqe_eval.py::validate_axis_model`
runs that clean exact-objective check once at start-up instead, to confirm
ansatz compatibility without the noise false-positive. The check's fixed
tolerance simply assumes a noiseless objective; it is not designed to
tolerate shot noise on top of a genuinely-compatible ansatz.

**Result (60/60 runs completed, 0 mismatches — as expected, since this
ansatz is the model class the axis fit is designed for):**

| Instance | COBYLA best AR | QFITrustRegion best AR | QFITrustRegion evals |
|---|---|---|---|
| erdos_renyi n=10 | 95.0% ± 10.0% | **100.0% ± 0.0%** | 476 ± 28 |
| erdos_renyi n=12 | **86.7% ± 12.5%** | 93.3% ± 8.2% | 561 ± 25 |
| erdos_renyi n=16 | **91.4% ± 7.0%** | 85.7% ± 9.0% | 734 ± 32 |
| random_regular n=10 | 90.0% ± 12.2% | 90.0% ± 12.2% | 442 ± 13 |
| random_regular n=12 | 96.0% ± 8.0% | **100.0% ± 0.0%** | 566 ± 20 |
| random_regular n=16 | 85.7% ± 0.0% | 85.7% ± 0.0% | 753 ± 48 |

(COBYLA uses a fixed 100 evals throughout — `maxiter=100` with 1 eval/iter.)

Aggregated across all 30 seed-instance combinations: `QFITrustRegion`
reaches the true brute-forced MIS optimum on **17/30** runs vs. COBYLA's
**15/30**; mean best-AR 92.5% (QFITrustRegion) vs. 90.8% (COBYLA); mean
eval count 589 (QFITrustRegion) vs. 100 (COBYLA) — **a ~5.9x cost
multiplier**.

**Honest read.** This is a small, real edge for `QFITrustRegion`, not a
one-sided win — it outright wins on 2/6 instances, ties on 2/6, and *loses*
on 2/6 (both `erdos_renyi`, n=12 and n=16), while costing roughly 6x more
circuit evaluations everywhere. Unlike the QAOA case, this is a genuine
"ran and mostly, modestly helped" result rather than a structural
inapplicability — but the margin is not large enough, and the cost
multiplier large enough, that `QFITrustRegion` should be treated as a
default choice over COBYLA for VQE-style MIS: it's a candidate worth trying
when eval budget isn't the binding constraint, not a clear replacement.
Raw results: `results/qfi_mis_vqe_eval_20260909_195914.json`.

### Cutting the eval-cost multiplier: partial axis refresh

The ~5.9x eval-cost multiplier above is dominated by one structural cost:
`QFITrustRegion` refits *every* parameter axis's 3-probe sinusoid model on
*every* outer iteration (`2*n_params` evaluations/iteration), whereas
COBYLA costs ~1 eval/iteration. `QFIConfig.axes_per_iteration` (new, opt-in,
default `None`) refits only a round-robin subset of `k` axes per iteration
instead, reusing each un-refreshed axis's last-fitted gradient/curvature.
This is safe by construction, not a heuristic gamble: the trust-region's own
accept/reject test still evaluates the true objective at the proposed step
every time, so a step built from a stale axis model that has drifted is
simply rejected and the radius shrinks — the same recovery path that already
handles a fresh-but-locally-inaccurate model. A stale model can cost extra
outer iterations to converge, so the net saving is problem-dependent in
general (confirmed on an 8-qubit synthetic smoke test: `k=n//2` cost *more*
total evals than no partial refresh there, while `k=n//3` and `k=n//4` cost
less) — but re-running the exact same 60-run MIS/VQE sweep above with
`axes_per_iteration=n_qubits // 3` shows a clean, generalizing win on every
one of the 6 instances:

| Instance | Evals (full refresh) | Evals (`k=n//3`) | Reduction | AR (full) | AR (`k=n//3`) |
|---|---|---|---|---|---|
| erdos_renyi n=10 | 476 | 217 | 2.20x | 100.0% | 100.0% |
| erdos_renyi n=12 | 561 | 273 | 2.06x | 93.3% | 90.0% |
| erdos_renyi n=16 | 734 | 338 | 2.17x | 85.7% | 85.7% |
| random_regular n=10 | 442 | 210 | 2.11x | 90.0% | 90.0% |
| random_regular n=12 | 566 | 276 | 2.05x | 100.0% | 100.0% |
| random_regular n=16 | 753 | 344 | 2.19x | 85.7% | 85.7% |

Aggregated: mean evals drop from 589 to 276 (**~2.1x fewer**, cutting the
cost multiplier vs. COBYLA from ~5.9x to ~2.8x), mean best-AR is essentially
unchanged (92.5% -> 91.9%), and optimum-hit rate is nearly identical (17/30
-> 16/30 — one seed's difference, on the n=12 instance). Reproduce via
`qfi_mis_vqe_eval.py` with `AXES_PER_ITERATION_FRACTION = 1/3`. Raw results:
`results/qfi_mis_vqe_eval_20260910_002116.json`.

`axes_per_iteration` is ignored when `harmonic_aware=True` (the QAOA-
compatibility fix above) — partial refresh is not yet implemented for the
adaptive Fourier fit, since that fit's per-axis cost structure differs
enough that the same round-robin scheme doesn't directly apply.

### Cutting the eval-cost multiplier further: GP-surrogate axis-probe reuse

A second, independent eval-cost mitigation targets the same `2*n_params`
per-iteration axis-refit cost from a different angle: instead of skipping
axes round-robin (`axes_per_iteration` above), `QFIConfig.gp_surrogate`
(new, opt-in, default `False`) reuses a previous real axis-probe
evaluation outright when a new probe would land very close (in the QFI
metric) to one already recorded for that same axis and sign — an *exact*
nearest-neighbor lookup against real evaluations, not a statistical GP
prediction, since an axis probe feeds `axis_model`'s exact sinusoid fit
with no downstream accept/reject check to catch a wrong substitution. A
curvature-aware distance gate (tighter reuse radius on stiffer axes) and a
flat refresh cap (forcing a real evaluation at least every 3 consecutive
reuses for a given axis/sign, so a stalled trajectory near convergence
can never lock the model in on stale data forever) keep this safe; see
`qiskit_addon_hgle/optimizers/qfi/gp_surrogate.py` for the mechanism.

Re-running the same MIS/VQE instance set (3 sizes x 2 graph types x 5
seeds), this time comparing plain `QFITrustRegion` against
`QFITrustRegion` with `gp_surrogate=True` added on top (both arms driven
from the same per-seed sampler draw, so any evaluation delta reflects the
GP feature alone, not noise):

| Instance | Evals (no GP) | Evals (+GP) | Reduction | AR (no GP) | AR (+GP) | AR mismatch |
|---|---|---|---|---|---|---|
| erdos_renyi n=10 | 476 | 243 | 1.96x | 100.0% | 100.0% | 0/5 |
| erdos_renyi n=12 | 561 | 284 | 1.98x | 93.3% | 93.3% | 0/5 |
| erdos_renyi n=16 | 734 | 363 | 2.02x | 85.7% | 85.7% | 0/5 |
| random_regular n=10 | 442 | 218 | 2.03x | 90.0% | 90.0% | 0/5 |
| random_regular n=12 | 566 | 292 | 1.94x | 100.0% | 100.0% | 0/5 |
| random_regular n=16 | 753 | 378 | 1.99x | 85.7% | 85.7% | 0/5 |

**Honest read.** This is the cleanest result in this section: every one of
the 30 seed/instance combinations reproduces the exact same best-AR as the
no-GP arm (0/30 mismatches), while evals drop by a consistent ~2x on every
instance (aggregate: 3532 -> 1778, **49.7% fewer evals**, no cherry-picked
instance carrying the average). This is a larger, more uniform saving than
the synthetic-quadratic testing this feature was originally validated on
suggested (where a curvature-scaled refresh-cap tightening was tried to
close a residual precision gap at high conditioning, found to regress eval
cost on 12/40 seeds, and reverted in favor of the flat cap shipped here —
see this repo's development history for that investigation). It combines
independently with `axes_per_iteration` (both are per-axis-refit
mitigations acting on different parts of the cost — round-robin skipping
vs. exact-value reuse within the axes that are refreshed — so nothing
prevents stacking them, though that combination has not been measured
here). Reproduce via `qfi_mis_vqe_eval.py`'s third method arm,
`"HGLE+QFI-TrustRegion+GP (VQE)"`. Raw results:
`results/qfi_mis_vqe_eval_20260910_143755.json`.

**Does the same saving hold on MaxCut?** `run_maxcut_sweep.py`'s existing
MaxCut path is QAOA-only (see "QFI trust-region robustness verdict"
above), so this required a VQE-ansatz MaxCut analog,
`qfi_maxcut_vqe_eval.py`, mirroring `qfi_mis_vqe_eval.py`'s structure
exactly (same ansatz, same three method arms, same instance set and
seeds, `MaxCutSystem` instead of `MISSystem`). Result: yes, the saving
transfers essentially unchanged —

| Instance | Evals (no GP) | Evals (+GP) | Reduction | AR (no GP) | AR (+GP) | AR mismatch |
|---|---|---|---|---|---|---|
| erdos_renyi n=10 | 455 | 223 | 2.04x | 98.5% | 98.5% | 0/5 |
| erdos_renyi n=12 | 561 | 286 | 1.96x | 97.6% | 97.6% | 0/5 |
| erdos_renyi n=16 | 720 | 362 | 1.99x | 88.6% | 88.6% | 0/5 |
| random_regular n=10 | 450 | 219 | 2.05x | 93.8% | 93.8% | 0/5 |
| random_regular n=12 | 561 | 280 | 2.00x | 100.0% | 100.0% | 0/5 |
| random_regular n=16 | 753 | 389 | 1.94x | 96.2% | 96.2% | 0/5 |

Aggregate: 3500 -> 1759 evals (**49.7% fewer**, matching MIS's 49.7% to
within rounding), 0/30 AR mismatches — every seed's best-AR is bit-for-bit
identical between the plain and `+GP` arms, exactly as on MIS. The GP
feature's benefit does not appear to be MIS-specific: it comes from the
mechanism (exact reuse of a nearby real axis probe within a
curvature-scaled radius) rather than anything particular to MIS's cost
landscape, and MaxCut's noticeably different Hamiltonian structure (dense
`ZZ` coupling vs. MIS's penalty-shaped one) did not change the outcome.
Reproduce via `qfi_maxcut_vqe_eval.py`'s third method arm,
`"HGLE+QFI-TrustRegion+GP (VQE)"`. Raw results:
`results/qfi_maxcut_vqe_eval_20260910_152947.json`.

## Files

- `common.py` - shared infrastructure: instance loading, the ten method
  runners, AR computation, solution sampling, time-budget tracking.
- `run_maxcut_sweep.py` - runs all ten methods across all MaxCut instances.
- `run_mis_sweep.py` - same for MIS, including the brute-force/best-found
  optimal-size fallback logic.
- `noise_robustness.py` - the noise sub-experiment described above (fixed
  4-method list, does not include HGLE+QFI-TrustRegion).
- `shots_sensitivity.py` - the shots sub-experiment described above (fixed
  3-method list, does not include HGLE+QFI-TrustRegion).
- `seed_robustness.py` - seed/restart-robustness check: VanillaQAOA,
  HGLE-SVD, and HGLE+QFI-TrustRegion across 5 seeds on 2 twelve-qubit
  instances, used above to confirm the axis-model mismatch is
  seed-independent.
- `qfi_mis_vqe_eval.py` - standalone MIS evaluation pairing
  `QFITrustRegion` with a native-gate VQE ansatz instead of QAOA (see
  "QFITrustRegion on MIS with a native-gate VQE ansatz" above); does not
  go through `common.py::run_method()`'s QAOA-only ansatz construction.
  Three method arms: plain `QFITrustRegion`, `QFITrustRegion` with
  `gp_surrogate=True` (see "GP-surrogate axis-probe reuse" above), and
  COBYLA.
- `qfi_maxcut_vqe_eval.py` - same as `qfi_mis_vqe_eval.py` above, but for
  MaxCut (`MaxCutSystem` instead of `MISSystem`); confirms the GP-surrogate
  eval saving measured on MIS transfers to MaxCut essentially unchanged
  (see "Cutting the eval-cost multiplier further" above).
- `analyze_results.py` - consolidates the JSON outputs into
  `scaling_table.csv`, `noise_table.csv`, `shots_table.csv`, `seed_table.csv`,
  and PNG figures (AR vs qubits, time vs qubits log-scale, evals vs qubits,
  AR degradation vs noise level, AR/variance vs shots). Scaling-table rows
  carry an `axis_model_mismatch` column; a summary line flags how many rows
  are affected.
- `results/` - timestamped JSON outputs plus the generated tables/figures.

## Running

```bash
cd experiments/representative_experimentations

# MaxCut sweep (budget ~70 min)
uv run python run_maxcut_sweep.py --time_budget 4200

# MIS sweep (budget ~70 min)
uv run python run_mis_sweep.py --time_budget 4200

# Noise robustness (10-qubit instances, typically completes in well under a minute)
uv run python noise_robustness.py --time_budget 900

# Shots sensitivity (12-qubit instance, typically completes in well under a minute)
uv run python shots_sensitivity.py --time_budget 600

# Consolidate into tables and figures
uv run python analyze_results.py
```

Each sweep script accepts `--max_qubits N` to cap instance size and
`--skip_methods A B C` to omit specific methods - both useful for a quick
smoke test before committing to a full run, e.g.:

```bash
uv run python run_maxcut_sweep.py --max_qubits 10 --maxiter 5
```

`--time_budget` is a wall-clock cutoff in seconds: once exhausted, remaining
runs are skipped (not errored) and whatever completed is still saved.

## Budget rationale

Historical wall-clock data from prior runs on this branch (`results/*.json`
under `integrations/qaoa_training_pipeline/benchmark/`, COBYLA maxiter=100,
depth p=3, AerSampler statevector) showed HGLE+COBYLA running 3-10x faster
per instance than either VanillaQAOA or HGLE+TrustRegion at every measured
size (10-21 qubits), with the gap widening as n_qubits grows. That asymmetry
is the basis for the 180-minute allocation: 70 min MaxCut + 70 min MIS + a
combined noise/shots buffer of roughly 15-25 min (both sub-experiments were
scaled down to 10-12 qubit instances after dry-run timing showed the
originally planned 16-qubit, higher-maxiter noise sweep alone would have
taken over an hour under moderate noise), with the remainder as slack for
report generation. `HGLE-MultiFidelity+TrustRegion` and the 24-qubit
instance point are the first candidates to drop from the main sweeps if a
run goes over budget (`--skip_methods`/`--max_qubits` on a re-run, or a
tighter `--time_budget` on the original invocation).

## Extending

To add a method, add a new branch to `run_method()` in `common.py` and
append its name to `METHOD_NAMES`; both sweep scripts pick it up
automatically. To add an instance size, add it to `INSTANCE_SIZES` in
`common.py` provided a matching file exists under
`QAOA-Parameter-Setting/instances/{graph_type}/`.

To pick up the deferred MIS coverage: `uv run python run_mis_sweep.py
--max_qubits 20 --time_budget <seconds> --output_dir results` (matching the
same 20-qubit cap used for MaxCut), then `uv run python noise_robustness.py
--problems mis --output_dir results`, then re-run `analyze_results.py` to
fold MIS rows into `scaling_table.csv`/`noise_table.csv` and generate the
`_mis` PNG variants. If 24-qubit MIS instances turn out equally slow, budget
for it as its own sub-3-hour session rather than combining with MaxCut.
