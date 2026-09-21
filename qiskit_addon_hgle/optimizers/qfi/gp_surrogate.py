# This code is a Qiskit project.
#
# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Minimal Gaussian-process surrogate for filtering trial-step evaluations.

Unlike the per-axis sinusoid fit in :mod:`.axis_model` (an *exact* model of
the objective's dependence on one axis, requiring no approximation), the
trust-region outer loop's trial-step evaluation ``f(x + d)`` has no known
closed form -- it is a genuine black box. That makes it the one place in
this optimizer where an approximate surrogate is the right tool rather than
a step backward from an exact fit.

This module implements a small RBF-kernel Gaussian process (no ``sklearn``
dependency, to keep the ``optimizers/`` package scipy/numpy-only, matching
:mod:`.qfi_tr` and :mod:`.axis_model`) fit on the outer loop's trial-step
evaluations (plus a small upfront warm-start batch -- see
:func:`warm_start_points`). Axis-probe evaluations are deliberately *not*
mixed into this spatial fit: they are one-axis rays from an iteration's
center, not a spatially representative sample, and were confirmed to
induce a misleading covariance structure on anisotropic objectives when
included. They get their own, much more conservative reuse path instead
(:meth:`GPSurrogate.record_axis_probe`/:meth:`GPSurrogate.axis_probe_lookup`
-- an exact nearest-neighbor lookup against previously recorded real
probes of the same axis and sign, not a GP inference, since an axis probe
feeds an *exact* sinusoid fit with no downstream accept/reject check to
catch a wrong substitution).

All distances (for the RBF kernel, the length-scale heuristic, the pool
budget, and the extrapolation gate) are measured in the **QFI metric**
``||v||_F = sqrt(v^T F v)`` rather than raw Euclidean distance in parameter
space. This matches ``qfi_tr``'s own notion of scale (the trust region
itself is an ``F``-ellipsoid, not a Euclidean ball) and was necessary, not
cosmetic: a Euclidean gate was measured to pass a wrong, overconfident
prediction on an anisotropic (ill-conditioned) landscape, since a
Euclidean radius that looks "close" can still span a huge range of
function values along a low-curvature direction and a tiny range along a
high-curvature one -- exactly what the QFI metric is meant to normalize
away.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import cast

import numpy as np
from numpy.typing import NDArray

_JITTER = 1e-10


def _whiten(vecs: NDArray[np.float64], qfi: NDArray[np.float64]) -> NDArray[np.float64]:
    """Map parameter-space vectors into a frame where the QFI metric is Euclidean.

    ``||v||_F = sqrt(v^T F v) = ||L^T v||_2`` for ``F = L L^T`` (Cholesky).
    Degenerate (near-singular) ``F`` is handled the same way as
    :func:`.qfi_tr.solve_qfi_subproblem`: restrict to ``F``'s non-null
    eigenspace and drop null directions, since a null direction of the QFI
    metric does not change the quantum state at all and so cannot be
    "close" or "far" in any sense this surrogate cares about.
    """
    eigvals, eigvecs = np.linalg.eigh(qfi)
    mask = eigvals > 1e-10
    if not np.any(mask):
        return np.zeros((vecs.shape[0], 0))
    q = eigvecs[:, mask]
    l_sqrt = np.sqrt(eigvals[mask])
    return cast(NDArray[np.float64], (vecs @ q) * l_sqrt[None, :])


def warm_start_points(
    x0: NDArray[np.float64],
    qfi: NDArray[np.float64],
    radius: float,
    n_points: int,
    rng: np.random.Generator,
) -> list[NDArray[np.float64]]:
    """Generate a small, spatially-spread batch of points around ``x0``.

    Used once, before the main trust-region loop starts, to give the GP
    surrogate a genuine spatial sample to fit before it is ever asked to
    predict anything -- without this, the GP's first several activations
    (right after ``min_points`` is reached) are backed by only a handful
    of points along the trajectory so far, which was measured to produce
    confidently-wrong predictions early on. Points are spread over a few
    radii (not all at ``radius``) so the GP's length-scale heuristic sees
    genuine near/far structure rather than one shell.

    Args:
        x0: Center to sample around (the optimizer's initial point).
        qfi: QFI matrix at ``x0``, defining the metric ``radius`` is
            measured in.
        radius: Outer radius of the sampled neighborhood (typically the
            initial trust-region radius).
        n_points: Number of points to generate.
        rng: Random generator (caller-supplied for reproducibility).

    Returns:
        List of sampled points (``x0`` itself not included -- the caller
        already evaluates that separately as the initial center).
    """
    eigvals, eigvecs = np.linalg.eigh(qfi)
    mask = eigvals > 1e-10
    if not np.any(mask):
        return []
    q = eigvecs[:, mask]
    inv_sqrt = 1.0 / np.sqrt(eigvals[mask])

    points = []
    for i in range(n_points):
        # Spread radii across (0, radius] rather than sampling a single
        # shell, so near and far structure are both represented.
        frac = (i + 1) / n_points
        r = radius * frac
        direction = rng.normal(size=len(inv_sqrt))
        direction /= np.linalg.norm(direction)
        offset = q @ (direction * inv_sqrt * r)
        points.append(x0 + offset)
    return points


@dataclass
class GPSurrogate:
    """Running Gaussian-process surrogate over ``(x, f(x))`` pairs.

    Attributes:
        noise: Assumed i.i.d. observation noise variance (added to the
            kernel's diagonal). Should reflect the objective's actual shot
            noise level, if known; defaults to a small value appropriate
            for a near-exact objective.
        min_points: Minimum number of accumulated points before
            :meth:`predict` will return a non-trivial (finite-variance)
            prediction at all -- below this, a GP's length-scale/variance
            estimate is too unstable to trust for a skip decision.
        length_scale_refit_every: Refit the RBF length scale (via the
            median-pairwise-QFI-distance heuristic) every this-many calls
            to :meth:`add`, rather than every single call, since
            re-scanning all pairwise distances costs ``O(n^2)`` and the
            length scale does not need to track every single new point.
        pool_budget: Maximum number of points to retain. Whenever
            :meth:`prune` is called with more than this many points on
            hand, only the ``pool_budget`` points nearest (in QFI metric)
            to the given center are kept. A trust-region trajectory spans
            many scales -- early probes far from the optimum, late probes
            after the radius has shrunk by orders of magnitude -- so a
            length scale (and mean) fit over stale, far-away points
            becomes badly mismatched to the objective's local behavior
            near the current point, producing overconfident and wrong
            predictions exactly where they matter most (confirmed
            experimentally). Pruning by distance-to-current-center rather
            than plain insertion order means the retained set adapts to
            the trajectory's own momentum for free: a run of steps in a
            consistent direction quickly ages out points from earlier in
            the trajectory (they fall out of the k-nearest set), while a
            stall or reversal keeps more of the recent history, since it
            remains close. Also bounds the Cholesky solve's cost, which
            would otherwise grow as ``O(total_evals^2)`` for the life of
            the run.
        axis_probe_refresh_every: Force a real (non-reused) evaluation
            for a given ``(axis, sign)`` at least once every this-many
            consecutive :meth:`axis_probe_lookup` hits, even if a
            recorded probe is within the distance gate. Without this, a
            near-stalled trajectory (``x`` barely moving as the trust
            region shrinks near convergence) causes every axis to hit
            100% reuse simultaneously and lock in permanently: once no
            real probe is ever taken, the per-axis model can never be
            refreshed or detect it has gone stale, which was confirmed
            to stop optimization dead well short of the true optimum
            (unlike the trial-step GP skip, which is self-correcting by
            construction via the accept/reject test, axis-probe reuse
            has no such built-in safety valve). Forcing a periodic real
            probe guarantees the model is never frozen indefinitely.
    """

    noise: float = 1e-6
    min_points: int = 8
    length_scale_refit_every: int = 5
    pool_budget: int = 40
    axis_probe_refresh_every: int = 3

    _xs: list[NDArray[np.float64]] = field(default_factory=list, repr=False)
    _fs: list[float] = field(default_factory=list, repr=False)
    _length_scale: float | None = field(default=None, repr=False)
    _calls_since_refit: int = field(default=0, repr=False)
    _chol: NDArray[np.float64] | None = field(default=None, repr=False)
    _alpha: NDArray[np.float64] | None = field(default=None, repr=False)
    _dirty: bool = field(default=True, repr=False)

    # (axis, sign) -> list of (x, f) real axis-probe evaluations. Kept
    # separate from the spatial GP pool above: an axis probe is a
    # one-axis ray from some iteration's center, not a spatially
    # representative sample, so mixing the two into one RBF fit was
    # confirmed to induce a misleading covariance structure on
    # anisotropic objectives. Reused only by exact nearest-neighbor
    # lookup (see :meth:`axis_probe_lookup`), never by GP inference.
    _axis_probes: dict[tuple[int, int], list[tuple[NDArray[np.float64], float]]] = field(
        default_factory=dict, repr=False
    )

    # (axis, sign) -> consecutive axis_probe_lookup hits since the last
    # real evaluation of that (axis, sign). Reset to 0 by
    # record_axis_probe (a real eval happened); used by
    # axis_probe_lookup to force a real eval every
    # axis_probe_refresh_every consecutive hits, preventing the model
    # from locking in on stale data forever once x stalls -- see
    # axis_probe_refresh_every's docstring.
    _axis_probe_streak: dict[tuple[int, int], int] = field(default_factory=dict, repr=False)

    def add(self, x: NDArray[np.float64], f: float) -> None:
        """Record one more observed ``(x, f(x))`` pair."""
        self._xs.append(np.asarray(x, dtype=np.float64).copy())
        self._fs.append(float(f))
        self._dirty = True
        self._calls_since_refit += 1

    def prune(self, center: NDArray[np.float64], qfi: NDArray[np.float64]) -> None:
        """Keep only the :attr:`pool_budget` points nearest ``center`` (QFI metric).

        No-op if fewer than :attr:`pool_budget` points are held. Intended
        to be called once per outer iteration (after ``center``'s axis
        probes have been added, before the trial-step decision), so the
        retained pool always reflects where the search currently is.
        """
        if len(self._xs) <= self.pool_budget:
            return

        x_mat = np.array(self._xs)
        center_row = np.asarray(center, dtype=np.float64).reshape(1, -1)
        diffs = x_mat - center_row
        whitened = _whiten(diffs, qfi)
        dists = np.linalg.norm(whitened, axis=1)

        keep = np.argsort(dists)[: self.pool_budget]
        keep.sort()  # preserve chronological order for readability/debugging
        self._xs = [self._xs[i] for i in keep]
        self._fs = [self._fs[i] for i in keep]

        # Composition of the pool changed non-chronologically, so any
        # cached length scale (fit over the old membership) may no
        # longer reflect the retained points; force a full refit.
        self._length_scale = None
        self._calls_since_refit = 0
        self._dirty = True

    @property
    def n_points(self) -> int:
        return len(self._xs)

    def record_axis_probe(self, axis: int, sign: int, x: NDArray[np.float64], f: float) -> None:
        """Record one real axis-probe evaluation for later exact-lookup reuse.

        Args:
            axis: Parameter axis index that was perturbed.
            sign: ``+1`` or ``-1``, which side of the axis this probe was.
            x: The probed point (``x_center +/- shift*e_axis``).
            f: The real evaluation ``f(x)``.
        """
        key = (axis, sign)
        bucket = self._axis_probes.setdefault(key, [])
        bucket.append((np.asarray(x, dtype=np.float64).copy(), float(f)))
        if len(bucket) > self.pool_budget:
            del bucket[: len(bucket) - self.pool_budget]
        self._axis_probe_streak[key] = 0

    def axis_probe_lookup(
        self,
        axis: int,
        sign: int,
        x_query: NDArray[np.float64],
        qfi: NDArray[np.float64],
        max_dist: float,
    ) -> float | None:
        """Return a previously recorded real probe's value if one is close enough.

        Unlike :meth:`predict`, this is an exact nearest-neighbor lookup
        against only the same ``(axis, sign)``'s real probes, not a GP
        inference -- axis probes feed an *exact* sinusoid fit
        (:mod:`.axis_model`) with no downstream accept/reject check to
        catch a wrong value, so substituting anything less than "a real
        evaluation recorded very close by" is not safe here.

        Args:
            axis: Parameter axis index being probed.
            sign: ``+1`` or ``-1``, which side of the axis is being probed.
            x_query: The point this probe would evaluate at.
            qfi: QFI matrix at the current center, defining the distance
                metric.
            max_dist: Maximum QFI-metric distance to a recorded probe of
                the same ``(axis, sign)`` for reuse to be offered.

        Returns:
            The nearest same-``(axis, sign)`` probe's recorded value if
            it is within ``max_dist``, else ``None``. Also ``None``
            (forcing a real evaluation) if this ``(axis, sign)`` has
            already been reused :attr:`axis_probe_refresh_every`
            consecutive times without a real evaluation in between --
            see that attribute's docstring for why this cap exists.
        """
        key = (axis, sign)
        bucket = self._axis_probes.get(key)
        if not bucket:
            return None
        if self._axis_probe_streak.get(key, 0) >= self.axis_probe_refresh_every:
            return None

        x_q = np.asarray(x_query, dtype=np.float64).reshape(1, -1)
        x_q_w = _whiten(x_q, qfi)
        xs = np.array([b[0] for b in bucket])
        xs_w = _whiten(xs, qfi)
        sq_dists = self._pairwise_sq_dists_whitened(x_q_w, xs_w)[0]
        idx = int(np.argmin(sq_dists))
        if sq_dists[idx] > max_dist**2:
            return None
        self._axis_probe_streak[key] = self._axis_probe_streak.get(key, 0) + 1
        return bucket[idx][1]

    def _pairwise_sq_dists_whitened(
        self, a_w: NDArray[np.float64], b_w: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        diff = a_w[:, None, :] - b_w[None, :, :]
        return cast(NDArray[np.float64], np.sum(diff * diff, axis=-1))

    def _kernel(self, sq_dists: NDArray[np.float64], length_scale: float) -> NDArray[np.float64]:
        return cast(NDArray[np.float64], np.exp(-0.5 * sq_dists / (length_scale**2)))

    def _refit_length_scale(self, x_w: NDArray[np.float64]) -> float:
        sq_dists = self._pairwise_sq_dists_whitened(x_w, x_w)
        iu = np.triu_indices(len(x_w), k=1)
        dists = np.sqrt(sq_dists[iu])
        dists = dists[dists > 1e-12]
        if len(dists) == 0:
            return 1.0
        return float(np.median(dists))

    def _refresh(self, qfi: NDArray[np.float64]) -> None:
        if not self._dirty:
            return
        x_mat = np.array(self._xs)
        f_vec = np.array(self._fs)
        x_w = _whiten(x_mat, qfi)

        if self._length_scale is None or self._calls_since_refit >= self.length_scale_refit_every:
            self._length_scale = max(self._refit_length_scale(x_w), 1e-6)
            self._calls_since_refit = 0

        sq_dists = self._pairwise_sq_dists_whitened(x_w, x_w)
        k_mat = self._kernel(sq_dists, self._length_scale)
        k_mat[np.diag_indices_from(k_mat)] += self.noise + _JITTER

        chol = cast(NDArray[np.float64], np.linalg.cholesky(k_mat))
        self._chol = chol
        mean_f = float(np.mean(f_vec))
        self._f_mean = mean_f
        y = f_vec - mean_f
        self._alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, y))
        self._x_w = x_w
        self._dirty = False

    def predict(
        self,
        x_query: NDArray[np.float64],
        qfi: NDArray[np.float64],
        *,
        max_dist: float | None = None,
    ) -> tuple[float, float]:
        """Predict the objective's mean and standard deviation at ``x_query``.

        Args:
            x_query: Point to predict at.
            qfi: Quantum Fisher Information matrix ``F`` at the current
                center, defining the metric all distances are measured
                in (see module docstring for why Euclidean was not
                sufficient).
            max_dist: If given, also return ``(nan, inf)`` when
                ``x_query``'s nearest recorded point is farther than this
                QFI-metric distance away, rather than trusting the fitted
                length scale to have correctly captured the objective's
                local behavior that far out. Typically the current
                trust-region radius ``delta``, matching what a distance
                of ``delta`` already means everywhere else in ``qfi_tr``.

        Returns:
            ``(mean, std)``. If fewer than :attr:`min_points` observations
            have been recorded, or ``max_dist`` rejects the query, returns
            ``(nan, inf)`` so callers treat the prediction as maximally
            uncertain rather than trusting a degenerate or unsupported fit.
        """
        if self.n_points < self.min_points:
            return float("nan"), float("inf")

        self._refresh(qfi)
        # _refresh populates these whenever there are points to fit, which is
        # guaranteed here by the n_points >= min_points check above.
        assert self._length_scale is not None
        assert self._chol is not None
        assert self._alpha is not None

        x_q = np.asarray(x_query, dtype=np.float64).reshape(1, -1)
        x_q_w = _whiten(x_q, qfi)
        sq_dists_qx = self._pairwise_sq_dists_whitened(x_q_w, self._x_w)

        if max_dist is not None and float(np.min(sq_dists_qx)) > max_dist**2:
            return float("nan"), float("inf")

        k_qx = self._kernel(sq_dists_qx, self._length_scale)[0]

        mean = self._f_mean + float(k_qx @ self._alpha)

        v = np.linalg.solve(self._chol, k_qx)
        k_qq = 1.0
        var = max(k_qq - float(v @ v), 0.0)
        std = float(np.sqrt(var))
        return mean, std
