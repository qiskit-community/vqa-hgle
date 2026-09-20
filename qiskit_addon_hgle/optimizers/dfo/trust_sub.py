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

"""Trust region subproblem solver for DFO.

This module solves the trust-region subproblem that arises in derivative-free
optimization using eigenvalue decomposition.

Original implementation by Anahita Hassanzadeh (The Climate Corporation).
Based on: A.R. Conn, K. Scheinberg, and L.N. Vicente.
          Introduction to Derivative-Free Optimization. SIAM, 2009.

License: BSD-3-Clause
Copyright (c) 2016, The Climate Corporation
"""

from functools import reduce

import numpy as np
from scipy import linalg as LA
from scipy.sparse import csr_matrix


def _secular_eqn(lambda_0, eigval, alpha, delta):
    """Evaluate the secular equation at a set of points.

    The secular equation is used to find the Lagrange multiplier
    for the trust-region constraint.

    Args:
        lambda_0: Points at which to evaluate (array).
        eigval: Eigenvalues of the Hessian.
        alpha: Coefficients from eigenvector projection.
        delta: Trust region radius.

    Returns:
        Value of the secular equation at lambda_0.
    """
    m = lambda_0.size
    n = len(eigval)
    unn = np.ones((n, 1))
    unm = np.ones((m, 1))
    M = np.dot(eigval, unm.T) + np.dot(unn, lambda_0.T)
    MC = M.copy()
    MM = np.dot(alpha, unm.T)
    M[M != 0.0] = MM[M != 0.0] / M[M != 0.0]
    M[MC == 0.0] = np.inf * np.ones(MC[MC == 0.0].size)
    M = M * M
    value = np.sqrt(unm / np.dot(M.T, unn))

    if len(value[np.where(value == np.inf)]):
        inf_arg = np.where(value == np.inf)
        value[inf_arg] = np.zeros((len(value[inf_arg]), 1))

    value = (1.0 / delta) * unm - value

    return value


def _secular_scalar(x, eigval, alpha, delta):
    """Evaluate secular equation at a single scalar point."""
    return float(_secular_eqn(np.array([[x]]), eigval, alpha, delta).item())


def rfzero(x, itbnd, eigval, alpha, delta, tol):
    """Find zero of secular equation to the right of starting point.

    Modified version of MATLAB's fzero to ensure searching rightward.

    Args:
        x: Starting point (scalar).
        itbnd: Maximum iterations.
        eigval: Eigenvalues of the Hessian.
        alpha: Coefficients from eigenvector projection.
        delta: Trust region radius.
        tol: Convergence tolerance.

    Returns:
        Tuple of (zero location, bracket endpoint, iteration count).
    """
    itfun = 0

    if x != 0.0:
        dx = abs(x) / 2
    else:
        dx = 0.5

    a = x
    c = a
    fa = _secular_scalar(a, eigval, alpha, delta)
    itfun += 1

    b = x + 1
    fb = _secular_scalar(b, eigval, alpha, delta)
    itfun += 1

    # Find change of sign
    while (fa > 0) == (fb > 0):
        dx = 2 * dx
        if (fa > 0) != (fb > 0):
            break
        b = x + dx
        fb = _secular_scalar(b, eigval, alpha, delta)
        itfun += 1
        if itfun > itbnd:
            break

    fc = fb
    d = b - a
    e = d

    # Main loop
    while fb != 0:
        if (fb > 0) == (fc > 0):
            c = a
            fc = fa
            d = b - a
            e = d

        if abs(fc) < abs(fb):
            a = b
            b = c
            c = a
            fa = fb
            fb = fc
            fc = fa

        if itfun > itbnd:
            break

        m = 0.5 * (c - b)
        rel_tol = 2.0 * tol * max(abs(b), 1.0)

        if (abs(m) <= rel_tol) or (abs(fb) < tol):
            break

        if (abs(e) < rel_tol) or (abs(fa) <= abs(fb)):
            d = e = m
        else:
            s = fb / fa
            if a == c:
                p = 2.0 * m * s
                q = 1.0 - s
            else:
                q = fa / fc
                r = fb / fc
                p = s * (2.0 * m * q * (q - r) - (b - a) * (r - 1.0))
                q = (q - 1.0) * (r - 1.0) * (s - 1.0)
            if p > 0:
                q = -q
            else:
                p = -p
            if (2.0 * p < 3.0 * m * q - abs(rel_tol * q)) and (
                p < abs(0.5 * e * q)
            ):
                e = d
                d = p / q
            else:
                d = m
                e = m

        a = b
        fa = fb
        if abs(d) > rel_tol:
            b = b + d
        else:
            if b > c:
                b = b - rel_tol
            else:
                b = b + rel_tol

        fb = _secular_scalar(b, eigval, alpha, delta)
        itfun += 1

    return (b, c, itfun)


def _compute_step(alpha, eigval, coeff, V, lam):
    """Compute step from eigenvalue decomposition components.

    Args:
        alpha: Projected gradient coefficients.
        eigval: Eigenvalues.
        coeff: Coefficient array to fill.
        V: Eigenvector matrix.
        lam: Shifted eigenvalues (eigval + lambda).

    Returns:
        Tuple of (coefficients, step, step norm, shifted eigenvalues).
    """
    w = eigval + lam
    arg1 = np.logical_and(w == 0, alpha == 0)
    arg2 = np.logical_and(w == 0, alpha != 0)
    coeff[w != 0] = alpha[w != 0] / w[w != 0]
    coeff[arg1] = 0
    coeff[arg2] = np.inf
    coeff[np.isnan(coeff)] = 0
    s = np.dot(V, coeff)
    nrms = LA.norm(s)
    return (coeff, s, nrms, w)


def trust_sub(g, H, delta):
    """Solve the trust-region subproblem.

    Minimizes the quadratic model subject to trust-region constraint:
        min  g.T @ s + 0.5 * s.T @ H @ s
        s.t. ||s|| <= delta

    Uses eigenvalue decomposition to handle indefinite Hessians properly.

    Args:
        g: Gradient vector (n,).
        H: Hessian matrix (n x n), can be indefinite.
        delta: Trust region radius.

    Returns:
        Tuple of (s, val) where:
        - s: Optimal step vector (n, 1).
        - val: Predicted reduction in objective.
    """
    tol = 1e-11
    tol_seqeq = 1e-7
    key = 0
    itbnd = 50
    lambda_0 = 0
    s_factor = 0.8
    b_factor = 1.2
    n = len(g)
    coeff = np.zeros((n, 1))

    # Ensure g is column vector
    if g.ndim == 1:
        g = g.reshape(-1, 1)

    # Convert H to dense matrix if sparse
    if hasattr(H, "toarray"):
        H = H.toarray()
    elif isinstance(H, csr_matrix):
        H = H.todense()
        H = np.squeeze(np.asarray(H))

    # Symmetrize H
    H = 0.5 * (H + H.T)

    # Eigenvalue decomposition
    D, V = LA.eigh(H)
    eigval = D.reshape(-1, 1)

    # Find minimum eigenvalue
    jmin = np.argmin(eigval)
    mineig = np.amin(eigval)

    # Project gradient onto eigenvectors
    alpha = np.dot(-V.T, g)
    sig = np.sign(alpha[jmin]) + (alpha[jmin] == 0).astype(float)
    if hasattr(sig, "__len__"):
        sig = sig[0]

    # Positive semi-definite case
    if mineig > 0:
        lambda_0 = 0
        coeff = alpha / eigval
        s = np.dot(V, coeff)
        nrms = LA.norm(s)
        if nrms < b_factor * delta:
            key = 1
        else:
            laminit = 0.0
    else:
        laminit = float(-mineig)

    # Indefinite case
    if key == 0:
        laminit_arr = np.array([[laminit]])
        if _secular_eqn(laminit_arr, eigval, alpha, delta) > 0:
            b, c, count = rfzero(
                laminit, itbnd, eigval, alpha, delta, tol
            )

            if abs(_secular_eqn(np.array([[b]]), eigval, alpha, delta)) <= tol_seqeq:
                lambda_0 = b
                key = 2
                lam = lambda_0 * np.ones((n, 1))
                coeff, s, nrms, w = _compute_step(alpha, eigval, coeff, V, lam)

                if nrms > b_factor * delta or nrms < s_factor * delta:
                    key = 5
                    lambda_0 = -mineig
            else:
                key = 3
                lambda_0 = -mineig
        else:
            key = 4
            lambda_0 = -mineig

        lam = lambda_0 * np.ones((n, 1))

        if key > 2:
            eps_threshold = 10 * np.finfo(float).eps * np.maximum(
                np.abs(eigval), np.ones((n, 1))
            )
            arg = np.abs(eigval + lam) < eps_threshold
            alpha[arg] = 0.0

        coeff, s, nrms, w = _compute_step(alpha, eigval, coeff, V, lam)

        if key > 2 and nrms < s_factor * delta:
            beta = np.sqrt(delta**2 - nrms**2)
            s = s + beta * sig * V[:, jmin].reshape(n, 1)

        if key > 2 and nrms > b_factor * delta:
            b, c, count = rfzero(
                laminit, itbnd, eigval, alpha, delta, tol
            )
            lambda_0 = b
            lam = lambda_0 * np.ones((n, 1))
            coeff, s, nrms, w = _compute_step(alpha, eigval, coeff, V, lam)

    # Compute predicted reduction
    s_flat = s.flatten()
    g_flat = g.flatten()
    val = float(np.dot(g_flat, s_flat) + 0.5 * np.dot(s_flat, H @ s_flat))

    return (s_flat, val)
