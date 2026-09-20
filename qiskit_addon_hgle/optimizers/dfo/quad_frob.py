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

"""Quadratic model construction with Frobenius norm minimization.

This module builds quadratic interpolation models for derivative-free
optimization. When the sample set is underdetermined, it minimizes
the Frobenius norm of the Hessian to obtain a unique model.

Original implementation by Anahita Hassanzadeh (The Climate Corporation).
Based on: A.R. Conn, K. Scheinberg, and L.N. Vicente.
          Introduction to Derivative-Free Optimization. SIAM, 2009.

License: BSD-3-Clause
Copyright (c) 2016, The Climate Corporation
"""

from functools import reduce

import numpy as np
from scipy import linalg as LA


def _compute_coeffs(W, tol_svd, b, option):
    """Compute model coefficients by solving linear system.

    Uses SVD to handle potentially ill-conditioned systems.

    Args:
        W: Coefficient matrix.
        tol_svd: Tolerance for singular value regularization.
        b: Right-hand side vector.
        option: 'partial' or 'full' for SVD computation.

    Returns:
        Solution vector (model coefficients).
    """
    if option == "partial":
        U, S, VT = LA.svd(W)
    else:
        U, S, VT = LA.svd(W, full_matrices=False)

    # Regularize small singular values
    indices = S < tol_svd
    S[indices] = tol_svd
    Sinv = np.diag(1 / S)
    V = VT.T

    # Solve via pseudoinverse
    lambda_0 = reduce(np.dot, [V, Sinv, U.T, b])
    return lambda_0


def quad_frob(X, F_values):
    """Build quadratic interpolation model with Frobenius norm minimization.

    Constructs a quadratic model of the form:
        m(s) = alpha + g.T @ s + 0.5 * s.T @ H @ s

    For underdetermined systems (m < (n+1)(n+2)/2 points), the model
    is built by minimizing the Frobenius norm of the Hessian subject
    to interpolation conditions. For determined/overdetermined systems,
    standard polynomial interpolation is used.

    Args:
        X: Sample points matrix (n x m) where n is dimension, m is number
           of points. First column should be the center point.
        F_values: Function values at sample points (m x 1).

    Returns:
        Tuple of (H, g) where:
        - H: Hessian matrix (n x n), symmetric.
        - g: Gradient vector (n x 1).
    """
    eps = np.finfo(float).eps
    tol_svd = eps**5

    # n = number of variables, m = number of points
    n, m = X.shape

    H = np.zeros((n, n))
    g = np.zeros((n, 1))

    # Ensure F_values is column vector
    if F_values.ndim == 1:
        F_values = F_values.reshape(-1, 1)

    # Shift points so first point is at origin
    Y = X - np.outer(X[:, 0], np.ones(m))

    if m < (n + 1) * (n + 2) / 2:
        # Underdetermined case: minimize Frobenius norm of Hessian
        # Solve KKT conditions (see Conn et al., page 81)
        b = np.vstack((F_values, np.zeros((n + 1, 1))))
        A = 0.5 * (np.dot(Y.T, Y) ** 2)

        # Build augmented system matrix W
        top = np.hstack((A, np.ones((m, 1)), Y.T))
        temp = np.vstack((np.ones((1, m)), Y))
        bottom = np.hstack((temp, np.zeros((n + 1, n + 1))))
        W = np.vstack((top, bottom))

        lambda_0 = _compute_coeffs(W, tol_svd, b, option="partial")

        # Extract gradient
        g = lambda_0[m + 1 :]

        # Build Hessian from coefficients
        H = np.zeros((n, n))
        for j in range(m):
            H = H + lambda_0[j] * np.outer(Y[:, j], Y[:, j])

    else:
        # Determined/overdetermined case: standard interpolation
        b = F_values
        phi_Q = np.array([])

        for i in range(m):
            y = Y[:, i : i + 1]  # Column vector
            aux_H = np.dot(y, y.T) - 0.5 * np.diag(np.squeeze(y**2))
            aux = np.array([])
            for j in range(n):
                aux = np.hstack((aux, aux_H[j:n, j]))
            phi_Q = np.vstack((phi_Q, aux)) if phi_Q.size else aux

        W = np.hstack((np.ones((m, 1)), Y.T))
        W = np.hstack((W, phi_Q))

        lambda_0 = _compute_coeffs(W, tol_svd, b, option="full")

        # Extract gradient
        g = lambda_0[1 : n + 1, :]

        # Build Hessian from upper triangular coefficients
        cont = n + 1
        H = np.zeros((n, n))
        for j in range(n):
            H[j:n, j] = lambda_0[cont : cont + n - j, :].reshape((n - j,))
            cont = cont + n - j

        # Make symmetric
        H = H + H.T - np.diag(np.diag(H))

    return (H, g)
