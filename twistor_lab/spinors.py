r"""Two-component spinors and the vector–spinor dictionary.

Conventions (Penrose–Rindler, Adamo):

* spinors :math:`\lambda_\alpha,\ \tilde\lambda_{\dot\alpha} \in \mathbb{C}^2`, with the
  SL(2, C)-invariant brackets :math:`\langle \lambda\kappa\rangle = \lambda_0\kappa_1 - \lambda_1\kappa_0`
  and :math:`[\tilde\lambda\tilde\kappa]` defined the same way;
* a point of complexified Minkowski space :math:`\mathbb{M}_\mathbb{C} \cong \mathbb{C}^4`
  is a 2×2 complex matrix :math:`x^{\alpha\dot\alpha}`; the metric is
  :math:`x \cdot x = 2\det x` (Lorentzian normalisation below), so null vectors are
  exactly the rank-one matrices :math:`x^{\alpha\dot\alpha} = \lambda^\alpha \tilde\lambda^{\dot\alpha}`.

Real slices are subsets of the 2×2 complex matrices:

* **Lorentzian** :math:`\mathbb{R}^{1,3}`: Hermitian matrices,
  :math:`\tfrac{1}{\sqrt2}\begin{pmatrix} t+z & x-iy\\ x+iy & t-z\end{pmatrix}`;
* **Euclidean** :math:`\mathbb{R}^4 \cong \mathbb{H}`: quaternionic matrices
  :math:`\begin{pmatrix} a & b\\ -\bar b & \bar a\end{pmatrix}`, with :math:`\det = |a|^2+|b|^2`.
"""

from __future__ import annotations

import numpy as np

EPS = np.array([[0, 1], [-1, 0]], dtype=complex)  # epsilon^{alpha beta}


def bracket(a, b) -> complex:
    r"""SL(2, C)-invariant skew form :math:`\langle a b \rangle = a_0 b_1 - a_1 b_0`."""
    return a[0] * b[1] - a[1] * b[0]


def minkowski_to_spinor(t, x, y, z) -> np.ndarray:
    """Hermitian 2×2 matrix of a real Lorentzian point; det = (t² − x² − y² − z²)/2."""
    return np.array([[t + z, x - 1j * y], [x + 1j * y, t - z]], dtype=complex) / np.sqrt(2)


def euclidean_to_spinor(x0, x1, x2, x3) -> np.ndarray:
    """Quaternionic 2×2 matrix of a point of R⁴ ≅ H; det = |x|²."""
    a, b = x0 + 1j * x1, x2 + 1j * x3
    return np.array([[a, b], [-np.conj(b), np.conj(a)]], dtype=complex)


def spinor_to_euclidean(X) -> np.ndarray:
    """Inverse of :func:`euclidean_to_spinor` (for a quaternionic matrix)."""
    a, b = X[0, 0], X[0, 1]
    return np.array([a.real, a.imag, b.real, b.imag])


def interval(X) -> complex:
    r"""The quadratic form of :math:`\mathbb{M}_\mathbb{C}`, normalised so that
    ``interval(minkowski_to_spinor(t, x, y, z)) == t² − x² − y² − z²``."""
    return 2 * np.linalg.det(X)


def hat(spinor) -> np.ndarray:
    r"""Euclidean (quaternionic) conjugation :math:`\hat\lambda = (-\bar\lambda_1, \bar\lambda_0)`.

    It is antilinear, has no non-zero fixed points, and squares to :math:`-1`:
    it is multiplication by the quaternion :math:`j`.
    """
    s = np.asarray(spinor)
    return np.array([-np.conj(s[1]), np.conj(s[0])])
