r"""The Euclidean real slice: the twistor fibration :math:`\mathbb{CP}^3 \to S^4 = \mathbb{HP}^1`.

On Euclidean :math:`\mathbb{R}^4 \cong \mathbb{H}` the quaternionic conjugation of
spinors extends to an antiholomorphic involution of twistor space,

.. math:: \sigma(\mu, \lambda) = (\hat\mu, \hat\lambda), \qquad \sigma^2 = -1,

with no fixed points on :math:`\mathbb{CP}^3` (book, Thm 18.1(ii)). Every twistor *Z*
lies on exactly one σ-invariant ("real") line: the line through *Z* and σ(*Z*). That
line is :math:`L_x` for a unique real point :math:`x \in \mathbb{R}^4 \cup \{\infty\} = S^4`,
which gives the twistor fibration

.. math:: \pi : \mathbb{CP}^3 \longrightarrow S^4, \qquad \text{fibre} \cong \mathbb{CP}^1

(book, Thm 16.6): forget the complex structure of :math:`\mathbb{C}^4` and keep the
quaternionic one of :math:`\mathbb{H}^2`.
"""

from __future__ import annotations

import numpy as np

from .incidence import incident_twistor
from .spinors import hat, spinor_to_euclidean


def sigma(Z) -> np.ndarray:
    """Antiholomorphic involution of twistor space (quaternionic structure j)."""
    Z = np.asarray(Z, dtype=complex)
    return np.concatenate([hat(Z[:2]), hat(Z[2:])])


def fibration_point(Z) -> np.ndarray | None:
    r"""The real point :math:`x \in \mathbb{R}^4` whose line contains *Z*, as a 2×2 spinor matrix.

    Solves the incidence relation for *Z* and σ(*Z*) at once:
    :math:`x^T [\lambda\ \hat\lambda] = [\mu\ \hat\mu]`. The matrix :math:`[\lambda\ \hat\lambda]`
    has determinant :math:`|\lambda_0|^2 + |\lambda_1|^2`, so it is invertible
    unless :math:`\lambda = 0`, i.e. unless *Z* lies on the line over the point at infinity.
    Returns ``None`` there.
    """
    Z = np.asarray(Z, dtype=complex)
    mu, lam = Z[:2], Z[2:]
    if np.linalg.norm(lam) < 1e-14 * np.linalg.norm(Z):
        return None
    lam_mat = np.column_stack([lam, hat(lam)])
    mu_mat = np.column_stack([mu, hat(mu)])
    Xt = mu_mat @ np.linalg.inv(lam_mat)
    return Xt.T


def stereographic_to_s4(x: np.ndarray | None) -> np.ndarray:
    """Inverse stereographic projection R⁴ ∪ {∞} → S⁴ ⊂ R⁵ (∞ ↦ north pole)."""
    if x is None:
        return np.array([0, 0, 0, 0, 1.0])
    r2 = float(x @ x)
    return np.concatenate([2 * x, [r2 - 1]]) / (1 + r2)


def twistor_fibration(Z) -> np.ndarray:
    r"""The fibration map :math:`\pi: \mathbb{CP}^3 \to S^4 \subset \mathbb{R}^5`."""
    X = fibration_point(Z)
    return stereographic_to_s4(None if X is None else spinor_to_euclidean(X))


def fibre(x_euclidean, n: int = 64) -> np.ndarray:
    r"""*n* points of the fibre :math:`\pi^{-1}(x) \cong \mathbb{CP}^1` over a point of R⁴."""
    from .spinors import euclidean_to_spinor

    X = euclidean_to_spinor(*x_euclidean)
    rng = np.random.default_rng(0)
    lams = rng.normal(size=(n, 2)) + 1j * rng.normal(size=(n, 2))
    return np.array([incident_twistor(X, lam) for lam in lams])
