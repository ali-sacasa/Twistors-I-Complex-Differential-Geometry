r"""Twistor space, the incidence relation, and the Klein correspondence.

A twistor is :math:`Z^A = (\mu^{\dot\alpha}, \lambda_\alpha) \in \mathbb{T} \cong \mathbb{C}^4`,
and projective twistor space is :math:`\mathbb{PT} \subset \mathbb{CP}^3`. The
**incidence relation**

.. math::  \mu^{\dot\alpha} = x^{\alpha\dot\alpha}\lambda_\alpha

sends a point :math:`x` of complexified space-time to a projective line
:math:`L_x \cong \mathbb{CP}^1 \subset \mathbb{PT}` (book, Thm 16.4), and a twistor to a
totally null α-plane (Thm 16.5). Its fundamental consequence (Thm 17.3):

    :math:`L_x \cap L_y \neq \emptyset \iff \det(x - y) = 0`, i.e. *x* and *y* are null separated.

Lines of :math:`\mathbb{CP}^3` are points of the **Klein quadric**: the bi-twistor
:math:`X^{AB} = Z_1^{[A}Z_2^{B]}` satisfies :math:`\varepsilon_{ABCD}X^{AB}X^{CD} = 0`,
and two lines meet iff :math:`\varepsilon_{ABCD}X^{AB}Y^{CD} = 0` (Thm 17.4, Cor 17.5).
"""

from __future__ import annotations

import itertools

import numpy as np

from .spinors import bracket


def twistor(mu, lam) -> np.ndarray:
    """Assemble Z = (mu, lambda) ∈ C⁴."""
    return np.concatenate([np.asarray(mu, dtype=complex), np.asarray(lam, dtype=complex)])


def incident_twistor(X, lam) -> np.ndarray:
    r"""The point of :math:`L_x` over the spinor :math:`\lambda`: :math:`(x^{\alpha\dot\alpha}\lambda_\alpha, \lambda_\alpha)`."""
    lam = np.asarray(lam, dtype=complex)
    return twistor(X.T @ lam, lam)


def line(X) -> np.ndarray:
    r"""A 4×2 basis of the 2-plane in :math:`\mathbb{C}^4` whose projectivisation is :math:`L_x`."""
    return np.column_stack([incident_twistor(X, [1, 0]), incident_twistor(X, [0, 1])])


def is_incident(Z, X, tol=1e-10) -> bool:
    """Does the twistor Z lie on the line of x?"""
    mu, lam = Z[:2], Z[2:]
    return np.linalg.norm(mu - X.T @ lam) <= tol * max(1.0, np.linalg.norm(Z))


def lines_meet_det(X, Y) -> complex:
    r"""det of the 4×4 matrix of two lines: zero iff the lines meet.

    Equals :math:`\varepsilon_{ABCD} Z_1^A Z_2^B W_1^C W_2^D`, and for lines of
    space-time points it equals :math:`\det(x - y)` (up to sign).
    """
    return np.linalg.det(np.column_stack([line(X), line(Y)]))


# --- the Klein quadric -------------------------------------------------------

def _levi_civita4() -> np.ndarray:
    e = np.zeros((4, 4, 4, 4))
    for p in itertools.permutations(range(4)):
        inv = sum(1 for i, j in itertools.combinations(range(4), 2) if p[i] > p[j])
        e[p] = (-1) ** inv
    return e


LEVI_CIVITA_4 = _levi_civita4()


def bitwistor(Z1, Z2) -> np.ndarray:
    r"""Skew bi-twistor :math:`X^{AB} = Z_1^A Z_2^B - Z_2^A Z_1^B` (Plücker coordinates of the line)."""
    return np.outer(Z1, Z2) - np.outer(Z2, Z1)


def klein_form(X, Y) -> complex:
    r""":math:`\varepsilon_{ABCD} X^{AB} Y^{CD}`: the conformal structure on the Klein quadric."""
    return np.einsum("abcd,ab,cd->", LEVI_CIVITA_4, X, Y)


def point_bitwistor(X) -> np.ndarray:
    """Bi-twistor of the line of a space-time point x."""
    L = line(X)
    return bitwistor(L[:, 0], L[:, 1])


# --- the twistor at infinity ------------------------------------------------

#: Infinity twistor for Minkowski space: I_AB X^AB = <λ1 λ2> (book, Def 18.5).
INFINITY_TWISTOR = np.zeros((4, 4), dtype=complex)
INFINITY_TWISTOR[2, 3], INFINITY_TWISTOR[3, 2] = 0.5, -0.5


def infinity_pairing(Xab) -> complex:
    r""":math:`I_{AB}X^{AB}`; vanishes exactly for lines meeting the line at infinity."""
    return np.einsum("ab,ab->", INFINITY_TWISTOR, Xab)


def lambda_bracket_of_line(Z1, Z2) -> complex:
    return bracket(Z1[2:], Z2[2:])
