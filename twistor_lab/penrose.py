r"""The Penrose transform, computed as a contour integral and checked exactly.

For a twistor function *f* homogeneous of degree :math:`2h - 2`, the Penrose
transform (book, Thms 19.1–19.2) restricts *f* to the line :math:`L_x` and integrates
over :math:`\mathbb{CP}^1`. With Čech representatives the integral is a contour
integral, and residues compute it (book, Ch. 20):

.. math::

    h = 0: \quad \Phi(x) = \frac{1}{2\pi i}\oint \langle\lambda\, d\lambda\rangle\, f(x\lambda, \lambda),
    \qquad
    h = -\tfrac12: \quad \phi_\alpha(x) = \frac{1}{2\pi i}\oint \langle\lambda\, d\lambda\rangle\, \lambda_\alpha f(x\lambda, \lambda).

The test functions are built from two dual twistors :math:`A = (a^\alpha, \tilde a_{\dot\alpha})`
and :math:`B`. On the line of *x*, :math:`A\cdot Z = \langle u(x)\, \lambda\rangle`-type linear
forms :math:`u_\alpha(x) = a_\alpha + x_\alpha{}^{\dot\alpha}\tilde a_{\dot\alpha}`, so

* :math:`f = 1/\big((A\cdot Z)(B\cdot Z)\big)` has degree −2 (helicity 0), and its
  transform is :math:`\Phi = 1/(u_0 v_1 - u_1 v_0)`. The denominator is a quadratic
  polynomial in *x* whose quadratic part is :math:`[\tilde a \tilde b]\det x`, which is
  why Φ is a solution of the wave equation of the form :math:`1/(x-y)^2`;
* :math:`f = 1/\big((A\cdot Z)(B\cdot Z)^2\big)` has degree −3 (helicity −1/2), and its
  transform solves the Weyl (neutrino) equation :math:`\partial^{\alpha\dot\alpha}\phi_\alpha = 0`.

Numerically, the contour integral uses the trapezoidal rule on a circle, which
converges geometrically for analytic periodic integrands. Symbolically (SymPy),
the field equations are verified exactly.
"""

from __future__ import annotations

import numpy as np
import sympy as sp


def _linear_forms(X, A, B):
    a, at = np.asarray(A[:2], complex), np.asarray(A[2:], complex)
    b, bt = np.asarray(B[:2], complex), np.asarray(B[2:], complex)
    return a + X @ at, b + X @ bt


def contour_integral(g, center: complex, radius: float, n: int = 64) -> complex:
    r""":math:`\frac{1}{2\pi i}\oint_{|\zeta - c| = r} g(\zeta)\, d\zeta` by the trapezoidal rule."""
    theta = 2 * np.pi * np.arange(n) / n
    zeta = center + radius * np.exp(1j * theta)
    dzeta = 1j * radius * np.exp(1j * theta)
    return np.mean(g(zeta) * dzeta) / 1j


def scalar_field_numeric(X, A, B, n: int = 64) -> complex:
    r"""Helicity-0 Penrose transform of :math:`1/((A\cdot Z)(B\cdot Z))` at *x*.

    Affine coordinate :math:`\lambda = (1, \zeta)`, so :math:`\langle\lambda\, d\lambda\rangle = d\zeta`.
    The contour encircles only the zero of :math:`u\cdot\lambda`.
    """
    u, v = _linear_forms(X, A, B)
    zu, zv = -u[0] / u[1], -v[0] / v[1]
    r = abs(zu - zv) / 2
    g = lambda z: 1 / ((u[0] + u[1] * z) * (v[0] + v[1] * z))
    return contour_integral(g, zu, r, n)


def scalar_field_exact(X, A, B) -> complex:
    """Closed form of :func:`scalar_field_numeric`: the residue at the zero of u·λ."""
    u, v = _linear_forms(X, A, B)
    return 1 / (u[1] * v[0] - u[0] * v[1])


def neutrino_field_numeric(X, A, B, n: int = 64) -> np.ndarray:
    r"""Helicity −1/2 transform of :math:`1/((A\cdot Z)(B\cdot Z)^2)`, contour around the zero of u·λ."""
    u, v = _linear_forms(X, A, B)
    zu, zv = -u[0] / u[1], -v[0] / v[1]
    r = abs(zu - zv) / 2
    den = lambda z: (u[0] + u[1] * z) * (v[0] + v[1] * z) ** 2
    return np.array([contour_integral(lambda z: 1 / den(z), zu, r, n),
                     contour_integral(lambda z: z / den(z), zu, r, n)])


# --- exact symbolic verification ---------------------------------------------

x00, x01, x10, x11 = sp.symbols("x00 x01 x10 x11")
XSYM = sp.Matrix([[x00, x01], [x10, x11]])
_zeta = sp.symbols("zeta")


def _sym_forms(A, B):
    a, at = sp.Matrix(A[:2]), sp.Matrix(A[2:])
    b, bt = sp.Matrix(B[:2]), sp.Matrix(B[2:])
    return a + XSYM * at, b + XSYM * bt


def scalar_field_symbolic(A, B) -> sp.Expr:
    """Exact Φ(x) as a rational function of the four entries of x."""
    u, v = _sym_forms(A, B)
    f = 1 / ((u[0] + u[1] * _zeta) * (v[0] + v[1] * _zeta))
    return sp.simplify(sp.residue(f, _zeta, -u[0] / u[1]))


def neutrino_field_symbolic(A, B) -> tuple[sp.Expr, sp.Expr]:
    """Exact φ_α(x), the residue at the zero of u·λ."""
    u, v = _sym_forms(A, B)
    den = (u[0] + u[1] * _zeta) * (v[0] + v[1] * _zeta) ** 2
    z0 = -u[0] / u[1]
    return (sp.simplify(sp.residue(1 / den, _zeta, z0)),
            sp.simplify(sp.residue(_zeta / den, _zeta, z0)))


def d(field, a: int, ad: int) -> sp.Expr:
    r""":math:`\partial/\partial x^{\alpha\dot\alpha}`."""
    return sp.diff(field, XSYM[a, ad])


def wave_operator(field) -> sp.Expr:
    r"""Spinor form of the d'Alembertian: :math:`\det(\partial_{\alpha\dot\alpha})`, i.e. ``□/2``."""
    return sp.simplify(d(d(field, 0, 0), 1, 1) - d(d(field, 0, 1), 1, 0))


def weyl_operator(phi) -> tuple[sp.Expr, sp.Expr]:
    r""":math:`\varepsilon^{\alpha\beta}\partial_{\beta\dot\alpha}\phi_\alpha` for both values of :math:`\dot\alpha`."""
    return tuple(sp.simplify(d(phi[0], 1, ad) - d(phi[1], 0, ad)) for ad in (0, 1))
