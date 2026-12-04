import numpy as np
import pytest
import sympy as sp

from twistor_lab import euclidean as E
from twistor_lab import incidence as I
from twistor_lab import penrose as P
from twistor_lab import spinors as S

rng = np.random.default_rng(1967)  # Penrose, "Twistor algebra"


def cvec(n):
    return rng.normal(size=n) + 1j * rng.normal(size=n)


def cmat():
    return rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))


def null_matrix():
    return np.outer(cvec(2), cvec(2))  # rank one = null vector


# --- spinors ----------------------------------------------------------------

def test_interval_is_minkowski():
    t, x, y, z = rng.normal(size=4)
    assert np.isclose(S.interval(S.minkowski_to_spinor(t, x, y, z)), t**2 - x**2 - y**2 - z**2)


def test_euclidean_determinant_is_norm_squared():
    v = rng.normal(size=4)
    X = S.euclidean_to_spinor(*v)
    assert np.isclose(np.linalg.det(X), v @ v)
    assert np.allclose(S.spinor_to_euclidean(X), v)


def test_hat_is_quaternionic():
    lam = cvec(2)
    assert np.allclose(S.hat(S.hat(lam)), -lam)          # j² = −1
    assert np.isclose(S.bracket(lam, S.hat(lam)), np.vdot(lam, lam))  # <λ λ̂> = |λ|² > 0


# --- incidence: points are lines, null separation is intersection ----------

def test_line_is_a_projective_line_of_incident_twistors():
    X = cmat()
    L = I.line(X)
    assert np.linalg.matrix_rank(L) == 2
    for c in rng.normal(size=(5, 2)):
        assert I.is_incident(L @ c, X)


@pytest.mark.parametrize("trial", range(20))
def test_lines_meet_iff_null_separated(trial):
    X = cmat()
    Y_null = X + null_matrix()
    Y_generic = X + cmat()
    assert abs(I.lines_meet_det(X, Y_null)) < 1e-10
    assert abs(I.lines_meet_det(X, Y_generic)) > 1e-6
    # quantitatively: the 4×4 determinant equals det(x − y)
    assert np.isclose(abs(I.lines_meet_det(X, Y_generic)), abs(np.linalg.det(X - Y_generic)))


def test_alpha_plane():
    # all points incident with a fixed twistor differ by null vectors λ λ̃ with λ fixed
    lam, X = cvec(2), cmat()
    Z = I.incident_twistor(X, lam)
    lam_up = np.array([-lam[1], lam[0]])  # λ^α with ε: λ^α λ_α = 0
    for _ in range(5):
        Y = X + np.outer(lam_up, cvec(2))
        assert I.is_incident(Z, Y)
        assert abs(np.linalg.det(Y - X)) < 1e-12


# --- Klein quadric -----------------------------------------------------------

def test_klein_quadric_and_incidence():
    Z1, Z2, W1, W2 = (cvec(4) for _ in range(4))
    Xab, Yab = I.bitwistor(Z1, Z2), I.bitwistor(W1, W2)
    assert abs(I.klein_form(Xab, Xab)) < 1e-10                    # decomposable ⇒ on the quadric
    # ε_ABCD X^AB Y^CD = 4 det[Z1 Z2 W1 W2]
    assert np.isclose(I.klein_form(Xab, Yab), 4 * np.linalg.det(np.column_stack([Z1, Z2, W1, W2])))
    M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    generic = M - M.T
    assert abs(I.klein_form(generic, generic)) > 1e-6             # not every skew tensor is a line


def test_infinity_twistor():
    X = cmat()
    L = I.line(X)
    Xab = I.bitwistor(L[:, 0], L[:, 1])
    assert np.isclose(I.infinity_pairing(Xab), I.lambda_bracket_of_line(L[:, 0], L[:, 1]))
    assert abs(I.klein_form(I.INFINITY_TWISTOR, I.INFINITY_TWISTOR)) < 1e-15  # I is itself a line


# --- Euclidean twistor fibration --------------------------------------------

def test_sigma_is_a_fixed_point_free_antiholomorphic_involution():
    Z = cvec(4)
    assert np.allclose(E.sigma(E.sigma(Z)), -Z)
    # no fixed points on CP³: σ(Z) is never proportional to Z
    M = np.column_stack([Z, E.sigma(Z)])
    assert np.linalg.matrix_rank(M) == 2


def test_sigma_preserves_real_lines():
    v = rng.normal(size=4)
    X = S.euclidean_to_spinor(*v)
    Z = I.incident_twistor(X, cvec(2))
    assert I.is_incident(E.sigma(Z), X)


@pytest.mark.parametrize("trial", range(10))
def test_fibration_is_well_defined_and_constant_on_fibres(trial):
    v = rng.normal(size=4)
    pts = E.fibre(v, n=8)
    images = [E.twistor_fibration(c * Z) for Z, c in zip(pts, cvec(8))]
    expected = E.stereographic_to_s4(v)
    for p in images:
        assert np.allclose(p, expected)
        assert np.isclose(p @ p, 1.0)


def test_generic_twistor_lies_over_a_real_point():
    Z = cvec(4)
    X = E.fibration_point(Z)
    # X is quaternionic (a real point of R⁴) and Z is incident with it
    assert np.allclose(X, S.euclidean_to_spinor(*S.spinor_to_euclidean(X)))
    assert I.is_incident(Z, X)


def test_line_at_infinity_goes_to_north_pole():
    assert np.allclose(E.twistor_fibration(np.array([1, 2j, 0, 0])), [0, 0, 0, 0, 1])


# --- Penrose transform --------------------------------------------------------

A_SYM = [1, 2, sp.Rational(1, 2), -1]
B_SYM = [3, -1, 1, 2]
A_NUM = np.array(A_SYM, dtype=float).astype(complex)
B_NUM = np.array(B_SYM, dtype=float).astype(complex)


def test_contour_integral_matches_residue():
    for _ in range(10):
        X = cmat()
        assert np.isclose(P.scalar_field_numeric(X, A_NUM, B_NUM, n=128),
                          P.scalar_field_exact(X, A_NUM, B_NUM), rtol=1e-10)


def test_trapezoid_on_the_contour_converges_geometrically():
    X = cmat()
    exact = P.scalar_field_exact(X, A_NUM, B_NUM)
    errs = [abs(P.scalar_field_numeric(X, A_NUM, B_NUM, n) - exact) for n in (8, 16, 32)]
    assert errs[1] < 0.1 * errs[0] and errs[2] < 1e-3 * errs[1] + 1e-14


def test_scalar_transform_solves_the_wave_equation_exactly():
    phi = P.scalar_field_symbolic(A_SYM, B_SYM)
    assert P.wave_operator(phi) == 0


def test_scalar_transform_is_inverse_interval():
    # Φ = c / ([ã b̃] det(x − y)) for a point y: its denominator is quadratic with
    # quadratic part proportional to det x
    phi = P.scalar_field_symbolic(A_SYM, B_SYM)
    den = sp.expand(sp.denom(sp.together(phi)))
    quad = sum(t for t in den.as_ordered_terms() if sp.Poly(t, *P.XSYM).total_degree() == 2)
    ratio = sp.simplify(quad / (P.XSYM.det()))
    assert ratio.free_symbols == set()


def test_neutrino_transform_solves_the_weyl_equation_exactly():
    phi = P.neutrino_field_symbolic(A_SYM, B_SYM)
    assert P.weyl_operator(phi) == (0, 0)
    # and it is not identically zero
    assert sp.simplify(phi[0]) != 0


def test_neutrino_numeric_matches_symbolic():
    phi = P.neutrino_field_symbolic(A_SYM, B_SYM)
    X = cmat()
    subs = {P.XSYM[i, j]: X[i, j] for i in range(2) for j in range(2)}
    exact = np.array([complex(c.evalf(subs=subs)) for c in phi])
    assert np.allclose(P.neutrino_field_numeric(X, A_NUM, B_NUM, n=128), exact, rtol=1e-9)


def test_each_neutrino_component_also_solves_the_wave_equation():
    # first-order Weyl equation ⇒ second-order wave equation, component by component
    phi = P.neutrino_field_symbolic(A_SYM, B_SYM)
    assert P.wave_operator(phi[0]) == 0 and P.wave_operator(phi[1]) == 0
