import math

from gks2_o3.src.finite_beta_hunt import finite_cases, finite_moments, independent_moments
from src.triangle_enclosure import triangle_enclosures


def test_reduced_geometry_matches_rational_triangle():
    triangle = next(c for c in finite_cases() if c.case_id == "finite-triangle-adjacent")
    ks = ("1/2", "3/4", "5/4")
    bounds = triangle_enclosures(ks, 18)
    k = (0.5, 0.75, 1.25)
    for flip in (False, True):
        actual = finite_moments(triangle, 1., k, nodes=20, alternate=flip)
        for field, key in (("dot_dot", "dot"), ("zz_zz", "z")):
            midpoint = float(sum(bounds[key])/2)
            assert abs(actual[field]["covariance"] - midpoint) < 8e-15


def test_wheel_fourier_against_conditional_geometry():
    wheel = next(c for c in finite_cases() if c.case_id == "finite-W4-spokes")
    couplings = [1 / (1 + i % 3) for i in range(len(wheel.edges))]
    x = finite_moments(wheel, .4, couplings, nodes=16)
    y = independent_moments(wheel, .4, couplings, order=6, modes=4)
    for field in ("dot_dot", "zz_zz"):
        for key in ("mean_a", "mean_b", "mean_ab", "covariance"):
            assert abs(x[field][key] - float(y[field][key])) < 2e-9
        assert x[field]["covariance"] > 0


def test_wheel_reduces_to_independent_spokes():
    wheel = next(c for c in finite_cases() if c.case_id == "finite-W4-spokes")
    couplings = [1.0 if 0 in edge else 0.0 for edge in wheel.edges]
    x = finite_moments(wheel, 1., couplings, nodes=16)
    assert abs(x["dot_dot"]["covariance"]) < 2e-14
    assert abs(x["zz_zz"]["covariance"] - 4/45*(1/math.tanh(1)-1)**2) < 2e-14
