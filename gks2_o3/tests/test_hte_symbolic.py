from fractions import Fraction as Q

import mpmath as mp
import pytest
import sympy as sp
from sympy.physics.wigner import wigner_3j

from gks2_o3.src.hte_exact import (
    Observable, _fusion, bond_covariances, covariance_hte, wigner_3j_exact,
)


@pytest.mark.parametrize("args", [
    (0, 1, 1, 0, -1, 1), (1, 1, 0, 1, -1, 0), (1, 1, 1, 0, 0, 0),
    (2, 1, 3, -2, 0, 2), (3, 2, 3, 1, -2, 1), (2, 2, 2, 0, 0, 0),
    (1, 1, 4, 0, 0, 0), (2, 1, 2, 2, 1, 0),
])
def test_signed_racah_radical_against_sympy(args):
    c, r = wigner_3j_exact(*args)
    assert sp.simplify(sp.Rational(c) * sp.sqrt(sp.Rational(r)) - wigner_3j(*args)) == 0


@pytest.mark.parametrize("ell,m,q", [(0, 0, 1), (1, 1, -1), (2, -2, 1), (3, 1, 0)])
def test_fusion_as_associated_legendre_polynomial_identity(ell, m, q):
    x = sp.Symbol("x", real=True)
    P = sp.assoc_legendre
    # exp(i*(m+q)*phi) is common to both sides, so phi=0 suffices.
    lhs = P(ell, m, x) * P(1, q, x)
    rhs = sum(sp.Rational(_fusion(ell, m, q, out)) * P(out, m + q, x)
              for out in range(abs(ell - 1), ell + 2, 2) if abs(m + q) <= out)
    assert sp.simplify(lhs - rhs) == 0


@pytest.mark.parametrize("first,second", [
    ((0, 1), (0, 1)), ((0, 1), (1, 2)), ((0, 1), (2, 3)), ((0, 0), (0, 1)),
])
def test_fourth_rank_rotation_identity_including_coincident_indices(first, second):
    i, j = first
    k, l = second
    edges = [(0, 1), (1, 2, "2/3"), (2, 3), (3, 0, "1/2")]
    rows = bond_covariances(4, edges, first, second, 2, method="harmonic")
    pairings = [((i, j), (k, l)), ((i, k), (j, l)), ((i, l), (j, k))]
    traces = [covariance_hte(4, edges, Observable(dots=(a,)), Observable(dots=(b,)),
                             2, method="sphere") for a, b in pairings]
    for n in range(3):
        assert 15 * rows["zz_zz"]["N_AB"][n] == sum(row["N_AB"][n] for row in traces)
        assert 3 * rows["zz_zz"]["N_A"][n] == traces[0]["N_A"][n]
        assert 3 * rows["zz_zz"]["N_B"][n] == traces[0]["N_B"][n]


def test_symbolic_single_bond_exact_series():
    t = sp.Symbol("t")
    z = sp.sinh(t) / t
    mean = z.diff(t) / z
    dot = mean.diff(t)
    zz = (1 + 2 * z.diff(t, 2) / z) / 15 - mean**2 / 9
    rows = bond_covariances(2, [(0, 1)], (1, 0), (0, 1), 4, method="harmonic")
    for key, expr in (("dot_dot", dot), ("zz_zz", zz)):
        polynomial = sp.series(expr, t, 0, 5).removeO().expand()
        assert rows[key]["covariance"] == tuple(Q(polynomial.coeff(t, n)) for n in range(5))


def test_high_precision_independent_dimer_integration():
    rows = bond_covariances(2, [(0, 1)], (0, 1), (0, 1), 4, method="sphere")
    with mp.workdps(65):
        t = mp.mpf("0.0001")
        def raw(power):
            return mp.quad(lambda u: u**power * mp.exp(t*u), [-1, 1]) / 2
        z = raw(0)
        u, u2 = raw(1) / z, raw(2) / z
        targets = {"dot_dot": u2 - u**2, "zz_zz": (1 + 2*u2)/15 - u**2/9}
        for key, target in targets.items():
            p4 = sum((mp.mpf(c.numerator)/c.denominator) * t**n
                     for n, c in enumerate(rows[key]["covariance"]))
            # Even dimer covariance; next omitted term is of order t**6.
            assert abs(p4 - target) < t**6
