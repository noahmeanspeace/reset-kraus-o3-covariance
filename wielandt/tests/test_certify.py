from copy import deepcopy
from fractions import Fraction
import json

import mpmath as mp
import pytest

from wielandt import (certify, exact_span, modular_screen, reset_pair, residuals,
                      sanz_pair, verify_certificate)


def test_rational_map_uses_original_amplitudes():
    x, b = sanz_pair(2)
    kraus = [[[Fraction(z, den) for z in row] for row in a]
             for a, den in [(x, 2), (b, 3)]]
    cert = json.loads(json.dumps(certify(kraus, 2)))
    assert verify_certificate(cert)
    # Raw map restricts on diagonals to [[0,1/4],[1/4,1/9]].
    assert list(map(Fraction, cert["perron"]["poly"])) == [Fraction(-1,16), Fraction(-1,9), 1]
    vals = residuals(cert, 75)
    with mp.workdps(75):
        r = mp.mpf(vals["rho"])
        assert abs(r*r-r/9-mp.mpf(1)/16) < mp.mpf("1e-70")
        assert max(mp.mpf(vals[k]) for k in ("tp","stationary","left_relative","right_relative")) < mp.mpf("1e-70")


def test_rational_pf_and_already_tp_map():
    # Weighted copies of identity and all matrix units. The rational Kraus
    # amplitudes 1/3 for I and 2/3 for each unit give sum K^T K = I.
    matrices = [[["1/3", 0], [0, "1/3"]]]
    for i in range(2):
        for j in range(2):
            a = [[0,0], [0,0]]
            a[i][j] = "2/3"
            matrices.append(a)
    cert = certify(matrices, 1)
    assert cert["span"]["index"] == 1
    pf = cert["perron"]
    assert list(map(Fraction, pf["poly"])) == [-1, 1]
    assert verify_certificate(cert)
    assert mp.mpf(residuals(cert)["rho"]) == 1


def test_bad_prime_never_certifies_a_defect():
    a, b = sanz_pair(2)
    b = [[2*x for x in row] for row in b]
    assert modular_screen([a,b], 3, prime=2) == {"prime": 2, "ranks": [1,1,1], "upper_bound": None}
    assert exact_span([a,b], 3)["index"] == 2
    with pytest.raises(ValueError):
        modular_screen([a,b], 3, prime=9)


def test_periodic_and_zero_bounded_cases():
    matrices = [[[0,1],[0,0]], [[0,0],[1,0]]]
    for ops, ranks in [(matrices, [2]*5), ([[[0,0],[0,0]]], [0]*5)]:
        cert = certify(ops, 5)
        assert cert["span"]["index"] is cert["perron"] is None
        assert cert["span"]["ranks"] == ranks
        assert verify_certificate(cert)


@pytest.mark.parametrize("case", ["rank", "word", "dual", "root", "left", "positive", "map"])
def test_independent_verifier_rejects_corruption(case):
    cert = deepcopy(certify(reset_pair(2), 3))
    span, pf = cert["span"], cert["perron"]
    if case == "rank":
        span["ranks"][0] += 1
    elif case == "word":
        span["basis_words"][1] = span["basis_words"][0]
    elif case == "dual":
        span["previous_annihilator"] = [0]*4
    elif case == "root":
        pf["interval"] = ["2", "3"]
    elif case == "left":
        pf["left"][0][0] = ["3"]
    elif case == "positive":
        pf["right"] = [[[str(-Fraction(c)) for c in poly] for poly in row] for row in pf["right"]]
    else:
        span["kraus"] = [[[str(2*Fraction(z)) for z in row] for row in a] for a in span["kraus"]]
    with pytest.raises(ValueError):
        verify_certificate(cert)
