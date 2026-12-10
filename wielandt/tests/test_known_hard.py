import json
from pathlib import Path

import mpmath as mp
import pytest
import sympy as sp

from wielandt import (certify, exact_span, reset_pair, residuals, sanz_pair,
                      verify_certificate, yu_pair)


HERE = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("d", [3, 4, 5])
def test_reset_certificate(d):
    fixture = json.loads((HERE / "results" / f"reset_d{d}.json").read_text(encoding="utf-8"))
    k = d*d-d+1
    # Static witnesses use the Frobenius formula; producer uses left extension.
    data = exact_span(reset_pair(d), k)
    assert data["kraus"] == fixture["span"]["kraus"]
    assert data["index"] == fixture["span"]["index"] == k
    assert data["ranks"] == fixture["span"]["ranks"]
    assert data["ranks"][-2:] == [d*d-1, d*d]
    assert verify_certificate(fixture)
    error = residuals(fixture, 65)
    for name in ("left_relative", "right_relative", "tp", "stationary", "trace_error"):
        assert mp.mpf(error[name]) < mp.mpf("1e-60")


@pytest.mark.parametrize("d", [2, 3, 4, 5])
def test_original_sanz(d):
    span = exact_span(sanz_pair(d), d*(d-1))
    assert span["index"] == d*(d-1)
    assert span["ranks"][-1] == d*d
    assert span["ranks"][-2] < d*d
    if d == 2:
        x, b = map(sp.Matrix, sanz_pair(2))
        assert b == sp.diag(0, 1)
        assert [x*x, x*b, b*x, b*b] == [sp.eye(2), sp.eye(2)[:, 0]*sp.eye(2)[1, :],
                                         sp.eye(2)[:, 1]*sp.eye(2)[0, :], b]
        assert span["ranks"] == [2, 4]


@pytest.mark.parametrize("d", [3, 4, 5])
def test_yu_same_pair_in_cyclic_coordinates(d):
    a, b = map(sp.Matrix, reset_pair(d))
    c, e = map(sp.Matrix, yu_pair(d))
    u = b[:, -1]
    y = sp.eye(d)[:, 2]
    old = sp.Matrix.hstack(*(a**j*u for j in range(d)))
    new = sp.Matrix.hstack(*(c**j*y for j in range(d)))
    p = new*old.inv()
    assert p.det() in (-1, 1)
    assert p*a == c*p and p*b == e*p
    k = d*d-d+1
    span = exact_span(yu_pair(d), k)
    assert span["index"] == k and span["ranks"][-2:] == [d*d-1, d*d]


def test_d2_maximum_lower_witness_differs_from_sanz_example():
    cert = certify(reset_pair(2), 3)
    assert cert["span"]["index"] == 3
    assert cert["span"]["ranks"] == [2, 3, 4]
    assert verify_certificate(cert)
