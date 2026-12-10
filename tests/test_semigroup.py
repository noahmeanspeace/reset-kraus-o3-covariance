from itertools import product

import pytest
import sympy as sp

from src.semigroup import admissible_gap, reset_rank


@pytest.mark.parametrize("d", [2, 3, 4, 5, 7, 11])
def test_last_defect(d):
    threshold = d * (d - 1) + 1
    assert reset_rank(d, threshold - 1) == d**2 - 1
    assert reset_rank(d, threshold) == d**2
    assert all(reset_rank(d, threshold + k) == d**2 for k in range(d))
    assert not admissible_gap(d*d - 3*d + 1, d)


def test_exhaustive_word_rank():
    d = 3
    eye = sp.eye(d)
    shift = sp.Matrix([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    u, v = eye[:, 0] + eye[:, 1], eye[:, -1]
    assert [v.dot(shift**k * u) for k in range(d + 1)] == [0, 1, 1, 0]
    for n in range(3, 8):
        rows = []
        for word in product((shift, u*v.T), repeat=n):
            m = eye
            for letter in word:
                m = m * letter
            rows.append(list(m))
        assert sp.Matrix(rows).rank() == reset_rank(d, n)
