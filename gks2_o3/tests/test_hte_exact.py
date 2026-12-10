import json
from fractions import Fraction as Q
from math import comb, factorial

import pytest

import gks2_o3.src.hte_exact as hte
from gks2_o3.src.hte_exact import Observable, bond_covariances, covariance_hte


@pytest.mark.parametrize("method", ["harmonic", "sphere"])
def test_dimer_variances_and_connected_normalization(method):
    rows = bond_covariances(2, [(0, 1)], (0, 1), (1, 0), 4, method=method)
    dot, zz = rows["dot_dot"], rows["zz_zz"]
    assert dot["Z"] == (1, 0, Q(1, 6), 0, Q(1, 120))
    assert dot["covariance"] == (Q(1, 3), 0, -Q(1, 15), 0, Q(2, 189))
    assert dot["numerator"][2] == Q(2, 45)
    assert zz["covariance"][:3] == (Q(1, 9), 0, -Q(13, 2025))
    assert all(isinstance(x, Q) for row in rows.values() for v in row.values() for x in v)


@pytest.mark.parametrize("method", ["harmonic", "sphere"])
def test_tree_adjacent_bonds_and_weighted_triangle(method):
    j, k = Q(1, 2), Q(3, 4)
    tree = [(0, 1, j), (0, 2, k)]
    rows = bond_covariances(3, tree, (0, 1), (0, 2), 4, method=method)
    assert rows["dot_dot"]["covariance"] == (0,) * 5
    assert rows["zz_zz"]["covariance"] == (
        0, 0, Q(4, 405) * j * k, 0, -Q(4, 6075) * (j**3 * k + j * k**3)
    )
    w = Q(5, 4)
    triangle = bond_covariances(3, [*tree, (1, 2, w)], (0, 1), (0, 2), 1,
                                method=method)
    assert triangle["dot_dot"]["covariance"] == (0, w / 9)
    assert triangle["zz_zz"]["covariance"] == (0, w / 27)


@pytest.mark.parametrize("method", ["harmonic", "sphere"])
def test_cycle_leading_term_and_disconnected_factorization(method):
    # Two selected edges of the five-cycle; the other three close the loop.
    cycle = [(i, (i + 1) % 5) for i in range(5)]
    row = bond_covariances(5, cycle, (0, 1), (2, 3), 3, method=method)
    assert row["dot_dot"]["covariance"] == (0, 0, 0, Q(1, 81))
    blocks = bond_covariances(4, [(0, 1), (2, 3)], (0, 1), (2, 3), 3, method=method)
    for block in blocks.values():
        assert block["covariance"] == (0,) * 4
        assert block["numerator"] == (0,) * 4


@pytest.mark.parametrize("method", ["harmonic", "sphere"])
def test_local_cartesian_moments_and_self_bonds(method):
    x2 = Observable(components=((0, "x"),) * 2)
    y2 = Observable(components=((0, "y"),) * 2)
    z2 = Observable(components=((0, "z"),) * 2)
    unit = Observable(dots=((0, 0),))
    for left, right, expected in ((x2, y2, -Q(2, 45)), (y2, y2, Q(4, 45)),
                                   (z2, z2, Q(4, 45)), (unit, y2, 0)):
        row = covariance_hte(1, [(0, 0, 2)], left, right, 3, method=method)
        assert row["covariance"] == (expected, 0, 0, 0)
        assert row["Z"] == tuple(Q(2**n, factorial(n)) for n in range(4))


@pytest.mark.parametrize("method", ["harmonic", "sphere"])
def test_axis_permutation_rotation_and_observable_off_graph(method):
    edges = [(2, 0, "1/3"), (2, 1)]
    def along(axis):
        a = Observable(components=((0, axis), (1, axis)))
        b = Observable(components=((2, axis), (0, axis)))
        return covariance_hte(3, edges, a, b, 2, method=method)
    assert along("x") == along("y") == along("z")


@pytest.mark.parametrize("edges", [
    [(0, 1, -1)], [(0, 1, 2), (1, 0, "-1/2")],
    [(0, 1, "-1/2"), (0, 1, 2)], [(0, 0, -1)],
])
def test_reject_individual_negative_coupling_before_merging(edges):
    with pytest.raises(ValueError, match="nonnegative"):
        bond_covariances(2, edges, (0, 1), (0, 1), 0)
    with pytest.raises(ValueError, match="nonnegative"):
        covariance_hte(2, edges, Observable(), Observable(), 0, method="sphere")


def test_parallel_zero_couplings_and_input_validation():
    args = ((0, 1), (0, 1), 2)
    split = [(0, 1, "1/3"), (1, 0, "2/3"), (0, 0, 0)]
    assert bond_covariances(2, split, *args) == bond_covariances(2, [(0, 1)], *args)
    with pytest.raises(TypeError):
        bond_covariances(2, [(0, 1, 0.1)], *args)
    with pytest.raises(ValueError):
        bond_covariances(2, [], (0, 2), (0, 1), 0)
    with pytest.raises(ValueError):
        covariance_hte(2, [], Observable(components=((0, "a"),)), Observable(), 0)
    with pytest.raises(ValueError):
        bond_covariances(2, [], *args, method="typo")


def test_json_case_and_agreement():
    row = next(hte.iter_hte_cases())
    assert json.loads(json.dumps(row)) == row
    assert row["case_index"] == 0 and row["agree"] is True
    assert row["harmonic"] == row["sphere"]
    assert row["sphere"]["dot_dot"]["covariance"][2] == "-3/20"


def test_catalogue_and_resume_without_computing_prefix(monkeypatch):
    meta = hte.hte_catalogue()
    assert [c["case_index"] for c in meta] == list(range(len(meta)))
    assert len({c["case_id"] for c in meta}) == len(meta)
    assert {c["n_vertices"] for c in meta} == set(range(2, 8))
    for c in meta:
        # Includes all degrees through K. Each case has at most 800 bond multisets.
        assert comb(len(c["edges"]) + c["order"], c["order"]) <= 800

    calls = []
    def fake(size, edges, first, second, order, *, method):
        calls.append((size, edges, method))
        return {"dot_dot": {"covariance": (Q(method == "harmonic"),)}}

    monkeypatch.setattr(hte, "bond_covariances", fake)
    last = meta[-1]
    suffix = list(hte.iter_hte_cases(last["case_index"]))
    assert len(suffix) == 1 and suffix[0]["case_id"] == last["case_id"]
    assert not suffix[0]["agree"]
    assert calls == [(last["n_vertices"], last["edges"], m) for m in ("harmonic", "sphere")]
    assert list(hte.iter_hte_cases(len(meta))) == []
    for invalid in (-1, len(meta) + 1):
        with pytest.raises(ValueError):
            next(hte.iter_hte_cases(invalid))
