"""Analytic controls, independent spin integration and search/alert regressions."""
import json
from math import tanh

import pytest

from gks2_o3.src import finite_beta_hunt as hunt


def _case(name):
    return next(c for c in hunt.finite_cases() if c.case_id == "finite-" + name)


def _langevin(k):
    return 1/tanh(k) - 1/k


def test_symbolic_dimer_moments():
    import sympy as sp

    k = sp.symbols("k", positive=True)
    z = sp.sinh(k)/k
    mean = sp.coth(k) - 1/k
    assert sp.simplify(sp.diff(z, k)/z - mean) == 0
    assert sp.simplify(sp.diff(z, k, 2)/z - (1 - 2*mean/k)) == 0
    assert sp.simplify(sp.diff(mean, k) - (1 - 2*mean/k - mean**2)) == 0


@pytest.mark.parametrize("k", [0.0, 0.45, 2.3])
def test_dimer_connected_and_zero_field(k):
    result = hunt.finite_moments(_case("dimer-identical"), k, [1], nodes=14)
    a = _langevin(k) if k else 0.0
    b = 1 - 2*a/k if k else 1/3
    dot, zz = result["dot_dot"], result["zz_zz"]
    assert dot["mean_a"] == pytest.approx(a, abs=3e-14)
    assert dot["mean_ab"] == pytest.approx(b, abs=3e-14)
    assert dot["covariance"] == pytest.approx(b - a*a, abs=3e-14)
    assert zz["mean_a"] == pytest.approx(a/3, abs=3e-14)
    assert zz["covariance"] == pytest.approx((1 + 2*b)/15 - a*a/9, abs=3e-14)


def test_tree_adjacent_dot_independence_and_longitudinal_residual():
    a, b = 0.65, 1.85
    expected = _langevin(a)*_langevin(b)
    case = _case("chain-adjacent")
    paths = [hunt.finite_moments(case, 1, [a, b], nodes=12),
             hunt.finite_moments(case, 1, [a, b], nodes=24, alternate=True),
             hunt.independent_moments(case, 1, [a, b], order=12, modes=7)]
    for result in paths:
        assert abs(float(result["dot_dot"]["covariance"])) < 4e-14
        assert float(result["dot_dot"]["mean_ab"]) == pytest.approx(expected, abs=4e-14)
        assert float(result["zz_zz"]["covariance"]) == pytest.approx(4*expected/45, abs=4e-14)


@pytest.mark.parametrize("middle", [0.0, 1.45])
def test_disjoint_tree_bonds_and_cut(middle):
    case = hunt.FiniteCase("path", 4, ((0, 1), (1, 2), (2, 3)), (0, 1), (2, 3))
    left, right = 0.55, 2.1
    rank_two = 1 - 3*_langevin(middle)/middle if middle else 0.0
    expected = (4/45)*_langevin(left)*_langevin(right)*rank_two
    result = hunt.finite_moments(case, 1, (left, middle, right), nodes=13)
    assert abs(result["dot_dot"]["covariance"]) < 3e-13
    assert result["zz_zz"]["covariance"] == pytest.approx(expected, abs=3e-13)


def test_finite_nonbond_on_tree():
    case = hunt.FiniteCase("nonbond", 3, ((0, 1), (1, 2)), (0, 2), (0, 1))
    a, b = 0.8, 1.6
    moments = hunt.finite_moments(case, 1, (a, b), nodes=14)
    mean, var = _langevin(a), 1 - 2*_langevin(a)/a - _langevin(a)**2
    assert moments["dot_dot"]["mean_a"] == pytest.approx(mean*_langevin(b), abs=5e-14)
    assert moments["dot_dot"]["covariance"] == pytest.approx(var*_langevin(b), abs=5e-14)


def test_wheel_cycle_transfer_and_both_observables():
    case = _case("W4-spokes")
    assert case.first == (0, 1) and case.second == (0, 3)
    assert set(case.edges) == {(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (1, 4)}
    j = (1.0, 0.6, 0.5, 0.8, 0.4, 0.7, 0.3, 0.9)
    anchor, _, cycles = hunt._azimuth_plan(case, case.edges)
    assert anchor == 0 and set(cycles[0]) == {1, 2, 3, 4}
    primary = hunt.finite_moments(case, 0.1, j, nodes=6)
    reference = hunt.independent_moments(case, 0.1, j, order=5, modes=3)
    for name in hunt.OBSERVABLES:
        for key in primary[name]:
            assert float(reference[name][key]) == pytest.approx(primary[name][key], abs=1e-10)


def _fake_moments(dot, zz):
    return {name: {"mean_a": 0.0, "mean_b": 0.0, "mean_ab": value, "covariance": value}
            for name, value in zip(hunt.OBSERVABLES, (dot, zz))}


@pytest.mark.parametrize("reproduce", [True, False])
def test_optimizer_alarms_emitted_before_refinement_and_replayable(monkeypatch, reproduce):
    case = _case("triangle-adjacent")
    events = []
    order = []
    cutoff = -2e-6

    def callback(event):
        order.append(event["status"])
        events.append(event)

    def fake_float(case, effective, geometry):
        # Only the first child of the first global box has beta in this interval.
        if 0.7 < effective[0] < 0.85 and effective[1] == 0.5*effective[0]:
            if geometry[0][0] == 1:
                order.append("double")
                return _fake_moments(cutoff if reproduce else 0.0, -3e-6)
            return _fake_moments(cutoff, 0.0)
        return _fake_moments(0.25, 0.125)

    def fake_mp(case, beta, couplings, *, order, modes):
        return _fake_moments(cutoff if reproduce else 0.0, 0.0)

    monkeypatch.setattr(hunt, "_geometry", lambda c, n, alt: (((1 if alt else 0),), ()))
    monkeypatch.setattr(hunt, "_float_moments", fake_float)
    monkeypatch.setattr(hunt, "independent_moments", fake_mp)
    kwargs = dict(case_ids=[case.case_id], nodes=3, max_evals=10, on_alarm=callback)
    row, = hunt.iter_finite_search(**kwargs)
    assert order[:3] == ["detected", "double", "detected"]
    assert [e["status"] for e in events] == [
        "detected", "detected", "confirmed" if reproduce else "rejected", "rejected"]
    first, second = row["alarms"]
    assert first["alarm_id"] == events[0]["alarm_id"]
    assert first["confirmed"] == reproduce
    assert second["trigger_stage"] == "doubled" and not second["confirmed"]
    assert set(first["stages"]) == {"primary", "doubled", "mp_low", "mp_high"}
    assert row["best"]["dot_dot"]["covariance"] == (cutoff if reproduce else 0.25)
    assert row["best"]["zz_zz"]["covariance"] == 0.125
    trial = row["trace"][first["evaluation"]-1]
    assert trial["phase"] == "global_exploration"
    assert trial["raw_covariances"]["dot_dot"] == cutoff
    assert trial["gate_state"]["dot_dot"] == first["status"]
    replay, = hunt.iter_finite_search(**kwargs)
    assert replay == row
    assert json.dumps(row, allow_nan=False)
    assert list(hunt.iter_finite_search(skip_case_ids=[case.case_id], **kwargs)) == []


def test_boundary_seeds_respect_action_and_trace_budget(monkeypatch):
    case = _case("W4-spokes")
    monkeypatch.setattr(hunt, "_geometry", lambda c, n, alt: ((0, 1, 3), (2, 4)))
    monkeypatch.setattr(hunt, "_float_moments", lambda *args: _fake_moments(0.2, 0.1))
    row, = hunt.iter_finite_search(case_ids=[case.case_id], max_evals=10)
    assert len(row["trace"]) == row["evaluations"] == 10
    assert sum(row["coverage"]["phase_counts"].values()) == 10
    seeds = [p for p in row["trace"] if p["phase"].startswith("positive_ratio")]
    assert len(seeds) == 2
    for trial, ratio in zip(seeds, (1000, 1000000)):
        j = trial["couplings"]
        assert min(j) > 0
        assert max(j)/min(j) == pytest.approx(ratio)
        assert trial["beta"]*sum(j) <= 4 + 1e-14
    assert seeds[1]["couplings"][0] == min(seeds[1]["couplings"])
    assert row["coverage"]["sampled_max_positive_coupling_ratio"] == pytest.approx(1e6)

