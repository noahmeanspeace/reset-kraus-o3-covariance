"""Finite-volume O(3) bond covariances. Import from the task root.

Numerical libraries are loaded by the worker after it sets its thread budget.
All state, including geometry and confirmation caches, belongs to one evaluation
or one case. The caller owns durable storage and the wall-clock deadline.
"""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
from math import isfinite, prod
from operator import index


OBSERVABLES = ("dot_dot", "zz_zz")
THRESHOLD = -1e-7


def _edge(i, j):
    return (i, j) if i <= j else (j, i)


@dataclass(frozen=True)
class FiniteCase:
    case_id: str
    n_vertices: int
    edges: tuple
    first: tuple
    second: tuple
    beta_range: tuple = (0.125, 4.0)


def finite_cases():
    """Immutable cases in checkpoint order. First edge fixes the coupling scale."""
    return (
        FiniteCase("finite-dimer-identical", 2, ((0, 1),), (0, 1), (0, 1)),
        FiniteCase("finite-chain-adjacent", 3, ((0, 1), (1, 2)), (0, 1), (1, 2)),
        FiniteCase("finite-triangle-adjacent", 3, ((0, 1), (0, 2), (1, 2)), (0, 1), (0, 2)),
        FiniteCase("finite-square-disjoint", 4, ((0, 1), (1, 2), (2, 3), (0, 3)),
                   (0, 1), (2, 3)),
        FiniteCase("finite-W4-spokes", 5, ((0, 1), (0, 2), (0, 3), (0, 4),
                                          (1, 2), (2, 3), (3, 4), (1, 4)), (0, 1), (0, 3)),
        FiniteCase("finite-K4-disjoint", 4, tuple(combinations(range(4), 2)), (0, 1), (2, 3)),
        FiniteCase("finite-C5-disjoint", 5, ((0, 1), (1, 2), (2, 3), (3, 4), (0, 4)),
                   (0, 1), (2, 3)),
        FiniteCase("finite-bowtie-adjacent", 5, ((0, 1), (1, 2), (0, 2), (0, 3),
                                                (3, 4), (0, 4)), (0, 1), (0, 3)),
        FiniteCase("finite-K23-nonbond", 5, tuple((i, j) for i in (0, 1) for j in (2, 3, 4)),
                   (0, 1), (2, 3)),
    )


def _terms(case):
    a, b = case.first
    c, d = case.second
    # Z, D_ab, D_cd, D_ab D_cd, D_ac D_bd, D_ad D_bc. A diagonal dot is one.
    return tuple(tuple(sorted(_edge(i, j) for i, j in pairs if i != j))
                 for pairs in ((), ((a, b),), ((c, d),), ((a, b), (c, d)),
                               ((a, c), (b, d)), ((a, d), (b, c))))


def _observations(raw):
    _, a, b, ab, ac_bd, ad_bc = (v / raw[0] for v in raw)
    zz_ab = (ab + ac_bd + ad_bc) / 15
    return {
        "dot_dot": {"mean_a": a, "mean_b": b, "mean_ab": ab, "covariance": ab - a*b},
        "zz_zz": {"mean_a": a/3, "mean_b": b/3, "mean_ab": zz_ab,
                  "covariance": zz_ab - a*b/9},
    }


def _geometry(case, nodes, alternate):
    import numpy as np
    from scipy.special import roots_legendre

    terms = _terms(case)
    augmented = set(_edge(*e) for e in case.edges).union(*terms)
    vertices = range(case.n_vertices)
    for count in (2, 3):
        choices = [core for core in combinations(vertices, count)
                   if all(i in core or j in core for i, j in augmented)]
        if choices:
            break
    else:
        raise ValueError("angular rule requires a vertex cover of size at most three")
    core = choices[-1][::-1] if alternate else choices[0]
    a, b = core[:2]
    x, w = roots_legendre(nodes)
    gram = {_edge(i, i): 1.0 for i in core}
    if len(core) == 2:
        gram[_edge(a, b)] = x
        weights = w/2
    else:
        c = core[2]
        count_phi = 2*nodes
        phi = (np.arange(count_phi) + (0.5 if alternate else 0)) * (2*np.pi/count_phi)
        shape = (nodes, nodes, count_phi)
        x1 = np.broadcast_to(x[:, None, None], shape)
        x2 = np.broadcast_to(x[None, :, None], shape)
        gram[_edge(a, b)] = x1.reshape(-1)
        gram[_edge(a, c)] = x2.reshape(-1)
        gram[_edge(b, c)] = (x1*x2 + np.sqrt((1-x1*x1)*(1-x2*x2))*np.cos(phi)).reshape(-1)
        weights = np.broadcast_to(w[:, None, None]*w[None, :, None]/(4*count_phi),
                                  shape).reshape(-1)
    outside = tuple(i for i in vertices if i not in core)
    return core, outside, gram, weights


def _radial(order, radius, shift):
    """exp(-shift) i_order(r)/r**order, including the removable zero."""
    import numpy as np
    from scipy.special import hyp0f1, ive

    r = np.asarray(radius)
    out = np.empty_like(r, dtype=float)
    small = r < 0.2
    s = r[small]
    out[small] = (np.exp(-shift) * hyp0f1(order + 1.5, s*s/4)
                  / prod(range(1, 2*order + 2, 2)))
    t = r[~small]
    out[~small] = (np.sqrt(np.pi/(2*t)) * ive(order + 0.5, t)
                   * np.exp(t-shift) / t**order)
    return out


def _float_moments(case, effective, geometry):
    import numpy as np

    core, outside, gram, weights = geometry
    couplings = dict(zip(map(lambda e: _edge(*e), case.edges), effective, strict=True))
    terms = _terms(case)
    direct = [(e, k) for e, k in couplings.items() if e in gram]
    base = weights * np.exp(sum(k*(gram[e]-1) for e, k in direct))
    conditional = {}
    for v in outside:
        k = {u: couplings.get(_edge(u, v), 0.0) for u in core}
        h = {u: sum(k[j]*gram[_edge(u, j)] for j in core) for u in core}
        r = np.sqrt(np.maximum(0.0, sum(k[u]*h[u] for u in core)))
        insertions = {tuple(j if i == v else i for i, j in term if v in (i, j))
                      for term in terms}
        max_order = max(map(len, insertions))
        radial = [_radial(m, r, sum(k.values())) for m in range(max_order + 1)]
        for marks in insertions:
            if not marks:
                value = radial[0]
            elif len(marks) == 1:
                value = radial[1]*h[marks[0]]
            else:
                u, w = marks
                value = radial[1]*gram[_edge(u, w)] + radial[2]*h[u]*h[w]
            conditional[v, marks] = value

    def integral(term):
        factor = prod(gram[e] for e in term if e in gram)
        for v in outside:
            marks = tuple(j if i == v else i for i, j in term if v in (i, j))
            factor = factor * conditional[v, marks]
        return float(np.sum(base * factor))

    integrals = {term: integral(term) for term in set(terms)}
    raw = [integrals[t] for t in terms]
    if not all(map(isfinite, raw)) or raw[0] <= 0:
        raise ArithmeticError("invalid angular quadrature totals")
    return _observations(raw)


def _effective(case, beta, couplings):
    beta = float(beta)
    j = tuple(map(float, couplings))
    if len(j) != len(case.edges):
        raise ValueError("provide one J per case edge")
    if any(not isfinite(x) or x < 0 for x in (beta, *j)):
        raise ValueError("finite nonnegative beta and couplings required")
    k = tuple(beta * x for x in j)
    if not all(map(isfinite, k)):
        raise ValueError("nonfinite beta J")
    return k


def finite_moments(case, beta, couplings, *, nodes=12, alternate=False):
    """Single quadrature diagnostic. Search and alarm handling live in the iterator."""
    if index(nodes) < 2:
        raise ValueError("at least two polar nodes required")
    return _float_moments(case, _effective(case, beta, couplings),
                          _geometry(case, nodes, alternate))


def _azimuth_plan(case, graph):
    """Root at one spin, peel trees, and order any single cycle per component."""
    plans = []
    for anchor in range(case.n_vertices):
        neighbors = {v: set() for v in range(case.n_vertices) if v != anchor}
        for i, j in graph:
            if anchor not in (i, j):
                neighbors[i].add(j)
                neighbors[j].add(i)
        peel = []
        while True:
            v = next((u for u in neighbors if len(neighbors[u]) <= 1), None)
            if v is None:
                break
            parent = next(iter(neighbors.pop(v)), None)
            if parent is not None:
                neighbors[parent].remove(v)
            peel.append((v, parent))
        if any(len(adj) != 2 for adj in neighbors.values()):
            continue
        cycles = []
        while neighbors:
            start = min(neighbors)
            path = [start, min(neighbors[start])]
            while True:
                nxt = next(u for u in neighbors[path[-1]] if u != path[-2])
                if nxt == start:
                    break
                path.append(nxt)
            for u in path:
                del neighbors[u]
            cycles.append(path)
        marks = case.first + case.second
        plans.append(((len(cycles), sum(map(len, cycles)), -marks.count(anchor), anchor),
                      anchor, peel, cycles))
    if not plans:
        raise ValueError("independent transfer needs a forest or unicyclic components after rooting")
    return min(plans, key=lambda item: item[0])[1:]


def _independent_moments(case, beta, couplings, order, modes):
    """Original-bond Fourier transfer and an independently averaged laboratory axis."""
    from fractions import Fraction
    from itertools import product
    from mpmath import mp

    ctx = mp.clone()
    ctx.dps = 50
    x, w = ctx.gauss_quadrature(order, "legendre")
    w = [v/2 for v in w]
    sin_theta = [ctx.sqrt(1-v*v) for v in x]
    graph = {_edge(*e): ctx.mpf(beta)*ctx.mpf(j)
             for e, j in zip(case.edges, couplings, strict=True) if beta and j}
    anchor, peel, cycles = _azimuth_plan(case, graph)
    vertices = tuple(v for v in range(case.n_vertices) if v != anchor)
    base = {v: [weight*ctx.exp(graph.get(_edge(v, anchor), 0)*xi)
                for weight, xi in zip(w, x)] for v in vertices}

    @lru_cache(maxsize=None)
    def bessel_values(k, i, j):
        # Reflection of either GL node preserves its sine. Generate all retained
        # I_m values from two high-order evaluations by the stable downward recurrence.
        t = k*sin_theta[i]*sin_theta[j]
        top = modes + 4
        values = [ctx.zero]*(top+2)
        values[top] = ctx.besseli(top, t)
        values[top+1] = ctx.besseli(top+1, t)
        for m in range(top, 0, -1):
            values[m-1] = values[m+1] + 2*m*values[m]/t
        return values

    @lru_cache(maxsize=None)
    def matrix(k, m):
        data = ctx.matrix(order, order)
        for i in range(order):
            for j in range(i+1):
                a, b = sorted((min(i, order-1-i), min(j, order-1-j)))
                v = ctx.exp(k*x[i]*x[j])*bessel_values(k, a, b)[m]
                data[i, j] = data[j, i] = v
        return data

    @lru_cache(maxsize=None)
    def integral(signature):
        # Each site contributes x**p (1-x²)**(q/2) exp(i h phi).
        fields = {v: [base[v][i]*x[i]**p*sin_theta[i]**q for i in range(order)]
                  for v, (p, q, _) in enumerate(signature) if v != anchor}
        charge = [h for _, _, h in signature]
        total = ctx.one
        for v, parent in peel:
            if parent is None:
                if charge[v]:
                    return ctx.zero
                total *= ctx.fsum(fields[v])
            else:
                kernel = matrix(graph[_edge(v, parent)], abs(charge[v]))
                message = kernel * ctx.matrix(fields[v])
                fields[parent] = [a*b for a, b in zip(fields[parent], message)]
                charge[parent] += charge[v]
        for cycle in cycles:
            if sum(charge[v] for v in cycle):
                return ctx.zero
            contributions = []
            for circulation in range(-modes, modes+1):
                current = circulation
                factors = []
                for v, u in zip(cycle, cycle[1:] + cycle[:1]):
                    current -= charge[v]
                    kernel = matrix(graph[_edge(v, u)], abs(current))
                    field = fields[v]
                    factors.append(ctx.matrix([[field[i]*kernel[i, j] for j in range(order)]
                                               for i in range(order)]))
                # Compute only the diagonal of the final product.
                partial = factors[0]
                for factor in factors[1:-1]:
                    partial = partial * factor
                last = factors[-1]
                contributions.append(ctx.fsum(partial[i, j]*last[j, i]
                                               for i in range(order) for j in range(order)))
            total *= ctx.fsum(contributions)
        return total

    def moment(sites, longitudinal):
        # A fixed lab z axis in the rooted frame has uniform polar cosine.
        # Lab projection is x*cos(theta) + sin_i*sin(theta)*cos(phi_i-phi_lab).
        if longitudinal:
            patterns = product((0, -1, 1), repeat=len(sites))
        else:
            patterns = (tuple(s for h in signs for s in (h, -h))
                        for signs in product((0, -1, 1), repeat=len(sites)//2))
        weights = Counter()
        for pattern in patterns:
            if sum(pattern) or any(v == anchor and h for v, h in zip(sites, pattern)):
                continue
            q = sum(h != 0 for h in pattern)
            if longitudinal:
                p = len(sites)-q
                axis = {(0, 0): 1, (2, 0): Fraction(1, 3), (0, 2): Fraction(2, 3),
                        (4, 0): Fraction(1, 5), (2, 2): Fraction(2, 15),
                        (0, 4): Fraction(8, 15)}[p, q]
                weight = Fraction(axis, 2**q)
            else:
                weight = Fraction(1, 2**(q//2))
            powers = [[0, 0, 0] for _ in range(case.n_vertices)]
            for v, h in zip(sites, pattern):
                powers[v][int(h != 0)] += 1
                powers[v][2] += h
            # The partition spin is fixed along z, so any axial power there equals one.
            powers[anchor] = [0, 0, 0]
            signature = tuple((p, t, h) for p, t, h in powers)
            reflected = tuple((p, t, -h) for p, t, h in powers)
            weights[min(signature, reflected)] += weight
        return ctx.fsum(integral(key)*v.numerator/v.denominator for key, v in weights.items())

    z = moment((), False)
    result = {}
    for name in OBSERVABLES:
        axial = name == "zz_zz"
        a, b, ab = [moment(sites, axial)/z for sites in
                    (case.first, case.second, case.first + case.second)]
        result[name] = {key: ctx.nstr(value, 50) for key, value in
                        (("mean_a", a), ("mean_b", b), ("mean_ab", ab), ("covariance", ab-a*b))}
    return result


def independent_moments(case, beta, couplings, *, order=12, modes=12):
    """50-digit working arithmetic. Returns decimal strings for all four moments."""
    couplings = tuple(map(float, couplings))
    _effective(case, beta, couplings)
    if index(order) < 2 or index(modes) < 1:
        raise ValueError("positive Fourier cutoff and at least two polar nodes required")
    return _independent_moments(case, float(beta), couplings, order, modes)


def _case_fields(case):
    return {"case_id": case.case_id, "n_vertices": case.n_vertices,
            "edges": [list(e) for e in case.edges], "first": list(case.first),
            "second": list(case.second)}


def finite_catalogue():
    """JSON-ready graph/observable names without importing a numerical library."""
    return [dict(_case_fields(case), beta_range=list(case.beta_range)) for case in finite_cases()]


def _gate(case, point, nodes, primary, doubled, independent, on_alarm):
    """Both refinements run even if the first reverses the sign."""
    from copy import deepcopy
    from decimal import Decimal

    events = {}
    stages = {"primary": primary}
    errors = {}
    coordinates = (point["beta"], *point["couplings"])
    digest = sha256("|".join(float(x).hex() for x in coordinates).encode()).hexdigest()[:24]

    def emit(record):
        if on_alarm is not None:
            on_alarm(deepcopy(record))

    def detect(stage):
        for name, value in stages[stage].items():
            if Decimal(str(value["covariance"])) < Decimal("-0.0000001") and name not in events:
                record = {**_case_fields(case), **point,
                          "alarm_id": f"{case.case_id}/{nodes}/{digest}/{name}",
                          "observable": name, "status": "detected", "confirmed": False,
                          "trigger_stage": stage, "threshold": THRESHOLD, "nodes": nodes,
                          "doubled_nodes": 2*nodes, "mp_dps": 50,
                          "mp_orders": [10, 16], "mp_fourier_cutoffs": [8, 14],
                          "stages": {s: row[name] for s, row in stages.items()}}
                events[name] = record
                emit(record)

    detect("primary")
    if not events:
        return {}
    for key, evaluate in (("doubled", doubled),
                          ("mp_low", lambda: independent(10, 8)),
                          ("mp_high", lambda: independent(16, 14))):
        try:
            result = evaluate()
            if not all(isfinite(float(v)) for row in result.values() for v in row.values()):
                raise ArithmeticError("nonfinite refinement")
        except (ArithmeticError, ValueError, RuntimeError, ImportError) as error:
            errors[key] = f"{type(error).__name__}: {error}"
            continue
        stages[key] = result
        detect(key)

    for name, initial in list(events.items()):
        values = {stage: row[name] for stage, row in stages.items()}
        record = {**initial, "stages": values, "errors": dict(errors)}
        confirmed = False
        if errors:
            reason = "incomplete_confirmation"
        else:
            coarse, fine, low, high = (Decimal(str(values[s]["covariance"]))
                                       for s in ("primary", "doubled", "mp_low", "mp_high"))
            threshold = Decimal("-1e-7")
            margin = threshold - high
            # The cutoff comparison and cross-method discrepancy must both leave
            # substantial room below the reporting threshold.
            tolerance = min(Decimal("1e-8"), max(Decimal(0), margin/4))
            discrepancies = {"coarse_to_doubled": abs(coarse-fine),
                             "mp_resolution": abs(low-high), "doubled_to_mp": abs(fine-high)}
            record.update(deltas={k: str(v) for k, v in discrepancies.items()},
                          allowed_difference=str(tolerance))
            if max(fine, low, high) >= threshold:
                reason = "threshold_not_reproduced"
            elif max(discrepancies["mp_resolution"], discrepancies["doubled_to_mp"]) > tolerance:
                reason = "refinements_disagree"
            else:
                confirmed = True
                reason = "doubled_and_independent_agree"
        record.update(confirmed=confirmed, status="confirmed" if confirmed else "rejected",
                      reason=reason)
        events[name] = record
        emit(record)
    return events


def _search_case(case, nodes, max_evals, on_alarm):
    geometry = _geometry(case, nodes, False)
    alternate = None
    lo, hi = case.beta_range
    dimension = len(case.edges)
    best = dict.fromkeys(OBSERVABLES)
    alarms = []
    trace = []
    cache = {}
    counts = Counter()

    def evaluate_physical(beta, couplings, phase):
        nonlocal alternate
        key = (beta, couplings)
        if key in cache:
            return cache[key]
        effective = _effective(case, beta, couplings)
        point = {"beta": beta, "couplings": list(couplings), "effective": list(effective),
                 "phase": phase, "evaluation": len(cache)+1}
        primary = _float_moments(case, effective, geometry)

        def doubled():
            nonlocal alternate
            if alternate is None:
                alternate = _geometry(case, 2*nodes, True)
            return _float_moments(case, effective, alternate)

        events = _gate(case, point, nodes, primary, doubled,
                       lambda q, m: independent_moments(case, beta, couplings, order=q, modes=m),
                       on_alarm)
        alarms.extend(events.values())
        scores = {}
        for name in OBSERVABLES:
            event = events.get(name)
            if event and not event["confirmed"]:
                scores[name] = float("inf")
                continue
            moments = primary[name] if event is None else {
                k: float(v) for k, v in event["stages"]["mp_high"].items()}
            value = moments["covariance"]
            scores[name] = value
            if best[name] is None or value < best[name]["covariance"]:
                best[name] = {**point, **moments, "source": "mp_high" if event else "primary"}
        trace.append({"evaluation": point["evaluation"], "beta": beta,
                      "couplings": list(couplings), "phase": phase,
                      "raw_covariances": {k: primary[k]["covariance"] for k in OBSERVABLES},
                      "gate_state": {k: events[k]["status"] if k in events else "clear"
                                     for k in OBSERVABLES}})
        counts[phase] += 1
        cache[key] = scores
        return scores

    def evaluate(coords, phase):
        return evaluate_physical(lo + (hi-lo)*coords[0], (1.0, *coords[1:]), phase)

    # Explicit faces include zero couplings, uniform interactions and anisotropy.
    center = (0.5,)*dimension
    middle_scores = evaluate(center, "center")
    seeds = (("uniform_weak", (0.0,) + (1.0,)*(dimension-1)),
             ("uniform_strong", (1.0,)*dimension),
             ("single_edge", (0.5,) + (0.0,)*(dimension-1)),
             ("alternating", (0.8,) + tuple(0.1 if i % 2 else 1.0 for i in range(1, dimension))))
    for phase, coords in seeds:
        if len(cache) < max_evals:
            evaluate(coords, phase)
    if dimension > 1:
        ratio_seeds = (("positive_ratio_1e-3", (1.0, 0.001) + (1.0,)*(dimension-2)),
                       ("positive_ratio_1e-6_first_weak", (1e-6,) + (1.0,)*(dimension-1)))
        for phase, physical in ratio_seeds:
            if len(cache) < max_evals:
                beta = 2.0
                scale = min(1.0, 4.0/(beta*sum(physical)))
                evaluate_physical(beta, tuple(scale*j for j in physical), phase)

    # A box is split into thirds along its longest coordinate. Its center is reused.
    # Every third split explores a largest-volume box, breaking ties by insertion order.
    boxes = [(center, (1.0,)*dimension, middle_scores)]
    step = 0
    while len(cache) < max_evals:
        index_name = (None, *OBSERVABLES)[step % 3]

        def priority(box):
            volume = prod(box[1])
            return (box[2][index_name], -volume) if index_name else (-volume,)

        i = min(range(len(boxes)), key=lambda j: priority(boxes[j]))
        midpoint, sides, scores = boxes.pop(i)
        axis = max(range(dimension), key=lambda j: sides[j])
        child_width = sides[axis]/3
        widths = sides[:axis] + (child_width,) + sides[axis+1:]
        boxes.append((midpoint, widths, scores))
        for direction in (-1, 1):
            if len(cache) >= max_evals:
                break
            child = midpoint[:axis] + (midpoint[axis] + direction*child_width,) + midpoint[axis+1:]
            phase = f"optimize_{index_name}" if index_name else "global_exploration"
            boxes.append((child, widths, evaluate(child, phase)))
        step += 1

    ratios = []
    for trial in trace:
        positive = [j for j in trial["couplings"] if j > 0]
        ratios.append(max(positive)/min(positive))
    return {**_case_fields(case), "best": best, "evaluations": len(cache), "alarms": alarms,
            "trace": trace,
            "coverage": {"beta_range": [lo, hi], "optimizer_first_J": 1.0, "other_J_range": [0, 1],
                         "positive_ratio_seed_sum_beta_J_cap": 4.0,
                         "sampled_max_positive_coupling_ratio": max(ratios),
                         "sampled_first_J_range": [min(p["couplings"][0] for p in trace),
                                                   max(p["couplings"][0] for p in trace)],
                         "sampled_max_effective_bond": max(p["beta"]*max(p["couplings"])
                                                           for p in trace),
                         "nodes": nodes, "max_evals": max_evals, "phase_counts": dict(counts),
                         "method": "longest-side trisection with alternating global and objective splits",
                         "core": list(geometry[0]), "integrated_vertices": list(geometry[1])}}


def iter_finite_search(*, case_ids=None, skip_case_ids=(), nodes=12, max_evals=48, on_alarm=None):
    """Yield complete JSON-ready case rows; persist alarm transitions synchronously.

    Resume by passing IDs of durably completed rows. Interrupted cases replay in
    full, emitting the same alarm IDs for a fixed quadrature and search configuration.
    """
    nodes, max_evals = index(nodes), index(max_evals)
    if nodes < 2 or max_evals < 1:
        raise ValueError("nodes >= 2 and max_evals >= 1 required")
    cases = finite_cases()
    known = {case.case_id for case in cases}
    selected = known if case_ids is None else set(case_ids)
    skipped = set(skip_case_ids)
    unknown = selected - known
    if unknown:
        raise ValueError(f"unknown finite case IDs: {sorted(unknown)}")
    for case in cases:
        if case.case_id in selected - skipped:
            yield _search_case(case, nodes, max_evals, on_alarm)



