"""Exact finite-graph O(3) high-temperature coefficients with normalized S² measure.

Import from gks2_o3.src.hte_exact at the task root. No numerical dependencies.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, groupby
from math import factorial, isqrt, prod
from operator import index

Edge = tuple[int, int]
SiteAxis = tuple[int, str]


@dataclass(frozen=True)
class Observable:
    """A product of spin dot products and individual spin components."""

    dots: tuple[Edge, ...] = ()
    components: tuple[SiteAxis, ...] = ()


def _edge(u, v):
    return (u, v) if u <= v else (v, u)


def _vertex(v, size):
    v = index(v)
    if not 0 <= v < size:
        raise ValueError(f"vertex {v} outside range({size})")
    return v


def _observable(obs, size):
    dots = []
    for a, b in obs.dots:
        a, b = _vertex(a, size), _vertex(b, size)
        if a != b:
            dots.append(_edge(a, b))
    components = []
    for v, axis in obs.components:
        if axis not in ("x", "y", "z"):
            raise ValueError(f"unknown spin component {axis!r}")
        components.append((_vertex(v, size), axis))
    return Observable(tuple(sorted(dots)), tuple(sorted(components)))


def _product(a, b):
    return Observable(tuple(sorted(a.dots + b.dots)),
                      tuple(sorted(a.components + b.components)))


def _graph(edges, size):
    weights = Counter()
    for item in edges:
        if len(item) == 2:
            a, b = item
            weight = 1
        else:
            a, b, weight = item
        if not isinstance(weight, (int, str, Fraction)):
            raise TypeError("coupling must be an integer, Fraction or rational string")
        weight = Fraction(weight)
        if weight < 0:
            raise ValueError("each edge coupling must be nonnegative")
        bond = _edge(_vertex(a, size), _vertex(b, size))
        weights[bond] += weight
    return tuple((bond, w) for bond, w in sorted(weights.items()) if w)


def _phase(k):
    return -1 if k % 2 else 1


def wigner_3j_exact(j1, j2, j3, m1, m2, m3):
    """Integer-spin 3j as (coefficient, radicand) meaning c * sqrt(r)."""
    j1, j2, j3, m1, m2, m3 = map(index, (j1, j2, j3, m1, m2, m3))
    if min(j1, j2, j3) < 0:
        raise ValueError("angular momenta must be nonnegative")
    if (m1 + m2 + m3 or abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3
            or not abs(j1 - j2) <= j3 <= j1 + j2):
        return Fraction(0), Fraction(1)
    triangle = Fraction(factorial(j1 + j2 - j3) * factorial(j1 - j2 + j3)
                        * factorial(-j1 + j2 + j3), factorial(j1 + j2 + j3 + 1))
    radicand = triangle * prod(factorial(j + m) * factorial(j - m)
                               for j, m in ((j1, m1), (j2, m2), (j3, m3)))
    lower = max(0, j2 - j3 - m1, j1 + m2 - j3)
    upper = min(j1 + j2 - j3, j1 - m1, j2 + m2)
    total = Fraction(0)
    for s in range(lower, upper + 1):
        args = (s, j1 + j2 - j3 - s, j1 - m1 - s, j2 + m2 - s,
                j3 - j2 + m1 + s, j3 - j1 - m2 + s)
        total += Fraction(_phase(s), prod(map(factorial, args)))
    if not total:
        return Fraction(0), Fraction(1)
    return _phase(j1 - j2 - m3) * total, radicand


def _scale_squared(ell, m):
    return Fraction(factorial(ell + m), factorial(ell - m))


def _rational_sqrt(r):
    a, b = isqrt(r.numerator), isqrt(r.denominator)
    if a * a != r.numerator or b * b != r.denominator:
        raise ArithmeticError(f"uncancelled radical in harmonic contraction: {r}")
    return Fraction(a, b)


def _fusion(ell, m, q, out):
    """Coefficient of D[out,m+q] in D[ell,m] D[1,q]."""
    M = m + q
    if abs(M) > out:
        return Fraction(0)
    a, r = wigner_3j_exact(ell, 1, out, 0, 0, 0)
    b, s = wigner_3j_exact(ell, 1, out, m, q, -M)
    if not a or not b:
        return Fraction(0)
    scale = _scale_squared(ell, m) * _scale_squared(1, q) / _scale_squared(out, M)
    return (2 * out + 1) * _phase(M) * a * b * _rational_sqrt(r * s * scale)


def _harmonic_engine():
    # Caches belong to one series calculation and contain no graph configuration.
    fusion = lru_cache(maxsize=None)(_fusion)

    @lru_cache(maxsize=None)
    def local(charges):
        if sum(charges) or len(charges) % 2:
            return Fraction(0)
        levels = {0: Fraction(1)}
        m = 0
        for i, q in enumerate(charges):
            next_levels = Counter()
            remaining = len(charges) - i - 1
            for ell, weight in levels.items():
                # Zero-row 3j parity excludes out=ell. Each remaining step
                # lowers angular momentum by at most one before projection to 0.
                for out in range(abs(ell - 1), min(ell + 1, remaining) + 1, 2):
                    if abs(m + q) <= out:
                        next_levels[out] += weight * fusion(ell, m, q, out)
            levels = next_levels
            m += q
        return levels.get(0, Fraction(0))

    @lru_cache(maxsize=8192)
    def moment(dots, components):
        degrees = Counter(v for bond in dots for v in bond)
        degrees.update(v for v, _ in components)
        if any(d % 2 for d in degrees.values()):
            return Fraction(0)
        ny = sum(axis == "y" for _, axis in components)
        if ny % 2:  # Simultaneous reflection of all y components.
            return Fraction(0)
        # Each term below is (weight, magnetic charges at the listed sites).
        factors = []
        for u, v in dots:
            factors.append(((u, v), ((1, (0, 0)), (-1, (1, -1)), (-1, (-1, 1)))))
        half = Fraction(1, 2)
        component_terms = {
            "x": ((1, (-1,)), (-half, (1,))),
            "y": ((1, (-1,)), (half, (1,))),  # global i**ny below
            "z": ((1, (0,)),),
        }
        for v, axis in components:
            factors.append(((v,), component_terms[axis]))
        charges = {v: [] for v in degrees}
        remaining = dict(degrees)
        magnetic_sum = dict.fromkeys(degrees, 0)

        def contract(i, weight):
            if i == len(factors):
                return weight
            sites, choices = factors[i]
            for v in sites:
                remaining[v] -= 1
            total = Fraction(0)
            for coeff, qs in choices:
                branch = weight * coeff
                for v, q in zip(sites, qs):
                    charges[v].append(q)
                    magnetic_sum[v] += q
                    if abs(magnetic_sum[v]) > remaining[v]:
                        branch = 0
                    elif not remaining[v] and branch:
                        branch *= local(tuple(sorted(charges[v])))
                if branch:
                    total += contract(i + 1, branch)
                for v, q in zip(sites, qs):
                    charges[v].pop()
                    magnetic_sum[v] -= q
            for v in sites:
                remaining[v] += 1
            return total

        return contract(0, Fraction(_phase(ny // 2)))

    return moment


def _sphere_engine():
    # Negative endpoints are fixed unit vectors e_x, e_y, e_z.
    # Integrate a spin of degree 2p by summing all index pairings / (2p+1)!!.
    @lru_cache(maxsize=8192)
    def integrate(bonds):
        if not bonds:
            return Fraction(1)
        degrees = Counter(v for bond in bonds for v in bond if v >= 0)
        if any(d % 2 for d in degrees.values()):
            return Fraction(0)
        v = min(degrees, key=lambda site: (degrees[site], site))
        neighbours = []
        rest = []
        for a, b in bonds:
            if a == v:
                neighbours.append(b)
            elif b == v:
                neighbours.append(a)
            else:
                rest.append((a, b))

        def pair(pending):
            if not pending:
                return integrate(tuple(sorted(rest)))
            a = pending[0]
            total = Fraction(0)
            for k in range(1, len(pending)):
                b = pending[k]
                tail = pending[1:k] + pending[k + 1:]
                if a == b:  # Unit spin or fixed unit basis vector.
                    total += pair(tail)
                elif a >= 0 or b >= 0:
                    rest.append(_edge(a, b))
                    total += pair(tail)
                    rest.pop()
                # Two distinct fixed basis vectors have inner product zero.
            return total

        return pair(neighbours) / prod(range(3, len(neighbours) + 2, 2))

    axes = {"x": -1, "y": -2, "z": -3}

    def moment(dots, components):
        pins = tuple((axes[axis], v) for v, axis in components)
        return integrate(tuple(sorted(dots + pins)))

    return moment


def _hamiltonian_terms(graph, degree):
    """Yield bond factors and their coefficient in H**degree / degree!."""
    for choices in combinations_with_replacement(range(len(graph)), degree):
        dots = []
        weight = Fraction(1)
        for edge_index, run in groupby(choices):
            count = sum(1 for _ in run)
            (a, b), coupling = graph[edge_index]
            weight *= coupling ** count / factorial(count)
            if a != b:
                dots.extend([(a, b)] * count)
        yield tuple(dots), weight


def _convolve(a, b):
    return tuple(sum(a[k] * b[d - k] for k in range(d + 1)) for d in range(len(a)))


def _divide(a, b):
    quotient = []
    for d, coeff in enumerate(a):
        tail = sum(b[k] * quotient[d - k] for k in range(1, d + 1))
        quotient.append((coeff - tail) / b[0])
    return tuple(quotient)


def _series(size, edges, pairs, order, method):
    size, order = index(size), index(order)
    if size < 1 or order < 0:
        raise ValueError("positive vertex count and nonnegative order required")
    if method not in ("harmonic", "sphere"):
        raise ValueError("method must be 'harmonic' or 'sphere'")
    graph = _graph(edges, size)
    moment = _harmonic_engine() if method == "harmonic" else _sphere_engine()
    one = Observable()
    insertions = {one: None}
    triples = {}
    for name, (a, b) in pairs.items():
        a, b = _observable(a, size), _observable(b, size)
        triples[name] = (a, b, _product(a, b))
        insertions.update(dict.fromkeys(triples[name]))
    raw = {obs: [Fraction(0) for _ in range(order + 1)] for obs in insertions}
    for degree in range(order + 1):
        for dots, weight in _hamiltonian_terms(graph, degree):
            for obs, coeffs in raw.items():
                integral = moment(tuple(sorted(dots + obs.dots)), obs.components)
                if integral:
                    coeffs[degree] += weight * integral
    z = tuple(raw[one])
    z2 = _convolve(z, z)
    rows = {}
    for name, (a, b, ab) in triples.items():
        connected = tuple(x - y for x, y in
                          zip(_convolve(z, raw[ab]), _convolve(raw[a], raw[b])))
        rows[name] = {
            "Z": z, "N_A": tuple(raw[a]), "N_B": tuple(raw[b]), "N_AB": tuple(raw[ab]),
            "numerator": connected, "covariance": _divide(connected, z2),
        }
    return rows


def covariance_hte(n_vertices, edges, left, right, order, *, method="harmonic"):
    """Raw series, Z² Cov and Cov, each a tuple of Fraction in ascending order.

    edges accepts (i,j) or (i,j,J). left and right are Observable products.
    """
    return _series(n_vertices, edges, {"pair": (left, right)}, order, method)["pair"]


def _bond(i, j):
    return Observable(dots=((i, j),))


def _components(i, j, axis):
    return Observable(components=((i, axis), (j, axis)))


def bond_covariances(n_vertices, edges, first, second, order, *, method="harmonic"):
    """Bond-dot and longitudinal bond covariances for the same endpoint pairs."""
    pairs = {
        "dot_dot": (_bond(*first), _bond(*second)),
        "zz_zz": (_components(*first, "z"), _components(*second, "z")),
    }
    return _series(n_vertices, edges, pairs, order, method)


def hte_catalogue():
    """Fresh JSON-ready case metadata in checkpoint order. No contraction occurs."""
    def cycle(n):
        return tuple((i, (i + 1) % n) for i in range(n))

    def clique(n):
        return tuple(combinations(range(n), 2))

    cases = (
        ("dimer-identical", 2, ((0, 1, "3/2"),), (0, 1), (1, 0), 4),
        ("triangle-adjacent", 3, ((0, 1, "1/2"), (0, 2, "3/4"), (1, 2, "5/4")),
         (0, 1), (0, 2), 4),
        ("K4-disjoint", 4, clique(4), (0, 1), (2, 3), 3),
        ("C5-disjoint", 5, cycle(5), (0, 1), (2, 3), 3),
        ("bowtie-adjacent", 5, ((0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 0)),
         (0, 1), (0, 3), 3),
        ("K5-adjacent", 5, clique(5), (0, 1), (0, 2), 3),
        ("prism-disjoint", 6, ((0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3),
                               (0, 3), (1, 4), (2, 5)), (0, 1), (3, 4), 3),
        ("K6-identical", 6, clique(6), (0, 1), (0, 1), 2),
        ("C7-disjoint", 7, cycle(7), (0, 1), (3, 4), 5),
        ("K7-disjoint", 7, clique(7), (0, 1), (2, 3), 2),
    )
    records = []
    for i, (name, n, edges, first, second, order) in enumerate(cases):
        weights = [[u, v, str(w)] for (u, v), w in _graph(edges, n)]
        records.append({
            "case_index": i, "case_id": name, "n_vertices": n, "edges": weights,
            "first": list(first), "second": list(second), "order": order,
        })
    return records


def _encode(rows):
    return {name: {key: [str(x) for x in series] for key, series in row.items()}
            for name, row in rows.items()}


def iter_hte_cases(start_index=0):
    """Yield JSON-ready records, independently recomputing both exact routes.

    The inclusive start index may equal the catalogue length (an empty suffix).
    A disagreement is yielded with both full records and agree=False.
    """
    start_index = index(start_index)
    catalogue = hte_catalogue()
    if not 0 <= start_index <= len(catalogue):
        raise ValueError("start_index outside catalogue")
    for case in catalogue[start_index:]:
        args = tuple(case[k] for k in ("n_vertices", "edges", "first", "second", "order"))
        harmonic = _encode(bond_covariances(*args, method="harmonic"))
        sphere = _encode(bond_covariances(*args, method="sphere"))
        yield {**case, "harmonic": harmonic, "sphere": sphere, "agree": harmonic == sphere}
