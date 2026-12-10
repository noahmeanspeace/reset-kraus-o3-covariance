"""Left-extension of an actual word basis; bounded exact and modular passes."""
from fractions import Fraction
from math import gcd, isqrt, lcm

from wielandt.src.model import integer_lifts, natural, pack, parse


def _prime(p):
    natural(p, "prime", 2)
    if p > 2**31 - 1 or any(p % k == 0 for k in range(2, isqrt(p) + 1)):
        raise ValueError("prime must be prime and at most 2**31-1")


def _primitive(row):
    divisor = gcd(*row)
    return [v // divisor for v in row] if divisor > 1 else row


def _insert(vector, pivots, p):
    row = [v % p for v in vector] if p else list(vector)
    for j in range(len(row)):
        if not row[j]:
            continue
        if j not in pivots:
            if p:
                inv = pow(row[j], -1, p)
                row = [x * inv % p for x in row]
            else:
                row = _primitive(row)
            pivots[j] = row
            return True
        basis = pivots[j]
        a, b = row[j], basis[j]
        if p:
            row = [(x - a * y) % p for x, y in zip(row, basis)]
        else:
            common = gcd(a, b)
            row = _primitive([(b // common) * x - (a // common) * y
                              for x, y in zip(row, basis)])
    return False


def _annihilator(pivots, size):
    free = next(j for j in range(size) if j not in pivots)
    dual = [Fraction(0)] * size
    dual[free] = Fraction(1)
    for j in sorted(pivots, reverse=True):
        row = pivots[j]
        dual[j] = -sum((row[k] * dual[k] for k in range(j+1, size)), Fraction(0)) / row[j]
    den = lcm(*(x.denominator for x in dual))
    return _primitive([int(den * x) for x in dual])


def _layers(matrices, cap, p):
    d = len(matrices[0])
    size = d*d
    identity = [int(i == j) for i in range(d) for j in range(d)]
    basis = [((), identity)]
    pivots = {0: identity}
    edges = [[(i, j, x) for i, row in enumerate(a) for j, x in enumerate(row) if x]
             for a in integer_lifts(matrices)]
    for length in range(1, cap+1):
        next_basis, next_pivots = [], {}
        for word, product in basis:
            for letter, entries in enumerate(edges):
                child = [0] * size
                for i, j, x in entries:
                    for column in range(d):
                        child[i*d+column] += x * product[j*d+column]
                if p:
                    child = [v % p for v in child]
                if _insert(child, next_pivots, p):
                    next_basis.append(((letter,) + word, child))
        yield length, next_basis, pivots
        if len(next_basis) == size:
            return
        basis, pivots = next_basis, next_pivots


def modular_screen(kraus, max_length, prime=65521):
    """Ranks over a finite field. Only a full rank supplies an upper bound on i."""
    matrices = parse(kraus)
    natural(max_length, "max_length", 1)
    _prime(prime)
    size = len(matrices[0])**2
    ranks = [len(basis) for _, basis, _ in _layers(matrices, max_length, prime)]
    return {"prime": prime, "ranks": ranks,
            "upper_bound": len(ranks) if ranks[-1] == size else None}


def exact_span(kraus, max_length):
    """Return a JSON span transcript, including witnesses at first full rank."""
    matrices = parse(kraus)
    natural(max_length, "max_length", 1)
    size = len(matrices[0])**2
    result = {"schema": "wielandt.span.v1", "kraus": pack(matrices), "ranks": [],
              "index": None, "basis_words": [], "previous_annihilator": None}
    for length, basis, previous in _layers(matrices, max_length, None):
        result["ranks"].append(len(basis))
        if len(basis) == size:
            result["index"] = length
            result["basis_words"] = [list(w) for w, _ in basis]
            if size > 1:
                result["previous_annihilator"] = _annihilator(previous, size)
    return result


def certify(kraus, max_length):
    """Certify a bounded search, adding faithful PF data whenever full is reached."""
    from wielandt.src.perron import perron_witness

    span = exact_span(kraus, max_length)
    pf = perron_witness(span["kraus"]) if span["index"] is not None else None
    return {"schema": "wielandt.certificate.v1", "span": span, "perron": pf}
