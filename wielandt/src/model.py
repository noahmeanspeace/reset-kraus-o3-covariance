"""Exact real rational Kraus data. Matrices use row-major order throughout."""
from fractions import Fraction
from math import lcm


def rational(x):
    if isinstance(x, (bool, float, complex)):
        raise ValueError("supply an exact rational, e.g. '1/3'")
    return Fraction(x)


def parse(kraus):
    matrices = tuple(tuple(tuple(rational(x) for x in row) for row in a) for a in kraus)
    if not matrices or not matrices[0]:
        raise ValueError("at least one nonempty square Kraus matrix is required")
    d = len(matrices[0])
    if any(len(a) != d or any(len(row) != d for row in a) for a in matrices):
        raise ValueError("Kraus shapes must agree and be square")
    return matrices


def pack(matrices):
    return [[[str(x) for x in row] for row in a] for a in matrices]


def integer_lifts(matrices):
    """Individual nonzero scalar factors preserve every homogeneous word span."""
    lifts = []
    for a in matrices:
        den = lcm(*(v.denominator for row in a for v in row))
        lifts.append([[int(den * v) for v in row] for row in a])
    return lifts


def natural(value, label, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value
