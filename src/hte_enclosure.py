"""Rigorous rational Taylor remainders for an entire finite spin graph."""
from fractions import Fraction as Q
from math import factorial

from src.triangle_enclosure import interval_product


def enclose_raw_covariance(raw, total_abs_coupling, beta):
    """Return a closed rational interval, or None if Z has no positive bound.

    All four input series are unnormalized, with the infinite-temperature spin
    probability measure. Both observables and their product are bounded by one.
    """
    beta = Q(beta)
    keys = ("Z", "N_A", "N_B", "N_AB")
    degree = len(raw["Z"]) - 1
    if degree < 0 or any(len(raw[k]) != degree+1 for k in keys):
        raise ValueError("inconsistent polynomial orders")
    s = abs(beta) * Q(total_abs_coupling)
    if s < 0:
        raise ValueError("negative absolute coupling budget")
    if s >= degree + 2:
        return None
    tail = s**(degree+1) / factorial(degree+1) / (1 - s/(degree+2))

    def enclose(key):
        p = sum(Q(c)*beta**i for i, c in enumerate(raw[key]))
        return p-tail, p+tail

    lo, hi = enclose("Z")
    if lo <= 0:
        return None
    inv_z = 1/hi, 1/lo
    a, b, ab = (interval_product(enclose(k), inv_z) for k in keys[1:])
    prod_ab = interval_product(a, b)
    return ab[0]-prod_ab[1], ab[1]-prod_ab[0]


def dyadic_sign(raw, total_abs_coupling):
    """Largest tested beta among 1,1/2,...,2^-48 with a separated sign."""
    for j in range(49):
        beta = Q(1, 2**j)
        val = enclose_raw_covariance(raw, total_abs_coupling, beta)
        if val is not None and (val[0] > 0 or val[1] < 0):
            return {"beta": str(beta), "interval": list(map(str, val)),
                    "sign": 1 if val[0] > 0 else -1}
    return None
