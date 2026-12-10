"""Rational enclosure of two finite-temperature covariances on the triangle."""
from fractions import Fraction as Q
from math import factorial, prod


def monomial_legendre(power, ell):
    if power < ell or (power - ell) % 2:
        return Q(0)
    return Q(factorial(power), prod(range(power - ell, 0, -2)) *
             prod(range(power + ell + 1, 0, -2)))


def truncated_kernel(coupling, insertion, degree):
    return [sum(coupling**k / factorial(k) * monomial_legendre(k + insertion, ell)
                for k in range(degree + 1)) for ell in range(degree + 2)]


def interval_product(x, y):
    values = [a*b for a in x for b in y]
    return min(values), max(values)


def triangle_enclosures(couplings, degree):
    """Edges 01,02,12 in this order; observables on first two bonds."""
    weights = list(map(Q, couplings))
    if len(weights) != 3 or degree < 1 or any(abs(a) >= degree + 2 for a in weights):
        raise ValueError("require three couplings with |K| < degree+2")
    tails = [abs(a)**(degree+1) / factorial(degree+1) /
             (1 - abs(a) / (degree+2)) for a in weights]
    bounds = [sum(abs(a)**k / factorial(k) for k in range(degree+1)) + tail
              for a, tail in zip(weights, tails)]
    eps = sum(tails[i] * prod(bounds[j] for j in range(3) if i != j)
              for i in range(3))
    kernels = [[truncated_kernel(a, s, degree) for s in (0, 1)] for a in weights]

    def raw(s):
        coeffs = zip(*(kernels[i][bit] for i, bit in enumerate(s)))
        center = sum((2*ell+1) * prod(row) for ell, row in enumerate(coeffs))
        return (center - eps, center + eps)

    zlo, zhi = raw((0, 0, 0))
    if zlo <= 0:
        raise ValueError("polynomial enclosure did not resolve the partition function")

    def moment(s):
        return interval_product(raw(s), (1/zhi, 1/zlo))

    ab = interval_product(moment((1, 0, 0)), moment((0, 1, 0)))
    cross = moment((1, 1, 0))
    last = moment((0, 0, 1))
    dot = (cross[0] - ab[1], cross[1] - ab[0])
    component = tuple((2*cross[i]+last[i])/15 - ab[1-i]/9 for i in (0, 1))
    return {"dot": dot, "z": component}
