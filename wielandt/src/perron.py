"""Construct faithful eigenmatrices over Q[r] from two matrix resolvents."""
from fractions import Fraction

from wielandt.src.model import parse
from wielandt.src.positive import proves_positive


def _krylov(matrices, x, sp):
    d = matrices[0].rows
    current = sp.eye(d)
    orbit, pivots = [], {}
    for degree in range(d*d + 1):
        row = list(current)
        coeff = [sp.S.Zero] * degree + [sp.S.One]
        for j in range(len(row)):
            v = row[j]
            if not v:
                continue
            if j not in pivots:
                pivots[j] = ([a/v for a in row], [a/v for a in coeff])
                break
            basis, tags = pivots[j]
            row = [a-v*b for a, b in zip(row, basis)]
            for i, tag in enumerate(tags):
                coeff[i] -= v*tag
        else:
            return orbit, sp.Poly.from_list(list(reversed(coeff)), x, domain=sp.QQ)
        orbit.append(current)
        current = sum((a*current*a.T for a in matrices), sp.zeros(d))
    raise ArithmeticError("missing Krylov relation")


def _residue(orbit, denom, factor, x, sp):
    # (z - Phi) times this polynomial matrix equals denom(z) I.
    m = denom.degree()
    weights = [sp.Poly.from_list([denom.nth(k) for k in range(m, j, -1)],
                                 x, domain=sp.QQ).rem(factor) for j in range(m)]
    def entry(i, j):
        return sum((w.mul_ground(a[i, j]) for a, w in zip(orbit, weights)),
                   sp.Poly(0, x, domain=sp.QQ)).rem(factor)

    scale = entry(0, 0).invert(factor)
    d = orbit[0].rows
    return [[list(reversed([str(c) for c in (entry(i,j)*scale).rem(factor).all_coeffs()]))
             for j in range(d)] for i in range(d)]


def perron_witness(kraus):
    """Requires a primitive CP map (call certify after a full-span witness)."""
    import sympy as sp

    matrices = [sp.Matrix(a) for a in parse(kraus)]
    x = sp.Symbol("x")
    orbit_r, den_r = _krylov(matrices, x, sp)
    orbit_l, den_l = _krylov([a.T for a in matrices], x, sp)
    isolate, _ = den_r.intervals(eps=sp.Rational(1, 2**40))[-1]
    a, b = isolate
    factors = den_r.factor_list()[1]
    if a == b:
        factor = next(f.monic() for f, _ in factors if f.eval(a) == 0)
    else:
        factor = next(f.monic() for f, _ in factors if f.eval(a)*f.eval(b) < 0)
    left = _residue(orbit_l, den_l, factor, x, sp)
    right = _residue(orbit_r, den_r, factor, x, sp)
    while True:
        lo, hi = Fraction(int(a.p), int(a.q)), Fraction(int(b.p), int(b.q))
        if lo > 0 and all(proves_positive(v, lo, hi) for v in (left, right)):
            break
        if a == b:
            raise ArithmeticError("rational PF root lacks faithful witnesses")
        a, b = factor.refine_root(a, b, steps=12)
    return {"schema": "wielandt.pf.v1", "poly": [str(v) for v in reversed(factor.all_coeffs())],
            "interval": [str(lo), str(hi)], "left": left, "right": right}
