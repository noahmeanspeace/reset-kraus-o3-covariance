from fractions import Fraction
import mpmath as mp
import sympy as sp

from src.triangle_enclosure import monomial_legendre, triangle_enclosures


def test_legendre_factor():
    x = sp.symbols("x")
    for n in range(6):
        for ell in range(6):
            p = sp.integrate(x**n * sp.legendre(ell, x), (x, -1, 1))/2
            assert p == monomial_legendre(n, ell)


def test_rational_enclosure_against_conditional_integral():
    intervals = triangle_enclosures(["1/2", "3/4", "5/4"], 18)
    with mp.workdps(50):
        a, b, c = mp.mpf(".5"), mp.mpf(".75"), mp.mpf("1.25")

        def weights(t):
            r = mp.sqrt(b*b + c*c + 2*b*c*t)
            partition = mp.exp(a*t)*mp.sinh(r)/r
            scale = (mp.coth(r) - 1/r)/r
            return partition, scale*(b+c*t), scale*(c+b*t)

        def integral(f):
            return mp.quad(lambda t: f(t, *weights(t)), [-1, 1])

        z = integral(lambda t, w, y, s: w)
        mx = integral(lambda t, w, y, s: w*t)/z
        my = integral(lambda t, w, y, s: w*y)/z
        mz = integral(lambda t, w, y, s: w*s)/z
        xy = integral(lambda t, w, y, s: w*t*y)/z
        for name, value in (("dot", xy-mx*my), ("z", (2*xy+mz)/15-mx*my/9)):
            low, high = intervals[name]
            assert 0 < low < high and high-low < Fraction(1, 10**13)
            assert mp.mpf(low.numerator)/low.denominator < value < mp.mpf(high.numerator)/high.denominator
