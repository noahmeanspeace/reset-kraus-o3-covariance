"""High precision diagnostics for the recorded PF root, raw map and TP gauge."""
from fractions import Fraction

from wielandt.src.model import natural, parse


def residuals(certificate, dps=80):
    """Return JSON decimal strings; exact acceptance is handled by verify_certificate."""
    import mpmath

    natural(dps, "dps", 20)
    ctx = mpmath.mp.clone()
    ctx.dps = dps + 12
    pf = certificate["perron"]
    if pf is None:
        raise ValueError("a full-span certificate is required")
    coeff = list(map(Fraction, pf["poly"]))
    lo, hi = map(Fraction, pf["interval"])
    def evaluate(poly, x):
        result = 0
        for a in reversed(poly):
            result = result*x + a
        return result

    sign = evaluate(coeff, lo)
    while hi-lo > Fraction(1, 10**(dps+10)) * min(lo, 1):
        mid = (lo+hi)/2
        val = evaluate(coeff, mid)
        if not val:
            lo = hi = mid
        elif val*sign > 0:
            lo = mid
        else:
            hi = mid

    def number(v):
        q = Fraction(v)
        return ctx.mpf(q.numerator)/q.denominator

    root = number((lo+hi)/2)
    def build(side):
        return ctx.matrix([[evaluate([number(c) for c in p], root) for p in row]
                           for row in pf[side]])

    left, right = build("left"), build("right")
    matrices = [ctx.matrix([[number(x) for x in row] for row in a])
                for a in parse(certificate["span"]["kraus"])]
    d = left.rows
    apply = lambda ops, v: sum((a*v*a.T for a in ops), ctx.zeros(d))
    s = ctx.cholesky(left).T
    s_inv = s**-1
    tp = [s*a*s_inv/ctx.sqrt(root) for a in matrices]
    fixed = s*right*s.T
    trace = sum(fixed[i,i] for i in range(d))
    fixed /= trace
    values = {
        "rho": root,
        "left_relative": ctx.norm(apply([a.T for a in matrices], left)-root*left)/ctx.norm(root*left),
        "right_relative": ctx.norm(apply(matrices, right)-root*right)/ctx.norm(root*right),
        "tp": ctx.norm(apply([a.T for a in tp], ctx.eye(d))-ctx.eye(d)),
        "stationary": ctx.norm(apply(tp, fixed)-fixed),
        "trace_error": abs(sum(fixed[i,i] for i in range(d))-1),
    }
    return {key: ctx.nstr(v, dps) for key, v in values.items()}
