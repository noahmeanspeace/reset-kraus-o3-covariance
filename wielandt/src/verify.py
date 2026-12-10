"""Independent replay from CP powers, reshuffled Choi matrices and Q[x] identities."""
from fractions import Fraction

from wielandt.src.model import natural, parse, rational
from wielandt.src.positive import proves_positive


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _rank(m):
    return m.to_DM().rank()


def _span(span, sp):
    require(span["schema"] == "wielandt.span.v1", "unknown span schema")
    matrices = [sp.Matrix(a) for a in parse(span["kraus"])]
    d = matrices[0].rows
    n = d*d
    ranks = span["ranks"]
    require(isinstance(ranks, list) and ranks, "missing rank transcript")
    transfer = sum((sp.kronecker_product(a, a) for a in matrices), sp.zeros(n))
    power = sp.eye(n)
    identity = sp.eye(d).reshape(n, 1)
    previous = identity * identity.T
    for k, claimed in enumerate(ranks, 1):
        natural(claimed, "rank")
        power = power * transfer
        # C[(i,j),(k,l)] = Phi^m(E_jl)[i,k]; C is a real Gram matrix.
        choi = sp.Matrix(n, n, lambda s,t:
                         power[(s//d)*d + t//d, (s%d)*d + t%d])
        rank = _rank(choi)
        require(rank == claimed, f"Choi rank disagrees at length {k}")
        if rank == n:
            require(k == len(ranks) and type(span["index"]) is int and span["index"] == k,
                    "incorrect first-full index")
            words = span["basis_words"]
            require(isinstance(words, list) and len(words) == n, "incorrect basis size")
            columns = []
            for word in words:
                require(isinstance(word, list) and len(word) == k, "wrong witness length")
                product = sp.eye(d)
                for letter in reversed(word):
                    natural(letter, "letter")
                    require(letter < len(matrices), "unknown letter")
                    product = matrices[letter] * product
                columns.append(product.reshape(n, 1))
            require(_rank(sp.Matrix.hstack(*columns)) == n, "dependent full-span words")
            if n == 1:
                require(span["previous_annihilator"] is None, "unexpected scalar obstruction")
            else:
                dual = span["previous_annihilator"]
                require(isinstance(dual, list) and len(dual) == n, "wrong obstruction size")
                v = sp.Matrix([rational(t) for t in dual])
                require(any(v) and previous*v == sp.zeros(n, 1), "invalid obstruction")
            return matrices
        previous = choi
    require(span["index"] is None and span["basis_words"] == []
            and span["previous_annihilator"] is None, "capped transcript claims fullness")
    return matrices


def _perron(matrices, data, sp):
    require(data["schema"] == "wielandt.pf.v1", "unknown PF schema")
    x = sp.Symbol("x")
    def poly(coeff):
        require(isinstance(coeff, list) and coeff, "empty polynomial")
        return sp.Poly.from_list([rational(c) for c in reversed(coeff)], x, domain=sp.QQ)

    modulus = poly(data["poly"])
    require(modulus.degree() >= 1 and modulus.is_sqf, "invalid root polynomial")
    lo, hi = map(rational, data["interval"])
    require(0 < lo <= hi, "PF interval must be positive and ordered")
    if lo == hi:
        require(modulus.eval(lo) == 0, "point interval misses the root")
    else:
        require(modulus.eval(lo)*modulus.eval(hi) < 0 and modulus.count_roots(lo, hi) == 1,
                "interval does not isolate one root")
    d = matrices[0].rows
    zero = sp.Poly(0, x, domain=sp.QQ)
    variable = sp.Poly(x, x, domain=sp.QQ)
    for side in ("left", "right"):
        encoded = data[side]
        require(len(encoded) == d and all(len(row) == d for row in encoded), "PF shape")
        entries = [[poly(t) for t in row] for row in encoded]
        require(all(entries[i][j] == entries[j][i] for i in range(d) for j in range(i)),
                "PF matrix is not symmetric")
        require(proves_positive(encoded, lo, hi), "interval does not prove positivity")
        operators = [a.T for a in matrices] if side == "left" else matrices
        # Check the original Kraus sandwich entry by entry in Q[x]/(modulus).
        supports = [[[(j, a[i,j]) for j in range(d) if a[i,j]] for i in range(d)]
                    for a in operators]
        for i in range(d):
            for j in range(i+1):
                value = zero
                for rows in supports:
                    for h, b in rows[i]:
                        for k, c in rows[j]:
                            value += entries[h][k].mul_ground(b*c)
                require((value-variable*entries[i][j]).rem(modulus).is_zero,
                        f"{side} eigenmatrix residual at ({i},{j})")


def verify_certificate(certificate):
    """Return True or raise ValueError. Requires only SymPy, no producer functions."""
    import sympy as sp

    try:
        require(certificate["schema"] == "wielandt.certificate.v1", "unknown certificate")
        matrices = _span(certificate["span"], sp)
        if certificate["span"]["index"] is None:
            require(certificate["perron"] is None, "unexpected PF claim")
        else:
            _perron(matrices, certificate["perron"], sp)
    except (KeyError, TypeError, IndexError, ArithmeticError) as e:
        raise ValueError("malformed certificate") from e
    return True
