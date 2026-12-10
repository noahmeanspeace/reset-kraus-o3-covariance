"""A finite, random-access catalogue of exact rational Kraus tuples."""
from hashlib import shake_256

from wielandt.src.model import natural


def _zeros(d):
    return [[0]*d for _ in range(d)]


def _shift(d):
    a = _zeros(d)
    for j in range(d-1):
        a[j+1][j] = 1
    return a


def sanz_pair(d):
    natural(d, "dimension", 2)
    a, b = _shift(d), _zeros(d)
    a[0][-1] = b[1][-1] = 1
    return [a, b]


def reset_pair(d):
    natural(d, "dimension", 2)
    a, b = _shift(d), _zeros(d)
    b[0][-1] = b[1][-1] = 1
    return [a, b]


def yu_pair(d):
    """Yi Yu v1, main theorem, translated to zero-based indices."""
    natural(d, "dimension", 3)
    a, b = sanz_pair(d)
    a[1][-1] = a[0][-1] = 1
    a[2][1] = 0
    b[1][-1] = 0
    b[2][1] = 1
    return [a, b]


def _family_sizes(d):
    return [("edge_coloring", 2**d - 1), ("cycle_unit", d*d),
            ("weighted_reset", 4*(d-1)), ("sparse_perturbation", 8*d*d),
            ("three_kraus", 2*d*d), ("rational_control", d*d)]


def catalogue_size(dimension):
    d = natural(dimension, "dimension", 2)
    return (3 if d >= 3 else 2) + sum(n for _, n in _family_sizes(d))


def _sample(d, seed, family, ordinal):
    # Deterministic local bytes; unrelated workers/requests share no RNG state.
    return shake_256(f"wielandt/v1/{d}/{seed}/{family}/{ordinal}".encode("ascii")).digest(4*d*d+12)


def candidate_at(dimension, cursor, *, seed=0):
    d = natural(dimension, "dimension", 2)
    natural(cursor, "cursor")
    natural(seed, "seed")
    anchors = [("sanz", sanz_pair), ("reset", reset_pair)]
    if d >= 3:
        anchors.append(("yu", yu_pair))
    if cursor < len(anchors):
        name, make = anchors[cursor]
        return {"family": name, "ordinal": 0, "kraus": make(d)}
    # Interleave one item of each family per round. Seek by binary search.
    offset = cursor - len(anchors)
    families = _family_sizes(d)
    if offset >= sum(n for _, n in families):
        raise IndexError("catalogue exhausted")
    low, high = 0, max(n for _, n in families)
    while high-low > 1:
        mid = (low+high)//2
        if sum(min(n, mid) for _, n in families) <= offset:
            low = mid
        else:
            high = mid
    ordinal = low
    slot = offset - sum(min(n, ordinal) for _, n in families)
    family = [name for name, n in families if n > ordinal][slot]
    if family == "edge_coloring":
        # Fix the first edge to color zero to quotient by exchanging letters.
        edges = [((j+1)%d, j) for j in range(d)] + [(1, d-1)]
        matrices = [_zeros(d), _zeros(d)]
        mask = 2*(ordinal+1)
        for bit, (i,j) in enumerate(edges):
            matrices[(mask >> bit) & 1][i][j] = 1
    elif family == "cycle_unit":
        a, b = sanz_pair(d)
        b[1][-1] = 0
        b[ordinal//d][ordinal%d] = 1
        matrices = [a, b]
    elif family == "weighted_reset":
        a, b = _shift(d), _zeros(d)
        j, weight = divmod(ordinal, 4)
        b[0][-1] = 1
        b[j+1][-1] = (-2, -1, 1, 2)[weight]
        matrices = [a, b]
    elif family == "sparse_perturbation":
        layer, cell = divmod(ordinal, d*d)
        matrices = (reset_pair if layer < 4 else sanz_pair)(d)
        matrices[(layer//2)%2][cell//d][cell%d] += (-1, 1)[layer%2]
    elif family == "three_kraus":
        section, cell = divmod(ordinal, d*d)
        matrices = (reset_pair if section == 0 else sanz_pair)(d)
        c = _zeros(d)
        c[cell//d][cell%d] = 1
        matrices.append(c)
    else:
        data = _sample(d, seed, family, ordinal)
        choices = (0, 0, 0, 1, -1, "1/2", "-2/3", 2)
        matrices = [[[choices[data[h*d*d+i*d+j] % len(choices)] for j in range(d)]
                     for i in range(d)] for h in range(2)]
    return {"family": family, "ordinal": ordinal, "kraus": matrices}
