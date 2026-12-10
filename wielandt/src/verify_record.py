"""Replay modular ranks by right extension over GF(p) and verify exact claims."""
import json

from wielandt.src.catalogue import candidate_at
from wielandt.src.model import integer_lifts, natural, parse
from wielandt.src.verify import require, verify_certificate


def _modular_ranks(kraus, cap, p, sp):
    natural(p, "prime", 2)
    require(p <= 2**31-1 and sp.isprime(p), "modulus is not a supported prime")
    matrices = [sp.Matrix(a) for a in integer_lifts(parse(kraus))]
    d = matrices[0].rows
    field = sp.GF(p)
    basis = [sp.eye(d)]
    ranks = []
    for _ in range(cap):
        children = [(b*a).applyfunc(lambda v: v % p) for b in basis for a in matrices]
        if children:
            columns = sp.Matrix.hstack(*(b.reshape(d*d, 1) for b in children))
            _, pivots = columns.to_DM().convert_to(field).rref()
            basis = [children[i] for i in pivots]
        ranks.append(len(basis))
        if len(basis) == d*d:
            break
    return ranks


def verify_record(record):
    """Verify candidate provenance, cursor, screen, certificate and disposition."""
    import sympy as sp

    try:
        require(record["schema"] == "wielandt.search.v1", "unknown record schema")
        cfg = record["config"]
        d = natural(cfg["dimension"], "dimension", 2)
        cap = natural(cfg["max_length"], "max_length", 1)
        minimum = natural(cfg["min_index"], "min_index", 1)
        cursor = natural(record["cursor"], "cursor")
        require(natural(record["next_cursor"], "next_cursor") == cursor+1, "invalid next cursor")
        expected = candidate_at(d, cursor, seed=cfg["seed"])
        require(json.dumps(record["candidate"], sort_keys=True) == json.dumps(expected, sort_keys=True),
                "candidate does not match stream coordinates")
        kraus = expected["kraus"]
        ranks = _modular_ranks(kraus, cap, cfg["prime"], sp)
        upper = len(ranks) if ranks[-1] == d*d else None
        expected_screen = {"ranks": ranks, "upper_bound": upper, "prime": cfg["prime"]}
        require(json.dumps(record["screen"], sort_keys=True) == json.dumps(expected_screen, sort_keys=True),
                "modular screen disagrees")
        cert = record["certificate"]
        index = None
        if upper is not None and upper < minimum:
            status = "below_threshold"
            require(cert is None, "unexpected certificate for a screened record")
        else:
            verify_certificate(cert)
            span = cert["span"]
            require(parse(span["kraus"]) == parse(kraus), "certificate candidate mismatch")
            index = span["index"]
            if index is None:
                require(upper is None and len(span["ranks"]) == cap, "incorrect cutoff")
                status = "unresolved"
            else:
                require(index <= (upper or cap), "index exceeds certified upper bound")
                status = "certified" if index >= minimum else "below_threshold"
        require(record["status"] == status and type(record["index"]) is type(index)
                and record["index"] == index, "record disposition mismatch")
    except (KeyError, IndexError, TypeError, ArithmeticError) as e:
        raise ValueError("malformed record") from e
    return True
