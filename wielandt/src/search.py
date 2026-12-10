"""Deterministic, checkpointable, one-record-per-candidate search API."""
from wielandt.src.catalogue import candidate_at, catalogue_size
from wielandt.src.certify_exact import certify, modular_screen
from wielandt.src.model import natural


def iter_search(dimension, *, start=0, stop=None, seed=0, max_length=None,
                min_index=1, prime=65521):
    d = natural(dimension, "dimension", 2)
    cap = d*d+1 if max_length is None else natural(max_length, "max_length", 1)
    natural(min_index, "min_index", 1)
    natural(seed, "seed")
    size = catalogue_size(d)
    end = size if stop is None else min(size, natural(stop, "stop"))
    for cursor in range(natural(start, "start"), end):
        candidate = candidate_at(d, cursor, seed=seed)
        screen = modular_screen(candidate["kraus"], cap, prime)
        upper = screen["upper_bound"]
        cert, index = None, None
        if upper is not None and upper < min_index:
            status = "below_threshold"
        else:
            cert = certify(candidate["kraus"], upper or cap)
            index = cert["span"]["index"]
            if index is None:
                status = "unresolved"
            elif index >= min_index:
                status = "certified"
            else:
                status = "below_threshold"
        yield {"schema": "wielandt.search.v1", "cursor": cursor, "next_cursor": cursor+1,
               "config": {"dimension": d, "seed": seed, "max_length": cap,
                          "min_index": min_index, "prime": prime},
               "candidate": candidate, "screen": screen, "status": status,
               "index": index, "certificate": cert}
