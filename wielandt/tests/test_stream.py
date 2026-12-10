from copy import deepcopy
import json

import pytest

from wielandt import candidate_at, catalogue_size, iter_search, verify_record


def test_checkpoint_roundtrip_and_threshold():
    cfg = {"seed": 7, "min_index": 3, "max_length": 4}
    stream = iter_search(2, start=0, stop=3, **cfg)
    first = next(stream)
    saved = json.loads(json.dumps(first))
    assert saved["status"] == "below_threshold"
    assert saved["certificate"] is None and saved["index"] is None
    assert verify_record(saved)
    resume = list(iter_search(2, start=saved["next_cursor"], stop=3, **cfg))
    assert list(stream) == resume
    assert resume[0]["status"] == "certified" and resume[0]["index"] == 3
    assert verify_record(resume[0])


def test_capped_record_and_cursor_provenance():
    rec = next(iter_search(3, start=1, stop=2, max_length=2, min_index=7))
    assert rec["status"] == "unresolved" and rec["index"] is None
    assert verify_record(rec)
    for field, value in [("next_cursor", 15), ("status", "certified"),
                         ("screen", {"prime": 65521, "ranks": [2,9], "upper_bound": 2})]:
        bad = deepcopy(rec)
        bad[field] = value
        with pytest.raises(ValueError):
            verify_record(bad)
    bad = deepcopy(rec)
    bad["certificate"]["span"]["ranks"].pop()
    with pytest.raises(ValueError):
        verify_record(bad)


def test_catalogue_seek_and_families():
    d = 3
    entries = [candidate_at(d, i) for i in range(9)]
    assert [v["family"] for v in entries] == [
        "sanz", "reset", "yu", "edge_coloring", "cycle_unit", "weighted_reset",
        "sparse_perturbation", "three_kraus", "rational_control"]
    assert entries[-1] == candidate_at(d, 8, seed=0)
    assert entries[-1] != candidate_at(d, 8, seed=23)
    count = catalogue_size(d)
    assert candidate_at(d, count-1)["family"] == "sparse_perturbation"
    assert list(iter_search(d, start=count)) == []
    with pytest.raises(IndexError):
        candidate_at(d, count)
