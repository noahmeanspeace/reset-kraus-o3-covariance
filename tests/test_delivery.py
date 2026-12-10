import json
from fractions import Fraction
from pathlib import Path

from scripts import storage
from src.hte_enclosure import enclose_raw_covariance
from wielandt.src.catalogue import catalogue_size
from wielandt.src.verify import verify_certificate


ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def test_checkpoint_replace_retries_with_previous_value_intact(tmp_path, monkeypatch):
    path = tmp_path / "sample.json"
    storage.write_json(path, {"complete": False})
    tries = []
    replace = storage.os.replace

    def busy_once(temp, target):
        tries.append(1)
        assert json.loads(path.read_text()) == {"complete": False}
        if len(tries) == 1:
            raise PermissionError("opening reader")
        return replace(temp, target)

    monkeypatch.setattr(storage.os, "replace", busy_once)
    storage.write_json(path, {"complete": True})
    assert json.loads(path.read_text()) == {"complete": True} and len(tries) == 2
    assert list(tmp_path.iterdir()) == [path]


def test_a_coverage_and_certificate_replay():
    data = read("wielandt/results/checkpoint.json")
    assert data["complete"]
    rows = data["samples"]
    assert [(d, r["cursor"]) for d in (2,3,4,5) for r in rows if r["dimension"] == d] == [
        (d, i) for d in (2,3,4,5) for i in range(catalogue_size(d))]
    certified = [r for r in rows if r["status"] == "certified"]
    for row in certified:
        bundle = read("wielandt/results/" + row["file"])
        certificate = bundle["record"]["certificate"]
        assert verify_certificate(certificate)
        assert row["q_index"] == certificate["span"]["index"]
        previous, current = certificate["span"]["ranks"][-2:]
        assert previous < current == row["dimension"]**2
    assert {str(d):max(r["q_index"] for r in certified if r["dimension"] == d)
            for d in (2,3,4,5)} == data["best"]


def test_spin_hte_and_certificates_from_artifacts():
    hte = {r["case_id"]: r for r in read("gks2_o3/results/hte.json")}
    certs = read("gks2_o3/results/hte_finite_signs.json")
    assert all(r["agree"] and r["harmonic"] == r["sphere"] for r in hte.values())
    assert len(hte) == 10 and len(certs) == 20
    assert sum(bool(r["certificate"]) for r in certs) == 19
    for row in certs:
        cert = row["certificate"]
        if cert is None:
            assert (row["case_id"], row["observable"]) == ("bowtie-adjacent", "dot_dot")
            continue
        r = hte[row["case_id"]]
        raw = r["sphere"][row["observable"]]
        bound = sum(abs(Fraction(w)) for a, b, w in r["edges"])
        low, high = enclose_raw_covariance(raw, bound, cert["beta"])
        assert [str(low), str(high)] == cert["interval"] and 0 < low <= high


def test_spin_grid_refined_and_complete():
    rows = read("gks2_o3/results/finite.json")
    rerun = read("gks2_o3/results/finite_refinement.json")["cases"]
    assert [r["case_id"] for r in rows] == [r["case_id"] for r in rerun]
    assert sum(r["evaluations"] for r in rows) == 576
    for a, b in zip(rows, rerun):
        assert len(a["trace"]) == a["evaluations"] == b["samples"]
        assert b["nodes"] == 2*a["coverage"]["nodes"]
        for name in ("dot_dot", "zz_zz"):
            assert b["largest_abs_change"][name] < 2e-12
            assert b["sample_minima"][name] >= -1e-7
        assert all(min(t["couplings"]) >= 0 for t in a["trace"])
    assert read("results/ALARM_CANDIDATES.json") == []
    assert read("gks2_o3/results/confirmation_log.json") == []


def test_shared_resource_envelope_and_terminal_state():
    run = read("results/run_both.json")
    b = run["budget"]
    assert run["status"] == "complete" and b["max_compute_workers"] == 2
    assert b["aggregate_resident_cap_bytes"] <= b["available_bytes"] // 10
    assert run["peak_commit_bytes"] <= b["commit_cap_bytes"] <= b["available_commit_bytes"] // 10
    assert b["priority"] == "idle" and 0 < b["cpu_percent_machine_cap"] <= 10
    assert read("gks2_o3/results/checkpoint.json")["complete"]
