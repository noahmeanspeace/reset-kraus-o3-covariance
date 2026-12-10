"""Postprocess the two independently computed HTE routes into finite-beta signs."""
from fractions import Fraction as Q

from scripts.storage import ROOT, read_json, write_json
from src.hte_enclosure import dyadic_sign


def main():
    records = read_json(ROOT / "gks2_o3/results/hte.json", [])
    results = []
    for r in records:
        if not r["agree"] or r["harmonic"] != r["sphere"]:
            raise ValueError("raw HTE routes disagree")
        norm = sum(abs(Q(w)) for i, j, w in r["edges"])
        for obs, raw in r["harmonic"].items():
            results.append({"case_id": r["case_id"], "observable": obs,
                            "order": r["order"], "bound_abs_H": str(norm),
                            "certificate": dyadic_sign(raw, norm)})
    write_json(ROOT / "gks2_o3/results/hte_finite_signs.json", results)


if __name__ == "__main__":
    main()
