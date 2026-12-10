from scripts.storage import ROOT, write_json
from src.triangle_enclosure import triangle_enclosures


def main():
    couplings = ["1/2", "3/4", "5/4"]
    degree = 18
    bounds = triangle_enclosures(couplings, degree)
    write_json(ROOT / "results/triangle_enclosure.json", {
        "edges": [[0, 1], [0, 2], [1, 2]], "beta_J": couplings,
        "observables": [[0, 1], [0, 2]], "taylor_degree_per_bond": degree,
        "exact_intervals": {k: list(map(str, v)) for k, v in bounds.items()},
        "decimal_midpoints": {k: float(sum(v)/2) for k, v in bounds.items()},
        "widths": {k: float(v[1]-v[0]) for k, v in bounds.items()}})


if __name__ == "__main__":
    from src.runtime_budget import limit_job
    job, _ = limit_job(workers=0)
    main()
