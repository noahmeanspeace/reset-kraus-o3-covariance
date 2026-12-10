"""Replay all sampled points with twice the polar and angular resolution."""
from scripts.storage import ROOT, read_json, write_json
from src.runtime_budget import limit_job


def main():
    job, budget = limit_job(workers=0)
    from gks2_o3.src import finite_beta_hunt as h
    from scripts.finite_worker import alarm_sink
    out = ROOT / "gks2_o3/results"
    rows = read_json(out / "finite.json", [])
    events_path, alarms_path = out / "confirmation_log.json", ROOT / "results/ALARM_CANDIDATES.json"
    events, alarms = read_json(events_path, []), read_json(alarms_path, [])
    store = alarm_sink(events, events_path, alarms, alarms_path, lambda: None)
    cases = {c.case_id:c for c in h.finite_cases()}
    checked = []
    spot = []
    for r in rows:
        case = cases[r["case_id"]]
        n = r["coverage"]["nodes"]*2
        alternate = h._geometry(case, n, True)
        largest = dict.fromkeys(h.OBSERVABLES, 0.)
        minima = dict.fromkeys(h.OBSERVABLES, float("inf"))
        for trial in r["trace"]:
            beta, j = trial["beta"], trial["couplings"]
            eff = h._effective(case, beta, j)
            moments = h._float_moments(case, eff, alternate)
            h._gate(case, {k:trial[k] for k in ("beta", "couplings", "evaluation", "phase")},
                    n, moments, lambda: h.finite_moments(case, beta, j, nodes=2*n),
                    lambda q, m: h.independent_moments(case, beta, j, order=q, modes=m), store)
            for name in h.OBSERVABLES:
                value = moments[name]["covariance"]
                delta = abs(value - trial["raw_covariances"][name])
                largest[name] = max(largest[name], delta)
                minima[name] = min(minima[name], value)
        checked.append({"case_id": case.case_id, "samples": len(r["trace"]),
                        "nodes": n, "largest_abs_change": largest, "sample_minima": minima})
        if case.case_id in ("finite-bowtie-adjacent", "finite-W4-spokes"):
            trial = (r["best"]["dot_dot"] if case.case_id == "finite-bowtie-adjacent" else
                     next(t for t in r["trace"] if t["phase"] == "uniform_weak"))
            beta, j = trial["beta"], trial["couplings"]
            mp_results = h.independent_moments(case, beta, j, order=12, modes=10)
            floats = h.finite_moments(case, beta, j, nodes=n, alternate=True)
            h._gate(case, {k:trial[k] for k in ("beta", "couplings", "evaluation", "phase")},
                    n, mp_results, lambda: h.finite_moments(case, beta, j, nodes=2*n),
                    lambda q, m: h.independent_moments(case, beta, j, order=q, modes=m), store)
            spot.append({"case_id": case.case_id, "beta": beta, "couplings": j,
                         "mp_dps": 50, "polar_order": 12, "fourier_cutoff": 10,
                         "independent": mp_results, "doubled": floats})
    write_json(out / "finite_refinement.json", {"cases":checked, "spot_checks":spot})
    from scripts.run_search import update_summary
    update_summary()


if __name__ == "__main__":
    main()
