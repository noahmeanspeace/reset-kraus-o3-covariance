"""Internal worker. Use scripts/run_search.py to establish the shared job first."""
import os
import sys
from fractions import Fraction
from pathlib import Path

from scripts.storage import ROOT, read_json, write_json


def run_a():
    from wielandt.src.catalogue import catalogue_size
    from wielandt.src.search import iter_search
    from wielandt.src.verify_record import verify_record
    from wielandt.src.residuals import residuals
    out = ROOT / "wielandt/results"
    path = out / "checkpoint.json"
    state = read_json(path, {"format": 1, "samples": [], "best": {}, "complete": False})
    if state["format"] != 1:
        raise ValueError("unrecognized search checkpoint")
    samples, best = state["samples"], state["best"]
    for d in (2, 3, 4, 5):
        start = sum(row["dimension"] == d for row in samples)
        for i in range(start, catalogue_size(d)):
            # Audit literature anchors even when they tie. A modular full rank
            # before the active threshold safely excludes a new local record.
            threshold = 1 if i < (2 if d == 2 else 3) else best.get(str(d), 0)+1
            rec = next(iter_search(d, start=i, stop=i+1, min_index=threshold,
                                   max_length=d*d+2*d-3))
            s, cert = rec["screen"], rec["certificate"]
            row = {"dimension": d, "cursor": i, "family": rec["candidate"]["family"],
                   "ordinal": rec["candidate"]["ordinal"], "status": rec["status"],
                   "modular_upper": s["upper_bound"], "q_index": rec["index"],
                   "last_mod_rank": s["ranks"][-1], "threshold": threshold}
            if rec["status"] == "certified":
                verify_record(rec)
                res = residuals(cert, dps=60)
                if any(float(x) > 1e-48 for k, x in res.items() if k != "rho"):
                    raise ArithmeticError("PF or channel normalization residual too large")
                rel = Path("records") / f"d{d}_{i:03d}.json"
                write_json(out / rel, {"record": rec, "diagnostics_60_digits": res})
                row["file"] = rel.as_posix()
                best[str(d)] = max(best.get(str(d), 0), rec["index"])
            samples.append(row)
            state["summary"] = (f"已筛 {len(samples)} 个目录项。逐维独立复核的固定长度下界为 " +
                                "，".join(f"D={k} 时 {v}" for k, v in best.items()) + "。")
            if i % 8 == 0 or "file" in row or i+1 == catalogue_size(d):
                write_json(path, state)
    state["complete"] = True
    write_json(path, state)


def run_b():
    from gks2_o3.src.hte_exact import iter_hte_cases
    out = ROOT / "gks2_o3/results"
    check = out / "checkpoint.json"
    hte_path = out / "hte.json"
    finite_path = out / "finite.json"
    events_path = out / "confirmation_log.json"
    alarms_path = ROOT / "results/ALARM_CANDIDATES.json"
    hte = read_json(hte_path, [])
    finite = read_json(finite_path, [])
    events = read_json(events_path, [])
    alarms = read_json(alarms_path, [])
    write_json(alarms_path, alarms)
    write_json(events_path, events)

    def save_state(complete=False):
        n_agree = sum(h["agree"] for h in hte)
        text = (f"{len(hte)} 个高温图例，其中 {n_agree} 个的全部原始矩与协方差系数通过双路线精确核验。"
                f"已完成 {len(finite)} 个有限温度优化图例，触发复核 {len(events)} 项，"
                f"通过报警门禁 {len(alarms)} 项。")
        write_json(check, {"hte_next": len(hte), "finite_next": len(finite),
                           "complete": complete, "summary": text})

    for record in iter_hte_cases(len(hte)):
        if not record["agree"]:
            write_json(out / "hte_disagreement.json", record)
            raise ArithmeticError("independent high-temperature coefficients disagree")
        leads = {}
        for name, series in record["harmonic"].items():
            leads[name] = next(({"order": i, "value": x} for i, x in
                                enumerate(series["covariance"]) if Fraction(x)), None)
        record["first_nonzero"] = leads
        hte.append(record)
        write_json(hte_path, hte)
        save_state()
    from scripts.hte_certificates import main as enclose
    enclose()
    from scripts.finite_worker import finish_finite
    finish_finite(finite, finite_path, events, events_path, alarms, alarms_path, save_state)
    save_state(True)


if __name__ == "__main__":
    if os.environ.get("T11_INHERITED_JOB") != "1":
        raise RuntimeError("launch via scripts/run_search.py")
    from src.runtime_budget import resident_limit
    resident_limit(int(os.environ["T11_WORKING_SET_BYTES"]))
    {"wielandt": run_a, "gks2_o3": run_b}[sys.argv[1]]()
