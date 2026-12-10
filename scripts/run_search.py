"""Start the bounded specimen catalogues on a single shared CPU and memory budget."""
import argparse
import math
import msvcrt
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.storage import read_json, write_json, write_text
from src.runtime_budget import job_peak, limit_job


@contextmanager
def exclusive_controller():
    lock = (ROOT / "results/controller.lock").open("a+b")
    try:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("T11 search controller already holds the shared budget") from exc
        yield
    finally:
        lock.close()


def checkpoint(branch):
    return ROOT / branch / "results/checkpoint.json"


def update_summary():
    a = read_json(checkpoint("wielandt"), {})
    b = read_json(checkpoint("gks2_o3"), {})
    summary = ["# T11 搜索汇总", ""]
    for title, item in [("固定长度矩阵乘积", a), ("O(3) 两种协方差", b)]:
        summary.extend([f"## {title}", "", item.get("summary", "等待样本。"), ""])
    spin = ROOT / "gks2_o3/results"
    points = read_json(spin / "finite.json", [])
    if points:
        count = sum(r["evaluations"] for r in points)
        positive = sum(all(v > 0 for v in p["couplings"]) for r in points for p in r["trace"])
        summary += [f"已评估 {count} 个图与参数组合，其中 {positive} 个的全部物理边严格正耦合。", ""]
    signs = read_json(spin / "hte_finite_signs.json", [])
    if signs:
        resolved = sum(bool((r["certificate"] or {}).get("sign") == 1) for r in signs)
        summary += [f"{resolved}/{len(signs)} 个图与观测量组合，在各自记录的正温度参数点取得严格正的有理区间。", ""]
    refined = read_json(spin / "finite_refinement.json", {})
    if refined:
        rows = refined["cases"]
        delta = max(max(r["largest_abs_change"].values()) for r in rows)
        summary += [f"{sum(r['samples'] for r in rows)} 个参数点已加倍节点复算，协方差最大绝对变化 {delta:.3g}。", ""]
    triangle = read_json(ROOT / "results/triangle_enclosure.json", {})
    if triangle:
        v = triangle["decimal_midpoints"]
        summary.append(f"三角形独立有理区间中点为 C_dot = {v['dot']:.15g}、C_z = {v['z']:.15g}。精确端点见 triangle_enclosure.json。")
    write_text(ROOT / "results/summary.md", "\n".join(summary) + "\n")


def run(branch, hours, workers, max_mem_gb):
    if not math.isfinite(hours) or hours <= 0 or workers < 1:
        raise ValueError("hours and worker count must be positive")
    selected = ["wielandt", "gks2_o3"] if branch == "both" else [branch]
    slots = min(len(selected), workers)
    job, budget = limit_job(slots, max_mem_gb)
    os.environ["T11_INHERITED_JOB"] = "1"
    deadline = time.monotonic() + 3600*hours
    log = {"started_utc": datetime.now(timezone.utc).isoformat(), "branch": branch,
           "hours": hours, "budget": budget, "events": []}
    log_path = ROOT / "results" / ("run_" + branch + ".json")
    active = {}
    pending = list(selected)
    seen_retries = set()
    state = "complete"
    try:
        while active or pending:
            if time.monotonic() >= deadline:
                state = "time_limit"
                break
            while pending and len(active) < slots:
                name = pending.pop(0)
                active[name] = subprocess.Popen(
                    [sys.executable, "-m", "scripts.worker", name], cwd=ROOT)
                log["events"].append({"branch": name, "event": "launch", "pid": active[name].pid})
            update_summary()
            write_json(log_path, log)
            time.sleep(min(1, max(0, deadline - time.monotonic())))
            for name, process in list(active.items()):
                rc = process.poll()
                if rc is None:
                    continue
                del active[name]
                log["events"].append({"branch": name, "event": "exit", "code": rc})
                if rc and slots > 1 and name not in seen_retries:
                    seen_retries.add(name)
                    slots = 1
                    pending.append(name)
                elif rc:
                    raise RuntimeError(f"{name} exited with code {rc}")
    except BaseException:
        state = "failed"
        raise
    finally:
        for name, process in active.items():
            if process.poll() is None:
                process.terminate()
                process.wait()
                log["events"].append({"branch": name, "event": "interrupted"})
        log.update(status=state, ended_utc=datetime.now(timezone.utc).isoformat(),
                   peak_commit_bytes=job_peak(job))
        write_json(log_path, log)
        update_summary()
    return state


def main(default_branch="both"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", choices=["both", "wielandt", "gks2_o3"], default=default_branch)
    parser.add_argument("--hours", type=float, default=0.25,
                        help="wall-clock limit; stop early after catalogue exhaustion")
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--max-mem-gb", type=float, default=0.25,
                        help="aggregate GiB cap; physical and commit budgets capped separately at 10%% of available")
    args = parser.parse_args()
    with exclusive_controller():
        status = run(args.branch, args.hours, args.max_workers, args.max_mem_gb)
    print(status, flush=True)


if __name__ == "__main__":
    main()
