"""A shared Windows job for both workers, including the lightweight controller."""
import ctypes
import math
import os
import uuid

import psutil
import win32api
import win32job
import win32process


def thread_limits():
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"


def resident_limit(per_process):
    """Set a hard maximum working set before importing numerical libraries."""
    setter = ctypes.WinDLL("kernel32", use_last_error=True).SetProcessWorkingSetSizeEx
    setter.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint32]
    # QUOTA_LIMITS_HARDWS_MAX_ENABLE | QUOTA_LIMITS_HARDWS_MIN_DISABLE.
    if not setter(int(win32api.GetCurrentProcess()), 4096, per_process, 4 | 2):
        raise ctypes.WinError(ctypes.get_last_error())


def limit_job(workers=2, max_mem_gb=0.25):
    if workers < 0 or not math.isfinite(max_mem_gb) or max_mem_gb <= 0:
        raise ValueError("invalid worker or memory budget")
    thread_limits()
    proc = psutil.Process()
    proc.nice(psutil.IDLE_PRIORITY_CLASS)
    eligible = proc.cpu_affinity()
    busy = psutil.cpu_percent(interval=0.5, percpu=True)
    idle_cores = sum(1 - busy[i] / 100 for i in eligible)
    # CPU rate is in hundredths of a percent of whole-machine compute.
    rate = min(1000, max(1, int(10000 * 0.1 * idle_cores / len(busy))))
    core = min(eligible, key=lambda i: (busy[i], -i))
    memory = win32api.GlobalMemoryStatusEx()
    mem = memory["AvailPhys"]
    caller_cap = int(max_mem_gb * 2**30)
    cap = min(caller_cap, memory["AvailPageFile"] // 10)
    resident = min(caller_cap, mem // 10)
    per_process = resident // (workers + 1) // 4096 * 4096
    if per_process < 4096:
        raise MemoryError("insufficient physical working-set allowance")
    job = win32job.CreateJobObject(None, "T11-" + uuid.uuid4().hex)
    info = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
    basic = info["BasicLimitInformation"]
    basic.update(LimitFlags=(win32job.JOB_OBJECT_LIMIT_JOB_MEMORY |
                             win32job.JOB_OBJECT_LIMIT_AFFINITY |
                             win32job.JOB_OBJECT_LIMIT_ACTIVE_PROCESS |
                             win32job.JOB_OBJECT_LIMIT_PRIORITY_CLASS),
                 Affinity=1 << core, ActiveProcessLimit=workers + 1,
                 PriorityClass=win32process.IDLE_PRIORITY_CLASS)
    info["JobMemoryLimit"] = cap
    win32job.SetInformationJobObject(job, win32job.JobObjectExtendedLimitInformation, info)
    set_info = ctypes.WinDLL("kernel32", use_last_error=True).SetInformationJobObject
    set_info.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    setting = (ctypes.c_uint32 * 2)(1 | 4, rate)  # ENABLE | HARD_CAP
    if not set_info(int(job), 15, ctypes.byref(setting), ctypes.sizeof(setting)):
        raise ctypes.WinError(ctypes.get_last_error())
    win32job.AssignProcessToJobObject(job, win32api.GetCurrentProcess())
    resident_limit(per_process)
    os.environ["T11_WORKING_SET_BYTES"] = str(per_process)
    return job, dict(available_bytes=mem, available_commit_bytes=memory["AvailPageFile"],
                     commit_cap_bytes=cap, aggregate_resident_cap_bytes=per_process*(workers+1),
                     per_process_resident_bytes=per_process, eligible_cpus=eligible,
                     estimated_idle_cores=round(idle_cores, 2), affinity_cpu=core,
                     cpu_percent_machine_cap=rate / 100, max_compute_workers=workers,
                     priority="idle", numerical_library_threads=1)


def job_peak(job):
    return win32job.QueryInformationJobObject(
        job, win32job.JobObjectExtendedLimitInformation)["PeakJobMemoryUsed"]
