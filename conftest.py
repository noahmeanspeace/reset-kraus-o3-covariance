"""Apply the same machine envelope when pytest is launched directly."""
import os
from src.runtime_budget import limit_job, thread_limits

thread_limits()
if os.environ.get("T11_INHERITED_JOB") != "1":
    _test_job, _limits = limit_job(workers=0)
