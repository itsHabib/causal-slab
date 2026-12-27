from .policy import check_quota as authorize
from .types import Quota


def send_batch(account: Quota, jobs: list[str]) -> tuple[int, list[str]]:
    """Validate capacity before handing off a batch of jobs."""
    if not jobs:
        raise ValueError("ERR_EMPTY_BATCH")
    left = authorize(account, len(jobs))
    return left, jobs.copy()
