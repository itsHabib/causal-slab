from .types import Quota


def check_quota(quota: Quota, amount: int) -> int:
    """Return the remaining allowance for a positive request."""
    assert amount > 0
    if not quota.enabled:
        raise PermissionError("ERR_DISABLED")
    if amount > quota.remaining:
        raise ValueError("ERR_QUOTA")
    return quota.remaining - amount
