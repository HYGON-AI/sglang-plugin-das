from __future__ import annotations

import logging
import math
import os

logger = logging.getLogger(__name__)


def session_refresh_age(storage) -> float:
    """Refresh-skip age in seconds from the environment.

    The master's TTL is not visible to the client, so the deployment declares
    it; an age that would not leave any of that TTL disables skipping.
    """
    age_s = float(os.environ.get("SGLANG_MOONCAKE_SESSION_REFRESH_AGE_S", "0") or 0)
    lease_ttl_s = float(os.environ.get("SGLANG_MOONCAKE_LEASE_TTL_S", "10") or 10)
    if not math.isfinite(age_s) or age_s < 0:
        raise ValueError("SGLANG_MOONCAKE_SESSION_REFRESH_AGE_S must be a finite value >= 0")
    if not math.isfinite(lease_ttl_s) or lease_ttl_s <= 0:
        raise ValueError("SGLANG_MOONCAKE_LEASE_TTL_S must be a finite value > 0")
    if age_s >= lease_ttl_s:
        logger.warning(
            "SGLANG_MOONCAKE_SESSION_REFRESH_AGE_S=%.3f is not below the lease "
            "TTL %.3f s; disabling refresh skipping",
            age_s,
            lease_ttl_s,
        )
        return 0.0
    group_semantics = getattr(storage, "_can_use_group_semantics", None)
    if age_s > 0 and callable(group_semantics) and group_semantics():
        logger.warning(
            "SGLANG_MOONCAKE_SESSION_REFRESH_AGE_S is ignored with Mooncake "
            "group semantics"
        )
        return 0.0
    return age_s
