from __future__ import annotations

import os
from typing import Optional


_client = None


def get_redis() -> Optional["redis.Redis"]:
    global _client
    if _client is not None:
        return _client
    try:
        import redis  # type: ignore
    except Exception:
        return None

    host = os.getenv("REDIS_HOST", "localhost")
    port = int(os.getenv("REDIS_PORT", "6379") or "6379")
    db = int(os.getenv("SECURITY_REDIS_DB", "1") or "1")
    try:
        r = redis.Redis(host=host, port=port, db=db, decode_responses=True)
        r.ping()
        _client = r
        return _client
    except Exception:
        return None

