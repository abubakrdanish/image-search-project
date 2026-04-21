from __future__ import annotations

import time
from typing import Optional

from fastapi import HTTPException, Request, status

from .redis_client import get_redis


def _client_ip(request: Request) -> str:
    # Trust proxy headers only if you terminate TLS at a trusted reverse proxy.
    xf = request.headers.get("x-forwarded-for")
    if xf:
        return xf.split(",")[0].strip()
    return (request.client.host if request.client else "unknown").strip()


def rate_limit_or_429(
    request: Request,
    *,
    key: str,
    limit: int,
    window_seconds: int,
) -> None:
    r = get_redis()
    if not r:
        return
    k = f"rl:{key}"
    try:
        n = r.incr(k)
        if n == 1:
            r.expire(k, int(window_seconds))
        if int(n) > int(limit):
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded",
            )
    except HTTPException:
        raise
    except Exception:
        return


def rate_limit_key_for_request(request: Request, *, prefix: str, user_id: Optional[int] = None) -> str:
    ip = _client_ip(request)
    if user_id is not None:
        return f"{prefix}:u:{user_id}"
    return f"{prefix}:ip:{ip}"


def ws_rate_limit_key(*, prefix: str, ip: str, user_id: Optional[int] = None) -> str:
    if user_id is not None:
        return f"{prefix}:u:{user_id}"
    return f"{prefix}:ip:{ip}"


def _ws_ip(headers: dict) -> str:
    xf = headers.get("x-forwarded-for")
    if xf:
        return xf.split(",")[0].strip()
    return (headers.get("x-real-ip") or "unknown").strip()
