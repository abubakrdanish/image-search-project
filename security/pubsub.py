from __future__ import annotations

import os
from typing import Optional, Tuple

from fastapi import HTTPException, status

from .redis_client import get_redis


def _bearer_from_auth(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    parts = authorization.split(" ", 1)
    if len(parts) != 2:
        return None
    if parts[0].lower() != "bearer":
        return None
    return parts[1].strip() or None


def verify_pubsub_push_jwt(authorization: Optional[str]) -> dict:
    token = _bearer_from_auth(authorization)
    if not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing Pub/Sub OIDC token")

    aud = (os.getenv("PUBSUB_PUSH_AUDIENCE") or os.getenv("PUBSUB_AUDIENCE") or "").strip()
    if not aud:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="PUBSUB_PUSH_AUDIENCE not configured")

    try:
        from google.auth.transport.requests import Request as GoogleAuthRequest  # type: ignore
        from google.oauth2 import id_token  # type: ignore
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="google-auth is required") from exc

    try:
        claims = id_token.verify_oauth2_token(token, GoogleAuthRequest(), aud)
    except Exception:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid Pub/Sub OIDC token")

    iss = str(claims.get("iss") or "")
    if iss not in ("accounts.google.com", "https://accounts.google.com"):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid issuer")

    email = str(claims.get("email") or "")
    if os.getenv("PUBSUB_REQUIRE_EMAIL", "true").strip().lower() in ("1", "true", "yes") and not email:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing token email")

    return claims


def check_and_mark_pubsub_message_seen(message_id: str, ttl_seconds: int = 600) -> bool:
    """
    Returns True if this message_id was already seen (replay), else marks as seen and returns False.
    """
    if not message_id:
        return False
    r = get_redis()
    if not r:
        # Best-effort: without Redis, can't do replay protection.
        return False
    key = f"pubsub_seen:{message_id}"
    try:
        # SETNX with TTL
        ok = r.set(key, "1", nx=True, ex=int(ttl_seconds))
        return not bool(ok)
    except Exception:
        return False

