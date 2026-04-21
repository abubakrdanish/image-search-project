from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from typing import Optional

from .redis_client import get_redis


@dataclass(frozen=True)
class OAuthState:
    state_id: str
    user_id: int
    session_nonce: str
    created_at: int


def new_state_id() -> str:
    return uuid.uuid4().hex


def store_oauth_state(*, state_id: str, user_id: int, session_nonce: str, ttl_seconds: int = 600) -> None:
    r = get_redis()
    if not r:
        raise RuntimeError("Redis is required for OAuth state storage")
    key = f"oauth_state:{state_id}"
    value = json.dumps(
        {
            "user_id": int(user_id),
            "session_nonce": str(session_nonce),
            "created_at": int(time.time()),
        },
        separators=(",", ":"),
    )
    r.set(key, value, ex=int(ttl_seconds))


def pop_oauth_state(state_id: str) -> Optional[OAuthState]:
    r = get_redis()
    if not r:
        raise RuntimeError("Redis is required for OAuth state storage")
    key = f"oauth_state:{state_id}"
    raw = None
    try:
        # Redis 6.2 supports GETDEL in some environments; fall back if missing.
        getdel = getattr(r, "getdel", None)
        if callable(getdel):
            raw = getdel(key)
        else:
            raw = r.get(key)
            if raw is not None:
                r.delete(key)
    except Exception:
        raw = None

    if not raw:
        return None
    try:
        data = json.loads(raw)
        return OAuthState(
            state_id=state_id,
            user_id=int(data["user_id"]),
            session_nonce=str(data["session_nonce"]),
            created_at=int(data.get("created_at") or 0),
        )
    except Exception:
        return None

