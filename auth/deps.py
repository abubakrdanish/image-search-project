from __future__ import annotations

import os
from typing import Optional

from fastapi import Depends, Header, HTTPException, Query, Request, status

from .jwt import JWTError, decode_and_verify_hs256
from .types import CurrentUser


def _bearer_from_auth_header(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    parts = authorization.split(" ", 1)
    if len(parts) != 2:
        return None
    if parts[0].lower() != "bearer":
        return None
    return parts[1].strip() or None


def user_from_token(token: str) -> CurrentUser:
    claims = decode_and_verify_hs256(token)
    # Support both 'sub' (standard) and 'id' (legacy/custom) for user identification
    sub = str(claims.get("sub") or claims.get("id") or "").strip()
    if not sub:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token (missing sub/id)")
    try:
        user_id = int(sub)
    except Exception:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token (bad sub)")
    return CurrentUser(user_id=user_id, sub=sub, claims=claims)


def get_current_user(
    authorization: Optional[str] = Header(default=None),
    token: Optional[str] = Header(default=None),
    token_q: Optional[str] = Query(default=None, alias="token"),
) -> CurrentUser:
    bearer_token = _bearer_from_auth_header(authorization)

    # Only allow header-based tokens in production; query/header "token" fallback is for non-prod tooling.
    app_env = (os.getenv("APP_ENV") or "").strip().lower()
    if not bearer_token and app_env not in ("production", "prod"):
        candidate = (token or token_q or "").strip()
        if candidate:
            bearer_token = candidate

    if not bearer_token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing bearer token")
    try:
        return user_from_token(bearer_token)
    except JWTError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid bearer token")


def get_current_user_loose(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    token: Optional[str] = Query(default=None, description="JWT (avoid; prefer Authorization header)"),
    # We can also check headers for 'token' here if needed, but the Query param 'token' is what this function is known for.
    # We will stick to the requested changes for the main header auth functions.
) -> CurrentUser:
    header_token = _bearer_from_auth_header(authorization)
    app_env = (os.getenv("APP_ENV") or "").strip().lower()
    candidate = header_token

    if not candidate and app_env not in ("production", "prod"):
        candidate = token.strip() if token else None

    if not candidate:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing bearer token")
    try:
        return user_from_token(candidate)
    except JWTError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid bearer token")


def get_optional_user(
    authorization: Optional[str] = Header(default=None),
    token: Optional[str] = Header(default=None),
    token_q: Optional[str] = Query(default=None, alias="token"),
) -> Optional[CurrentUser]:
    bearer_token = _bearer_from_auth_header(authorization)
    if not bearer_token:
        candidate = (token or token_q or "").strip()
        if candidate:
            bearer_token = candidate

    if not bearer_token:
        return None
    try:
        return user_from_token(bearer_token)
    except Exception:
        return None


def require_admin(current_user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
    """
    Minimal admin gate for sensitive endpoints.
    Accepts either `role=admin` claim or user id in `ADMIN_USER_IDS` env (comma-separated).
    """
    try:
        role = str(current_user.claims.get("role") or "").lower()
        if role == "admin":
            return current_user
    except Exception:
        pass
    allow = {s.strip() for s in (os.getenv("ADMIN_USER_IDS") or "").split(",") if s.strip()}
    if allow:
        if str(current_user.user_id) in allow:
            return current_user
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Forbidden")

    app_env = (os.getenv("APP_ENV") or "development").strip().lower()
    if app_env not in ("production", "prod"):
        return current_user
    raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Forbidden")
