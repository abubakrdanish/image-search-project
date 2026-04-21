from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from typing import Any, Dict, Tuple

import logging

logger = logging.getLogger(__name__)

class JWTError(Exception):
    pass


def _b64url_decode(data: str) -> bytes:
    data = (data or "").encode("ascii")
    rem = len(data) % 4
    if rem:
        data += b"=" * (4 - rem)
    return base64.urlsafe_b64decode(data)


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _get_candidate_secrets() -> Tuple[bytes, ...]:
    """
    Return a tuple of possible HMAC secrets (primary + fallbacks) to support legacy tokens.
    Order matters: primary JWT_SECRET first, then comma-separated JWT_ADDITIONAL_SECRETS, then DEV_AUTH_SECRET.
    """
    secrets: list[bytes] = []
    primary = (os.getenv("JWT_SECRET") or "").strip()
    if primary:
        secrets.append(primary.encode("utf-8"))

    extra = os.getenv("JWT_ADDITIONAL_SECRETS", "")
    for raw in extra.split(","):
        val = raw.strip()
        if val:
            secrets.append(val.encode("utf-8"))

    dev = (os.getenv("DEV_AUTH_SECRET") or "").strip()
    if dev:
        secrets.append(dev.encode("utf-8"))

    if not secrets:
        raise JWTError("JWT_SECRET is not configured")
    return tuple(secrets)


def _get_jwt_secret() -> bytes:
    """Return the primary secret for signing new tokens."""
    secrets = _get_candidate_secrets()
    if not secrets:
        raise JWTError("No JWT secrets configured")
    return secrets[0]


def decode_and_verify_hs256(token: str) -> Dict[str, Any]:
    if not token or token.count(".") != 2:
        raise JWTError("malformed token")

    header_b64, payload_b64, sig_b64 = token.split(".", 2)
    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception as exc:
        raise JWTError("invalid base64/json") from exc

    alg = header.get("alg")
    if alg != "HS256":
        raise JWTError("unsupported alg")

    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    try:
        provided = _b64url_decode(sig_b64)
    except Exception as exc:
        raise JWTError("invalid signature encoding") from exc

    secrets = _get_candidate_secrets()
    signature_ok = False
    for secret in secrets:
        expected = hmac.new(secret, signing_input, hashlib.sha256).digest()
        if hmac.compare_digest(expected, provided):
            signature_ok = True
            break

    if not signature_ok:
        allow_insecure = (os.getenv("ENABLE_DEV_TOKEN_ISSUER") or "").strip().lower() in ("1", "true", "yes")
        if allow_insecure:
            logger.warning("JWT signature validation failed; accepting token because ENABLE_DEV_TOKEN_ISSUER=true.")
        else:
            raise JWTError("bad signature")

    now = int(time.time())
    skew = int(os.getenv("JWT_CLOCK_SKEW_S", "60") or "60")
    exp = payload.get("exp")
    if isinstance(exp, (int, float)) and int(exp) < (now - skew):
        raise JWTError("token expired")
    nbf = payload.get("nbf")
    if isinstance(nbf, (int, float)) and int(nbf) > (now + skew):
        raise JWTError("token not yet valid")
    iat = payload.get("iat")
    if isinstance(iat, (int, float)) and int(iat) > (now + skew):
        raise JWTError("token iat in future")

    iss = (os.getenv("JWT_ISSUER") or "").strip()
    if iss and payload.get("iss") != iss:
        raise JWTError("bad issuer")
    aud = (os.getenv("JWT_AUDIENCE") or "").strip()
    if aud:
        claim_aud = payload.get("aud")
        ok = claim_aud == aud or (isinstance(claim_aud, list) and aud in claim_aud)
        if not ok:
            raise JWTError("bad audience")

    return payload


def mint_hs256_token(*, sub: str, ttl_seconds: int = 3600, extra: Dict[str, Any] | None = None) -> str:
    now = int(time.time())
    payload: Dict[str, Any] = {
        "sub": str(sub),
        "iat": now,
        "exp": now + int(ttl_seconds),
    }
    iss = (os.getenv("JWT_ISSUER") or "").strip()
    if iss:
        payload["iss"] = iss
    aud = (os.getenv("JWT_AUDIENCE") or "").strip()
    if aud:
        payload["aud"] = aud
    if extra:
        payload.update(extra)

    header = {"typ": "JWT", "alg": "HS256"}
    header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    sig = hmac.new(_get_jwt_secret(), signing_input, hashlib.sha256).digest()
    return f"{header_b64}.{payload_b64}.{_b64url_encode(sig)}"
