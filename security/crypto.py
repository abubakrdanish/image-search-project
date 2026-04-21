from __future__ import annotations

import base64
import os
from dataclasses import dataclass


class CryptoNotConfigured(RuntimeError):
    pass


def _b64e(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode("ascii")


def _b64d(s: str) -> bytes:
    return base64.urlsafe_b64decode((s or "").encode("ascii"))


def _get_key_bytes() -> bytes:
    """
    Expects `TOKEN_ENCRYPTION_KEY` as base64url (32 bytes for AES-256-GCM).
    """
    key_b64 = (os.getenv("TOKEN_ENCRYPTION_KEY") or "").strip()
    if not key_b64:
        raise CryptoNotConfigured("TOKEN_ENCRYPTION_KEY is not configured")
    try:
        key = _b64d(key_b64)
    except Exception as exc:
        raise CryptoNotConfigured("TOKEN_ENCRYPTION_KEY must be base64url") from exc
    if len(key) != 32:
        raise CryptoNotConfigured("TOKEN_ENCRYPTION_KEY must decode to 32 bytes")
    return key


def encrypt_refresh_token(token: str) -> str:
    """
    Returns: `v1:<nonce_b64>:<ciphertext_b64>` (AES-256-GCM).
    """
    if token is None:
        raise ValueError("token is None")
    token = str(token)
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM  # type: ignore
    except Exception as exc:
        raise CryptoNotConfigured("cryptography is required for token encryption") from exc

    key = _get_key_bytes()
    aesgcm = AESGCM(key)
    nonce = os.urandom(12)
    ct = aesgcm.encrypt(nonce, token.encode("utf-8"), associated_data=None)
    return f"v1:{_b64e(nonce)}:{_b64e(ct)}"


def decrypt_refresh_token(value: str) -> str:
    """
    Accepts either plaintext (legacy) or `v1:<nonce_b64>:<ciphertext_b64>`.
    """
    if value is None:
        raise ValueError("value is None")
    s = str(value)
    if s.startswith("v1:"):
        parts = s.split(":", 2)
        if len(parts) != 3:
            raise ValueError("bad encrypted token format")
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM  # type: ignore
        except Exception as exc:
            raise CryptoNotConfigured("cryptography is required for token decryption") from exc
        key = _get_key_bytes()
        aesgcm = AESGCM(key)
        nonce = _b64d(parts[1])
        ct = _b64d(parts[2])
        pt = aesgcm.decrypt(nonce, ct, associated_data=None)
        return pt.decode("utf-8")
    return s

