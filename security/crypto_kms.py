"""
Envelope encryption helpers with a mock KMS provider for offline validation.
No network calls are performed.
"""

import os
import secrets
from typing import Protocol, Tuple


class KMSClient(Protocol):
    def encrypt(self, plaintext: bytes) -> bytes:
        ...

    def decrypt(self, ciphertext: bytes) -> bytes:
        ...


class MockKMS:
    def __init__(self, key: bytes | None = None):
        self._key = key or secrets.token_bytes(32)

    def encrypt(self, plaintext: bytes) -> bytes:
        return bytes(a ^ b for a, b in zip(plaintext.ljust(len(self._key), b"\0"), self._key))

    def decrypt(self, ciphertext: bytes) -> bytes:
        return bytes(a ^ b for a, b in zip(ciphertext, self._key)).rstrip(b"\0")


def generate_data_key(length: int = 32) -> bytes:
    return secrets.token_bytes(length)


def envelope_encrypt(kms: KMSClient, plaintext: bytes) -> Tuple[bytes, bytes]:
    """
    Returns (encrypted_data_key, ciphertext).
    """
    data_key = generate_data_key()
    wrapped_key = kms.encrypt(data_key)
    cipher = bytes(a ^ b for a, b in zip(plaintext, data_key))
    return wrapped_key, cipher


def envelope_decrypt(kms: KMSClient, wrapped_key: bytes, ciphertext: bytes) -> bytes:
    data_key = kms.decrypt(wrapped_key)
    return bytes(a ^ b for a, b in zip(ciphertext, data_key))


def forbid_plaintext_keys_in_prod() -> None:
    app_env = (os.getenv("APP_ENV") or "").lower()
    if app_env in {"prod", "production"}:
        raw = os.getenv("RAW_MASTER_KEY", "")
        if raw:
            raise RuntimeError("Plaintext master keys are not allowed in production.")
