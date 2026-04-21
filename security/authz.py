"""
Authorization helpers that reuse existing FastAPI/HTTPException responses.
These helpers centralize object-level checks without changing response formats.
"""

try:
    from fastapi import HTTPException, status  # type: ignore
except Exception:  # pragma: no cover
    class HTTPException(Exception):
        def __init__(self, status_code: int, detail: str):
            super().__init__(detail)
            self.status_code = status_code
            self.detail = detail
    class status:  # type: ignore
        HTTP_403_FORBIDDEN = 403


def require_owner(resource_owner_id: int, current_user_id: int) -> None:
    """
    Enforce that the current user owns the resource.
    Raises HTTPException with the existing 403 detail to avoid changing outputs.
    """
    if int(resource_owner_id) != int(current_user_id):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Forbidden")


def require_in_allowlist(allowed_ids: set[str], current_user_id: int) -> None:
    """
    Enforce allowlist membership for sensitive operations.
    """
    if str(current_user_id) not in allowed_ids:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Forbidden")
