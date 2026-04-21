"""
MFA enforcement helpers for admin/sensitive operations.
Responses reuse existing HTTPException format; no output changes.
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


def require_mfa(claims: dict, allowed_amr: set[str], min_acr: str | None = None) -> None:
    """
    Enforce MFA based on AMR/ACR claims.
    Raises HTTPException with the existing 403 detail on failure.
    """
    amr = {str(x).lower() for x in claims.get("amr", [])} if isinstance(claims.get("amr"), (list, tuple, set)) else set()
    acr = str(claims.get("acr") or "").lower()

    if allowed_amr and (amr & {a.lower() for a in allowed_amr}):
        return
    if min_acr and acr and acr >= min_acr.lower():
        return
    raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Forbidden")
