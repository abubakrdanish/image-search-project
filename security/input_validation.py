"""
Centralized input validation helpers that avoid changing response formats.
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
        HTTP_400_BAD_REQUEST = 400


def enforce_single_value(param_name: str, values: list[str]) -> str:
    """
    Protect against HTTP Parameter Pollution by enforcing a single value.
    """
    if not values:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Missing parameter: {param_name}")
    if len(values) > 1:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Duplicate parameter: {param_name}")
    return values[0]


def reject_unexpected_content_type(content_type: str, allowed_prefixes: tuple[str, ...]) -> None:
    """
    Reject disallowed content types without altering response schema.
    """
    if not content_type:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid request")
    lowered = content_type.lower()
    if not any(lowered.startswith(p) for p in allowed_prefixes):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid request")
