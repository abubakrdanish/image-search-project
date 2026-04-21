from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class CurrentUser:
    user_id: int
    sub: str
    claims: Mapping[str, Any]

