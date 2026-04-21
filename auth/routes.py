from __future__ import annotations

import os
from typing import Optional

from fastapi import APIRouter, Body, Header, HTTPException, status



router = APIRouter(prefix="/api/auth", tags=["auth"])




