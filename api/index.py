"""Vercel serverless FastAPI entrypoint (pure Python + FastAPI + Pydantic)."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from foresight.api import app  # noqa: E402, F401
