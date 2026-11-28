"""Vercel serverless FastAPI entrypoint (pure Python + FastAPI + Pydantic)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

_ARTIFACTS_DIR = _REPO_ROOT / "artifacts"
if _ARTIFACTS_DIR.is_dir():
    os.environ.setdefault("FORESIGHT_ARTIFACTS_DIR", str(_ARTIFACTS_DIR))

from foresight.api import app  # noqa: E402, F401
