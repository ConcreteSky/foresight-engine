"""Pure FastAPI + Pydantic backend serving compact pre-exported JSON from artifacts/.

STRICT RUNTIME CONTRACT:
- Zero DuckDB, PyTorch, NumPy, or scikit-learn imports (< 25 MB Vercel bundle).
- Zero hardware, OS, username, or local path metadata in any response.
- Never fabricates or hardcodes synthetic branches or benchmark numbers.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


def _resolve_artifacts_dir() -> Path:
    env_dir = os.environ.get("FORESIGHT_ARTIFACTS_DIR")
    if env_dir:
        return Path(env_dir)
    # Locate repo-root artifacts/ relative to src/foresight/api.py
    candidate = Path(__file__).resolve().parents[2] / "artifacts"
    if candidate.exists():
        return candidate
    return Path("artifacts")


def _load_json_artifact(filename: str) -> dict[str, Any] | None:
    path = _resolve_artifacts_dir() / filename
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str = "foresight-engine-api"
    version: str = "0.1.0"
    artifacts_ready: bool
    data_tier: str = Field(
        description="Either 'production', 'local_smoke', or 'not_exported'."
    )


class TreeNodePayload(BaseModel):
    node_id: str
    rollout_id: str
    step_idx: int
    parent_id: str | None = None
    branch_type: str
    action_summary: str
    p_pass: float
    p_reg: float
    q_hygiene: float
    value_pre: float
    value_post: float
    sigma: float
    call_graph_fan_in: int
    source_diff_lines: int
    test_diff_lines: int
    ast_parse_ok: int
    ruff_new_errors: int
    gate_action: str
    ground_truth_resolved: bool
    diff_excerpt: str = ""


class TrajectoryTreePayload(BaseModel):
    instance_id: str
    repo: str
    base_commit: str
    num_rollouts: int
    max_steps: int
    has_resolved_rollout: bool
    source_dataset: str
    nodes: list[TreeNodePayload]


class TrajectoriesListResponse(BaseModel):
    data_tier: str
    count: int
    trajectories: list[TrajectoryTreePayload]


def create_app() -> FastAPI:
    app = FastAPI(
        title="Execution-Grounded Foresight Engine API",
        version="0.1.0",
        description="Read-only API serving verified multi-rollout Foresight trees, replays, and LORO benchmarks.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET"],
        allow_headers=["*"],
    )

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        bench = _load_json_artifact("benchmarks.json")
        traj = _load_json_artifact("trajectories.json")
        ready = bench is not None and traj is not None
        tier = "not_exported"
        if bench is not None:
            tier = str(bench.get("data_tier", "local_smoke"))
        return HealthResponse(
            status="ok",
            service="foresight-engine-api",
            version="0.1.0",
            artifacts_ready=ready,
            data_tier=tier,
        )

    @app.get("/api/trajectories", response_model=TrajectoriesListResponse)
    def list_trajectories() -> TrajectoriesListResponse:
        data = _load_json_artifact("trajectories.json")
        if data is None:
            return TrajectoriesListResponse(data_tier="not_exported", count=0, trajectories=[])
        items = data.get("trajectories", [])
        return TrajectoriesListResponse(
            data_tier=str(data.get("data_tier", "local_smoke")),
            count=len(items),
            trajectories=[TrajectoryTreePayload(**item) for item in items],
        )

    @app.get("/api/trajectories/{instance_id}", response_model=TrajectoryTreePayload)
    def get_trajectory(instance_id: str) -> TrajectoryTreePayload:
        data = _load_json_artifact("trajectories.json")
        if data is None:
            raise HTTPException(status_code=404, detail="No exported trajectory artifacts found.")
        for item in data.get("trajectories", []):
            if item.get("instance_id") == instance_id:
                return TrajectoryTreePayload(**item)
        raise HTTPException(status_code=404, detail=f"Instance '{instance_id}' not found.")

    @app.get("/api/replays")
    def get_replays() -> dict[str, Any]:
        data = _load_json_artifact("replays.json")
        if data is None:
            return {"data_tier": "not_exported", "count": 0, "replays": []}
        return data

    @app.get("/api/benchmarks")
    def get_benchmarks() -> dict[str, Any]:
        data = _load_json_artifact("benchmarks.json")
        if data is None:
            return {
                "data_tier": "not_exported",
                "message": "Run export_web_artifacts.py after training and Exp 0B evaluation.",
            }
        return data

    return app


app = create_app()
