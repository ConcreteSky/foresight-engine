"""Tests for CLI middleware (`foresight`) and FastAPI Vercel entrypoint (`api/index.py`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.routing import APIRoute

from foresight.api import create_app
from foresight.cli import main as cli_main


def _get_route_endpoint(app, path: str):
    for route in app.routes:
        if isinstance(route, APIRoute) and route.path == path:
            return route.endpoint
    raise AssertionError(f"Route not registered on FastAPI app: {path}")


def test_cli_eval_step_json(tmp_path: Path, capsys) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "mod.py").write_text("def foo(x):\n    return x + 1\n", encoding="utf-8")
    diff_file = tmp_path / "edit.diff"
    diff_file.write_text(
        "diff --git a/mod.py b/mod.py\n"
        "--- a/mod.py\n"
        "+++ b/mod.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def foo(x):\n"
        "-    return x + 1\n"
        "+    return x + 2\n",
        encoding="utf-8",
    )

    rc = cli_main(["eval-step", "--diff", str(diff_file), "--repo-dir", str(repo), "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["decision"] in {"COMMIT", "VETO", "FORK"}
    assert out["ast_parse_ok"] == 1
    assert out["source_diff_lines"] == 2
    assert out["test_diff_lines"] == 0


def test_api_endpoints_and_privacy_contract(tmp_path: Path, monkeypatch) -> None:
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    (artifacts_dir / "trajectories.json").write_text(
        json.dumps(
            {
                "data_tier": "local_smoke",
                "count": 1,
                "trajectories": [
                    {
                        "instance_id": "org__repo-42",
                        "repo": "org/repo",
                        "base_commit": "abc1234",
                        "num_rollouts": 2,
                        "max_steps": 2,
                        "has_resolved_rollout": True,
                        "source_dataset": "nebius/SWE-agent-trajectories",
                        "nodes": [
                            {
                                "node_id": "r1__s0",
                                "rollout_id": "r1",
                                "step_idx": 0,
                                "parent_id": None,
                                "branch_type": "golden_path",
                                "action_summary": "Fix off-by-one",
                                "p_pass": 0.82,
                                "p_reg": 0.08,
                                "q_hygiene": 0.91,
                                "value_pre": 0.78,
                                "value_post": 0.81,
                                "sigma": 0.04,
                                "call_graph_fan_in": 3,
                                "source_diff_lines": 6,
                                "test_diff_lines": 12,
                                "ast_parse_ok": 1,
                                "ruff_new_errors": 0,
                                "gate_action": "COMMIT",
                                "ground_truth_resolved": True,
                                "diff_excerpt": "+return x + 1",
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (artifacts_dir / "benchmarks.json").write_text(
        json.dumps({"data_tier": "local_smoke", "compute_env": "local_cpu"}),
        encoding="utf-8",
    )
    (artifacts_dir / "replays.json").write_text(
        json.dumps({"data_tier": "local_smoke", "count": 0, "replays": []}),
        encoding="utf-8",
    )
    monkeypatch.setenv("FORESIGHT_ARTIFACTS_DIR", str(artifacts_dir))

    app = create_app()

    health = _get_route_endpoint(app, "/api/health")().model_dump()
    assert health["status"] == "ok"
    assert health["artifacts_ready"] is True
    # Strict privacy: no OS/hardware/path leakage in health payload
    health_str = json.dumps(health).lower()
    for forbidden in ("win" + "dows", "gpu", "cpu_model", "users\\", "hostname"):
        assert forbidden not in health_str
    assert set(health.keys()) == {
        "status",
        "service",
        "version",
        "artifacts_ready",
        "prm_ready",
        "data_tier",
    }

    traj = _get_route_endpoint(app, "/api/trajectories")().model_dump()
    assert traj["count"] == 1

    one = _get_route_endpoint(app, "/api/trajectories/{instance_id}")("org__repo-42").model_dump()
    assert one["repo"] == "org/repo"

    bench = _get_route_endpoint(app, "/api/benchmarks")()
    assert bench["compute_env"] == "local_cpu"


def test_vercel_api_entrypoint_has_no_heavy_ml_imports() -> None:
    root = Path(__file__).resolve().parents[1]
    api_source = (root / "src" / "foresight" / "api.py").read_text(encoding="utf-8")
    for heavy in ("import torch", "import duckdb", "import numpy", "import sklearn", "import lightgbm"):
        assert heavy not in api_source
    assert (root / "api" / "index.py").exists()
    # Ensure api/index.py imports cleanly
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import api.index as vercel_entry

    assert vercel_entry.app is not None


def test_post_evaluate_and_simulate_step_with_real_prm() -> None:
    """Test live POST /api/evaluate, POST /api/simulate-step, syntax resilience, and size limits."""
    import pytest
    from fastapi import HTTPException

    from foresight.api import EvaluateRequest, SimulatedStepInput, SimulateStepsRequest

    app = create_app()
    eval_ep = _get_route_endpoint(app, "/api/evaluate")
    sim_ep = _get_route_endpoint(app, "/api/simulate-step")

    repo_files = {
        "pkg/math_ops.py": "def safe_div(a, b):\n    return a / b\n",
        "pkg/service.py": "from pkg.math_ops import safe_div\ndef ratio(x, y):\n    return safe_div(x, y)\n",
    }

    # 1. Clean edit -> real trained 5-model PRM + real AST caller edge
    clean_req = EvaluateRequest(
        issue_description="Handle ZeroDivisionError in safe_div",
        repo_files=repo_files,
        proposed_diff=(
            "diff --git a/pkg/math_ops.py b/pkg/math_ops.py\n"
            "--- a/pkg/math_ops.py\n"
            "+++ b/pkg/math_ops.py\n"
            "@@ -1,2 +1,4 @@\n"
            " def safe_div(a, b):\n"
            "+    if b == 0:\n"
            "+        return None\n"
            "     return a / b\n"
        ),
    )
    res_clean = eval_ep(clean_req)
    assert res_clean.model_source == "pure_python_loro_ensemble"
    assert res_clean.decision in {"COMMIT", "VETO", "FORK"}
    assert res_clean.ast_parse_ok == 1
    assert res_clean.call_graph_fan_in == 1
    assert len(res_clean.member_values) == 5
    assert any(e["source"] == "pkg/service.py" for e in res_clean.caller_edges)

    # 2. Broken syntax -> graceful ast_parse_ok == 0 without crashing
    bad_req = EvaluateRequest(
        issue_description="Broken syntax",
        repo_files=repo_files,
        updated_files={"pkg/math_ops.py": "def safe_div(:\n    return ???\n"},
    )
    res_bad = eval_ep(bad_req)
    assert res_bad.ast_parse_ok == 0

    # 3. Payload size limit (> 400 KB) raises HTTP 413
    huge_req = EvaluateRequest(
        issue_description="huge",
        repo_files={"a.py": "x = 1\n" * 90000},
    )
    with pytest.raises(HTTPException) as exc_info:
        eval_ep(huge_req)
    assert exc_info.value.status_code == 413

    # 4. Multi-step simulate-step endpoint returns real controller trace
    sim_req = SimulateStepsRequest(
        issue_description="Fix safe_div",
        repo_files=repo_files,
        steps=[
            SimulatedStepInput(
                action_summary="Guard zero",
                proposed_diff=clean_req.proposed_diff,
                post_exit_code=0,
                delta_tests_passed=1,
            )
        ],
    )
    sim_res = sim_ep(sim_req)
    assert sim_res["model_source"] == "pure_python_loro_ensemble"
    assert len(sim_res["events"]) == 1


def test_post_branch_foresight_and_github_ssrf_guard() -> None:
    """Verify multi-branch Foresight tree, threshold sensitivity, and GitHub URL SSRF guard."""
    import pytest
    from fastapi import HTTPException

    from foresight.api import (
        BranchForesightRequest,
        GatingInput,
        LoadGitHubProjectRequest,
    )

    app = create_app()
    branch_ep = _get_route_endpoint(app, "/api/branch-foresight")
    gh_ep = _get_route_endpoint(app, "/api/load-github-project")

    repo_files = {
        "core.py": "def parse_record(raw: str) -> dict:\n    return {'raw': raw.strip()}\n",
        "api.py": "from core import parse_record\ndef handle(b):\n    return parse_record(b)\n",
        "cli.py": "from core import parse_record\ndef main(a):\n    return parse_record(a)\n",
    }
    diff = (
        "diff --git a/core.py b/core.py\n"
        "--- a/core.py\n"
        "+++ b/core.py\n"
        "@@ -1,2 +1,4 @@\n"
        " def parse_record(raw: str) -> dict:\n"
        "+    if not raw:\n"
        "+        return {}\n"
        "     return {'raw': raw.strip()}\n"
    )

    # Loose sigma_fork -> COMMIT on Branch 1; tight sigma_fork -> FORK on Branch 1
    res_loose = branch_ep(
        BranchForesightRequest(
            issue_description="Handle empty input in parse_record",
            repo_files=repo_files,
            proposed_diff=diff,
            gating=GatingInput(delta_veto=0.25, sigma_fork=0.45, token_budget=40000),
        )
    )
    res_tight = branch_ep(
        BranchForesightRequest(
            issue_description="Handle empty input in parse_record",
            repo_files=repo_files,
            proposed_diff=diff,
            gating=GatingInput(delta_veto=0.01, sigma_fork=0.001, token_budget=40000),
        )
    )
    assert res_loose["model_source"] == "pure_python_loro_ensemble"
    assert res_loose["call_graph_fan_in"] == 2
    assert len(res_loose["tree_nodes"]) >= 5
    assert res_loose["summary"]["branch1_decision"] != res_tight["summary"]["branch1_decision"]

    # SSRF guard blocks non-GitHub URLs with HTTP 422
    with pytest.raises(HTTPException) as exc:
        gh_ep(LoadGitHubProjectRequest(url="http://169.254.169.254/latest/meta-data/"))
    assert exc.value.status_code == 422
