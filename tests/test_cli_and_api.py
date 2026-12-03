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
    assert isinstance(out["explanation"], list)
    assert len(out["explanation"]) >= 1
    assert all(isinstance(s, str) and s.strip() for s in out["explanation"])

    # Deterministic repeat + plain-text mode includes explanation sentences
    rc2 = cli_main(["eval-step", "--diff", str(diff_file), "--repo-dir", str(repo), "--json"])
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["explanation"] == out["explanation"]

    rc_plain = cli_main(["eval-step", "--diff", str(diff_file), "--repo-dir", str(repo)])
    assert rc_plain == 0
    plain_stdout = capsys.readouterr().out
    for sentence in out["explanation"]:
        assert sentence in plain_stdout


def test_cli_eval_step_applies_diff_and_uses_real_features(tmp_path: Path, capsys) -> None:
    """Verify eval-step patches files before AST/ruff, computes real cosine & step_frac, and loads .json PRM."""
    from foresight.cli import build_parser
    from foresight.config import GatingConfig
    from foresight.features import MAX_STEP_BUDGET

    # 1. Verify parser defaults align with GatingConfig and explicit prior defaults
    args = build_parser().parse_args(["eval-step", "--diff", "dummy.diff"])
    gcfg = GatingConfig()
    assert args.delta_veto == gcfg.delta_veto
    assert args.sigma_fork == gcfg.sigma_fork
    assert args.step_idx == 1
    assert args.step_frac is None
    assert args.tokens_rem_frac == 0.75
    assert args.prev_test_pass_rate == 0.0
    assert args.prev_tests_ran == 0
    assert args.prev_v_post == 0.45

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "pricing.py").write_text(
        "def compute_discount(price, rate):\n    return price * (1.0 - rate)\n",
        encoding="utf-8",
    )

    # 2. A diff introducing a SyntaxError into a clean file on disk MUST set ast_parse_ok == 0
    bad_diff = tmp_path / "bad.diff"
    bad_diff.write_text(
        "diff --git a/pricing.py b/pricing.py\n"
        "--- a/pricing.py\n"
        "+++ b/pricing.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-def compute_discount(price, rate):\n"
        "+def compute_discount(price, rate:\n"
        "     return price * (1.0 - rate)\n",
        encoding="utf-8",
    )
    rc = cli_main(["eval-step", "--diff", str(bad_diff), "--repo-dir", str(repo), "--json"])
    assert rc == 0
    out_bad = json.loads(capsys.readouterr().out)
    assert out_bad["ast_parse_ok"] == 0
    assert out_bad["ruff_new_errors"] >= 1
    assert isinstance(out_bad["explanation"], list) and out_bad["explanation"]
    assert any("no longer parses" in s for s in out_bad["explanation"])

    # 3. Valid diff + new test file + --issue-text + --step-idx + .json PRM bundle
    good_diff = tmp_path / "good.diff"
    good_diff.write_text(
        "diff --git a/pricing.py b/pricing.py\n"
        "--- a/pricing.py\n"
        "+++ b/pricing.py\n"
        "@@ -1,2 +1,4 @@\n"
        " def compute_discount(price, rate):\n"
        "+    if rate < 0:\n"
        "+        raise ValueError('negative rate')\n"
        "     return price * (1.0 - rate)\n"
        "diff --git a/tests/test_pricing.py b/tests/test_pricing.py\n"
        "--- /dev/null\n"
        "+++ b/tests/test_pricing.py\n"
        "@@ -0,0 +1,3 @@\n"
        "+from pricing import compute_discount\n"
        "+def test_negative_rate():\n"
        "+    assert compute_discount(10, 0.5) == 5.0\n",
        encoding="utf-8",
    )
    weights_json = Path(__file__).resolve().parents[1] / "artifacts" / "prm_weights.json"
    cmd_base = [
        "eval-step",
        "--diff",
        str(good_diff),
        "--repo-dir",
        str(repo),
        "--step-idx",
        "6",
        "--json",
    ]
    if weights_json.exists():
        cmd_base.extend(["--model", str(weights_json)])

    # Empty issue text -> cosine == 0.0 (not hardcoded 0.25)
    rc_empty = cli_main(cmd_base)
    assert rc_empty == 0
    out_empty = json.loads(capsys.readouterr().out)
    assert out_empty["ast_parse_ok"] == 1
    assert out_empty["cyclomatic_delta"] >= 1
    assert out_empty["test_diff_lines"] == 3
    assert out_empty["issue_symbol_cosine"] == 0.0
    assert out_empty["step_frac"] == round(6 / float(MAX_STEP_BUDGET), 4)

    # Matching issue text -> cosine > 0.0
    rc_match = cli_main(
        cmd_base + ["--issue-text", "Handle negative rate in compute_discount"]
    )
    assert rc_match == 0
    out_match = json.loads(capsys.readouterr().out)
    assert out_match["decision"] in {"COMMIT", "VETO", "FORK"}
    assert out_match["issue_symbol_cosine"] > 0.0
    assert out_match["issue_symbol_cosine"] != 0.25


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
    assert isinstance(res_clean.explanation, list) and 1 <= len(res_clean.explanation) <= 3
    assert eval_ep(clean_req).explanation == res_clean.explanation

    # 2. Broken syntax -> graceful ast_parse_ok == 0 without crashing
    bad_req = EvaluateRequest(
        issue_description="Broken syntax",
        repo_files=repo_files,
        updated_files={"pkg/math_ops.py": "def safe_div(:\n    return ???\n"},
    )
    res_bad = eval_ep(bad_req)
    assert res_bad.ast_parse_ok == 0
    assert isinstance(res_bad.explanation, list) and res_bad.explanation
    assert any("no longer parses" in s for s in res_bad.explanation)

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


def test_hunk_aware_unified_diff_applier_multi_hunk_and_repeated_lines() -> None:
    """Hunk-aware diff applier must honor @@ offsets even with repeated `return None` lines."""
    from foresight.api import _apply_unified_diff_to_files

    base = (
        "def first(x):\n"
        "    if not x:\n"
        "        return None\n"
        "    return x\n"
        "\n"
        "def second(y):\n"
        "    if not y:\n"
        "        return None\n"
        "    return y * 2\n"
    )
    diff = (
        "diff --git a/mod.py b/mod.py\n"
        "--- a/mod.py\n"
        "+++ b/mod.py\n"
        "@@ -1,4 +1,4 @@\n"
        " def first(x):\n"
        "     if not x:\n"
        "-        return None\n"
        "+        return ''\n"
        "     return x\n"
        "@@ -6,4 +6,4 @@\n"
        " def second(y):\n"
        "     if not y:\n"
        "-        return None\n"
        "+        return 0\n"
        "     return y * 2\n"
    )
    updated = _apply_unified_diff_to_files({"mod.py": base}, diff)
    assert "mod.py" in updated
    out = updated["mod.py"]
    assert "def first(x):\n    if not x:\n        return ''\n    return x\n" in out
    assert "def second(y):\n    if not y:\n        return 0\n    return y * 2\n" in out


def test_post_branch_foresight_real_mode_a_and_github_ssrf_guard() -> None:
    """Verify real Mode A candidate comparison, hunk ablation, zero fake branches, and SSRF guard."""
    import pytest
    from fastapi import HTTPException

    from foresight.api import (
        BranchForesightRequest,
        CandidateDiffInput,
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
    single_hunk_diff = (
        "diff --git a/core.py b/core.py\n"
        "--- a/core.py\n"
        "+++ b/core.py\n"
        "@@ -1,2 +1,4 @@\n"
        " def parse_record(raw: str) -> dict:\n"
        "+    if not raw:\n"
        "+        return {}\n"
        "     return {'raw': raw.strip()}\n"
    )
    multi_file_diff = (
        single_hunk_diff
        + "diff --git a/tests/test_core.py b/tests/test_core.py\n"
        "--- /dev/null\n"
        "+++ b/tests/test_core.py\n"
        "@@ -0,0 +1,4 @@\n"
        "+from core import parse_record\n"
        "+def test_empty():\n"
        "+    assert parse_record('') == {}\n"
    )

    # 1. Single-hunk diff -> NO fake synthetic branches fabricated (only s0 + 1 real branch)
    res_single = branch_ep(
        BranchForesightRequest(
            issue_description="Handle empty input in parse_record",
            repo_files=repo_files,
            proposed_diff=single_hunk_diff,
            gating=GatingInput(delta_veto=0.25, sigma_fork=0.45, token_budget=40000),
        )
    )
    assert res_single["model_source"] == "pure_python_loro_ensemble"
    assert res_single["eval_stage"] == "Pre-Commit M_pre"
    assert res_single["call_graph_fan_in"] == 2
    assert len(res_single["branches"]) == 1
    assert res_single["branches"][0]["unified_diff"].strip() == single_hunk_diff.strip()
    assert isinstance(res_single["branches"][0]["explanation"], list)
    assert 1 <= len(res_single["branches"][0]["explanation"]) <= 3
    assert res_single["verdict"]["decision"] == res_single["branches"][0]["gate_action"]
    assert res_single["verdict"]["explanation"] == res_single["branches"][0]["explanation"]

    # 2. Multi-file diff (source + test) -> deterministic real hunk/file ablation builds real branches
    res_ablation = branch_ep(
        BranchForesightRequest(
            issue_description="Handle empty input in parse_record",
            repo_files=repo_files,
            proposed_diff=multi_file_diff,
            gating=GatingInput(delta_veto=0.25, sigma_fork=0.45, token_budget=40000),
        )
    )
    assert len(res_ablation["branches"]) >= 2
    assert all(b["eval_stage"] == "Pre-Commit M_pre" for b in res_ablation["branches"])
    assert all(b["unified_diff"].strip() for b in res_ablation["branches"])
    assert all(
        isinstance(b["explanation"], list) and 1 <= len(b["explanation"]) <= 3
        for b in res_ablation["branches"]
    )

    # 2b. Syntax-error diff in branch-foresight -> explanation mentions 'no longer parses'
    broken_diff = (
        "diff --git a/core.py b/core.py\n"
        "--- a/core.py\n"
        "+++ b/core.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-def parse_record(raw: str) -> dict:\n"
        "+def parse_record(raw: str -> dict:\n"
        "     return {'raw': raw.strip()}\n"
    )
    res_broken_branch = branch_ep(
        BranchForesightRequest(
            issue_description="Broken syntax",
            repo_files=repo_files,
            proposed_diff=broken_diff,
            gating=GatingInput(delta_veto=0.25, sigma_fork=0.45, token_budget=40000),
        )
    )
    assert any("no longer parses" in s for s in res_broken_branch["branches"][0]["explanation"])
    assert any("no longer parses" in s for s in res_broken_branch["verdict"]["explanation"])

    # 3. Explicit multi-candidate comparison + threshold sensitivity
    res_loose = branch_ep(
        BranchForesightRequest(
            issue_description="Handle empty input in parse_record",
            repo_files=repo_files,
            candidates=[
                CandidateDiffInput(id="branch_1", label="Patch A", proposed_diff=single_hunk_diff),
                CandidateDiffInput(id="branch_2", label="Patch B", proposed_diff=multi_file_diff),
            ],
            gating=GatingInput(delta_veto=0.25, sigma_fork=0.45, token_budget=40000),
        )
    )
    res_tight = branch_ep(
        BranchForesightRequest(
            issue_description="Handle empty input in parse_record",
            repo_files=repo_files,
            candidates=[
                CandidateDiffInput(id="branch_1", label="Patch A", proposed_diff=single_hunk_diff),
                CandidateDiffInput(id="branch_2", label="Patch B", proposed_diff=multi_file_diff),
            ],
            gating=GatingInput(delta_veto=0.01, sigma_fork=0.001, token_budget=40000),
        )
    )
    assert len(res_loose["branches"]) == 2
    assert res_loose["summary"]["branch1_decision"] != res_tight["summary"]["branch1_decision"]

    # 4. SSRF guard blocks non-GitHub URLs with HTTP 422
    with pytest.raises(HTTPException) as exc:
        gh_ep(LoadGitHubProjectRequest(url="http://169.254.169.254/latest/meta-data/"))
    assert exc.value.status_code == 422


def test_byok_generate_branches_and_key_redaction(monkeypatch) -> None:
    """Verify Mode B BYOK parses 3 real LLM diffs, scores with PRM, and never leaks api_key."""
    import io
    import urllib.error
    import urllib.request

    import pytest
    from fastapi import HTTPException

    from foresight.api import GenerateBranchesRequest

    app = create_app()
    gen_ep = _get_route_endpoint(app, "/api/generate-branches")

    secret_key = "sk-test-SUPERSECRETKEY-99999"
    repo_files = {
        "core.py": "def parse_record(raw: str) -> dict:\n    return {'raw': raw.strip()}\n",
        "api.py": "from core import parse_record\ndef handle(b):\n    return parse_record(b)\n",
    }

    fake_llm_json = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "branches": [
                                {
                                    "label": "1. Minimal Surgical Fix",
                                    "rationale": "Guard empty string.",
                                    "unified_diff": (
                                        "diff --git a/core.py b/core.py\n"
                                        "--- a/core.py\n"
                                        "+++ b/core.py\n"
                                        "@@ -1,2 +1,4 @@\n"
                                        " def parse_record(raw: str) -> dict:\n"
                                        "+    if not raw:\n"
                                        "+        return {}\n"
                                        "     return {'raw': raw.strip()}\n"
                                    ),
                                },
                                {
                                    "label": "2. Defensive Validation",
                                    "rationale": "Check type and strip.",
                                    "unified_diff": (
                                        "diff --git a/core.py b/core.py\n"
                                        "--- a/core.py\n"
                                        "+++ b/core.py\n"
                                        "@@ -1,2 +1,4 @@\n"
                                        " def parse_record(raw: str) -> dict:\n"
                                        "+    if not isinstance(raw, str) or not raw.strip():\n"
                                        "+        return {}\n"
                                        "     return {'raw': raw.strip()}\n"
                                    ),
                                },
                                {
                                    "label": "3. Broken Syntax Draft",
                                    "rationale": "Intentional syntax error.",
                                    "unified_diff": (
                                        "diff --git a/core.py b/core.py\n"
                                        "--- a/core.py\n"
                                        "+++ b/core.py\n"
                                        "@@ -1,2 +1,2 @@\n"
                                        "-def parse_record(raw: str) -> dict:\n"
                                        "+def parse_record(raw: str -> dict:\n"
                                        "     return {'raw': raw.strip()}\n"
                                    ),
                                },
                            ]
                        }
                    )
                }
            }
        ]
    }

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, _n=-1):
            return json.dumps(fake_llm_json).encode("utf-8")

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=12.0: _FakeResp())
    res = gen_ep(
        GenerateBranchesRequest(
            provider="openai",
            api_key=secret_key,
            issue_description="Handle empty input",
            repo_files=repo_files,
        )
    )
    assert res["mode"] == "byok_live_llm"
    assert len(res["branches"]) == 3
    assert res["branches"][0]["ast_parse_ok"] == 1
    assert res["branches"][2]["ast_parse_ok"] == 0
    assert secret_key not in json.dumps(res)

    # Error path: HTTP 401 must return 422 and NEVER leak api_key
    def _raise_401(req, timeout=12.0):
        raise urllib.error.HTTPError(
            req.full_url, 401, f"Unauthorized for {secret_key}", {}, io.BytesIO(b"bad key")
        )

    monkeypatch.setattr(urllib.request, "urlopen", _raise_401)
    with pytest.raises(HTTPException) as exc:
        gen_ep(
            GenerateBranchesRequest(
                provider="openai",
                api_key=secret_key,
                issue_description="Handle empty input",
                repo_files=repo_files,
            )
        )
    assert exc.value.status_code == 422
    assert secret_key not in str(exc.value.detail)


def test_post_index_repo_top_risky_symbols_and_limit() -> None:
    """Verify POST /api/index-repo ranks top 5 riskiest symbols and enforces 413 payload limit."""
    import pytest
    from fastapi import HTTPException

    from foresight.api import IndexRepoRequest

    app = create_app()
    idx_ep = _get_route_endpoint(app, "/api/index-repo")

    repo_files = {
        "core.py": (
            "def hot_fn(x):\n"
            "    if x > 0:\n"
            "        return x + 1\n"
            "    return 0\n"
            "def cold_fn(y):\n"
            "    return y\n"
        ),
        "a.py": "from core import hot_fn\ndef fa():\n    return hot_fn(1)\n",
        "b.py": "from core import hot_fn\ndef fb():\n    return hot_fn(2)\n",
        "c.py": "from core import hot_fn\ndef fc():\n    return hot_fn(3)\n",
    }
    res = idx_ep(IndexRepoRequest(repo_files=repo_files))
    assert res["files_indexed"] == 4
    top = res["top_risky_symbols"]
    assert 1 <= len(top) <= 5
    assert top[0]["symbol"] == "hot_fn"
    assert top[0]["file"] == "core.py"
    assert top[0]["caller_count"] == 3
    assert set(top[0]["callers"]) == {"a.py", "b.py", "c.py"}
    assert top[0]["complexity"] >= 2

    # Payload limit (> 400 KB) raises HTTP 413
    with pytest.raises(HTTPException) as exc:
        idx_ep(IndexRepoRequest(repo_files={"big.py": "x = 1\n" * 90000}))
    assert exc.value.status_code == 413


def test_github_fetch_error_messages_are_human_readable(monkeypatch) -> None:
    """Verify 403/429 rate limits and 404 missing/private errors return clean messages without tracebacks."""
    import io
    import urllib.error
    import urllib.request

    import pytest
    from fastapi import HTTPException

    from foresight.api import FetchPRDiffRequest, LoadGitHubProjectRequest

    app = create_app()
    fetch_ep = _get_route_endpoint(app, "/api/fetch-pr-diff")
    load_ep = _get_route_endpoint(app, "/api/load-github-project")

    for status_code in (403, 429):
        def _raise_rate_limit(req: urllib.request.Request, *, timeout: float = 5.0, code=status_code):
            raise urllib.error.HTTPError(
                req.full_url, code, "Rate limit", {}, io.BytesIO(b"rate limit")
            )

        monkeypatch.setattr("foresight.api._safe_github_urlopen", _raise_rate_limit)
        with pytest.raises(HTTPException) as pr_exc:
            fetch_ep(FetchPRDiffRequest(pr_url="https://github.com/octocat/hello-world/pull/1"))
        assert pr_exc.value.status_code == 422
        assert "github rate limit" in pr_exc.value.detail.lower()
        assert "traceback" not in pr_exc.value.detail.lower()

        with pytest.raises(HTTPException) as repo_exc:
            load_ep(LoadGitHubProjectRequest(url="https://github.com/octocat/hello-world"))
        assert repo_exc.value.status_code == 422
        assert "github rate limit" in repo_exc.value.detail.lower()
        assert "traceback" not in repo_exc.value.detail.lower()

    def _raise_404(req: urllib.request.Request, *, timeout: float = 5.0):
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(b"not found"))

    monkeypatch.setattr("foresight.api._safe_github_urlopen", _raise_404)
    with pytest.raises(HTTPException) as pr_404:
        fetch_ep(FetchPRDiffRequest(pr_url="https://github.com/octocat/hello-world/pull/999"))
    assert pr_404.value.status_code == 422
    detail_pr = pr_404.value.detail.lower()
    assert "private" in detail_pr or "nonexistent" in detail_pr
    assert "pr" in detail_pr
    assert "traceback" not in detail_pr

    with pytest.raises(HTTPException) as repo_404:
        load_ep(LoadGitHubProjectRequest(url="https://github.com/octocat/missing-repo"))
    assert repo_404.value.status_code == 422
    detail_repo = repo_404.value.detail.lower()
    assert "private" in detail_repo or "nonexistent" in detail_repo
    assert "repository" in detail_repo or "repo" in detail_repo
    assert "traceback" not in detail_repo
