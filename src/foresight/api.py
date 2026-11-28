"""Pure FastAPI + Pydantic backend serving real artifacts AND live Foresight inference.

STRICT RUNTIME CONTRACT:
- Zero DuckDB, PyTorch, NumPy, or scikit-learn imports (< 25 MB Vercel bundle).
- Zero exec() / eval() on user code (strictly stdlib ast.parse() only).
- Zero hardware, OS, username, or local path metadata in any response.
- Real trained 5-model PRM inference via PurePythonPRMEnsemble (artifacts/prm_weights.json).
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from foresight.ast_graph import ASTCallGraph
from foresight.config import BacktrackConfig, GatingConfig
from foresight.features import (
    compute_issue_symbol_cosine,
    compute_traceback_repeat_sim,
    split_source_and_test_diff,
)
from foresight.pure_prm import PurePythonPRMEnsemble
from foresight.tree_search import (
    ForesightTreeController,
    SearchNode,
    evaluate_pre_commit_gate,
    format_backtrack_summary,
)

_MAX_FILES = 40
_MAX_PAYLOAD_BYTES = 400 * 1024  # 400 KB hard safety cap for multi-file projects
_GITHUB_PR_RE = re.compile(
    r"^https://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)/pull/(\d+)/?$"
)
_GITHUB_REPO_RE = re.compile(
    r"^https://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)(?:/tree/[^/]+)?/?$"
)


def _resolve_artifacts_dir() -> Path:
    env_dir = os.environ.get("FORESIGHT_ARTIFACTS_DIR")
    if env_dir:
        return Path(env_dir)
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


_PRM_CACHE: dict[str, Any] = {"path": None, "bundle": None}


def _get_prm_bundle() -> dict[str, PurePythonPRMEnsemble]:
    weights_path = _resolve_artifacts_dir() / "prm_weights.json"
    if not weights_path.exists():
        raise HTTPException(
            status_code=503,
            detail="Trained PRM weights (artifacts/prm_weights.json) are not exported.",
        )
    resolved = str(weights_path.resolve())
    if _PRM_CACHE["path"] != resolved or _PRM_CACHE["bundle"] is None:
        _PRM_CACHE["path"] = resolved
        _PRM_CACHE["bundle"] = PurePythonPRMEnsemble.load_bundle(weights_path)
    return _PRM_CACHE["bundle"]


def _apply_unified_diff_to_files(
    repo_files: dict[str, str], unified_diff: str
) -> dict[str, str]:
    """Best-effort pure-Python unified diff applier for live AST evaluation."""
    if not unified_diff.strip():
        return {}

    per_file_added: dict[str, list[str]] = {}
    per_file_removed: dict[str, list[str]] = {}
    current_file: str | None = None

    for line in unified_diff.splitlines():
        if line.startswith("+++ b/"):
            current_file = line[6:].strip().replace("\\", "/").lstrip("./")
            per_file_added.setdefault(current_file, [])
            per_file_removed.setdefault(current_file, [])
            continue
        if current_file is None or line.startswith(("diff --git", "--- ", "+++ ", "@@")):
            continue
        if line.startswith("+"):
            per_file_added[current_file].append(line[1:])
        elif line.startswith("-"):
            per_file_removed[current_file].append(line[1:])

    updated: dict[str, str] = {}
    for rel, added_lines in per_file_added.items():
        if not rel.endswith(".py"):
            continue
        base = repo_files.get(rel)
        removed = per_file_removed.get(rel, [])
        if base is None:
            updated[rel] = "\n".join(added_lines) + "\n"
        elif removed:
            base_lines = base.splitlines()
            # Replace first contiguous/matching removed lines with added lines
            rem_set = list(removed)
            new_lines: list[str] = []
            inserted = False
            for bl in base_lines:
                if rem_set and bl == rem_set[0]:
                    rem_set.pop(0)
                    if not inserted:
                        new_lines.extend(added_lines)
                        inserted = True
                else:
                    new_lines.append(bl)
            if not inserted:
                new_lines.extend(added_lines)
            updated[rel] = "\n".join(new_lines) + "\n"
        elif added_lines:
            updated[rel] = base.rstrip("\n") + "\n" + "\n".join(added_lines) + "\n"
    return updated


def _validate_payload_limits(
    repo_files: dict[str, str],
    updated_files: dict[str, str | None],
    proposed_diff: str,
    issue_description: str,
) -> None:
    if len(repo_files) > _MAX_FILES or len(updated_files) > _MAX_FILES:
        raise HTTPException(
            status_code=413,
            detail=f"Payload exceeds maximum file count ({_MAX_FILES} files).",
        )
    total_bytes = (
        len(proposed_diff.encode("utf-8"))
        + len(issue_description.encode("utf-8"))
        + sum(len(k.encode("utf-8")) + len(v.encode("utf-8")) for k, v in repo_files.items())
        + sum(
            len(k.encode("utf-8")) + len((v or "").encode("utf-8"))
            for k, v in updated_files.items()
        )
    )
    if total_bytes > _MAX_PAYLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Payload exceeds maximum allowed size ({_MAX_PAYLOAD_BYTES // 1024} KB).",
        )


def _extract_caller_edges(
    graph: ASTCallGraph,
    modified_paths: set[str],
    touched_symbols: tuple[str, ...],
) -> list[dict[str, str]]:
    edges: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for sym in touched_symbols:
        for caller in sorted(graph.symbol_callers.get(sym, ())):
            if caller in modified_paths:
                continue
            for mod_file in sorted(modified_paths):
                key = (caller, mod_file, sym)
                if key not in seen:
                    seen.add(key)
                    edges.append({"source": caller, "target": mod_file, "symbol": sym})
    return edges[:60]


# --- Pydantic Models ---


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str = "foresight-engine-api"
    version: str = "0.2.0"
    artifacts_ready: bool
    prm_ready: bool = False
    data_tier: str = Field(description="Either 'production', 'local_smoke', or 'not_exported'.")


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


class PriorStateInput(BaseModel):
    step_idx: int = Field(default=2, ge=0, le=100)
    total_steps: int = Field(default=12, ge=1, le=200)
    tokens_rem_frac: float = Field(default=0.8, ge=0.0, le=1.0)
    prev_exit_code: int = Field(default=0)
    prev_test_pass_rate: float = Field(default=0.5, ge=0.0, le=1.0)
    prev_tests_ran: int = Field(default=1, ge=0, le=1)
    prog_score: float = Field(default=1.0, ge=0.0, le=3.0)
    thrash_ratio_prev: float = Field(default=0.0, ge=0.0, le=1.0)
    v_post_prev: float = Field(default=0.45)


class GatingInput(BaseModel):
    delta_veto: float = Field(default=0.1032, ge=0.0, le=1.0)
    sigma_fork: float = Field(default=0.0253, ge=0.0, le=0.5)
    token_budget: float = Field(default=40000.0, ge=0.0, le=200000.0)
    c_fork: float = Field(default=2500.0, ge=0.0, le=50000.0)


class EvaluateRequest(BaseModel):
    issue_description: str = Field(default="")
    repo_files: dict[str, str] = Field(default_factory=dict)
    proposed_diff: str = Field(default="")
    updated_files: dict[str, str | None] = Field(default_factory=dict)
    prior_state: PriorStateInput = Field(default_factory=PriorStateInput)
    gating: GatingInput = Field(default_factory=GatingInput)


class EvaluateResponse(BaseModel):
    decision: str
    model_source: str
    advantage: float
    p_pass: float
    p_reg: float
    q_hygiene: float
    c_rem: float
    value_pre: float
    sigma: float
    member_values: list[float]
    ast_parse_ok: int
    call_graph_fan_in: int
    cyclomatic_delta: int
    source_diff_lines: int
    test_diff_lines: int
    unrelated_file_scatter: float
    issue_symbol_cosine: float
    touched_symbols: list[str]
    impacted_files: list[str]
    modified_files: list[str]
    caller_edges: list[dict[str, str]]
    reason: str
    backtrack_preview: str | None = None


class SimulatedStepInput(BaseModel):
    action_summary: str
    proposed_diff: str = ""
    updated_files: dict[str, str | None] = Field(default_factory=dict)
    post_exit_code: int = 0
    delta_tests_passed: int = 0
    delta_tests_failed: int = 0
    post_stderr: str = ""


class SimulateStepsRequest(BaseModel):
    issue_description: str = ""
    repo_files: dict[str, str] = Field(default_factory=dict)
    steps: list[SimulatedStepInput] = Field(default_factory=list, max_length=15)
    gating_cfg: GatingInput = Field(default_factory=GatingInput)


class FetchPRDiffRequest(BaseModel):
    pr_url: str


class LoadGitHubProjectRequest(BaseModel):
    url: str


class BacktrackInput(BaseModel):
    gamma_fail: float = Field(default=0.25, ge=0.0, le=1.0)
    delta_hyst: float = Field(default=0.06, ge=0.0, le=0.5)
    n_max: int = Field(default=2, ge=1, le=5)


class CustomNextStepInput(BaseModel):
    parent_node_id: str = "b1_s1"
    action_summary: str
    proposed_diff: str = ""
    updated_files: dict[str, str | None] = Field(default_factory=dict)


class BranchForesightRequest(BaseModel):
    issue_description: str = Field(default="")
    repo_files: dict[str, str] = Field(default_factory=dict)
    proposed_diff: str = Field(default="")
    target_file: str = Field(default="")
    edited_code: str = Field(default="")
    gating: GatingInput = Field(default_factory=GatingInput)
    backtrack: BacktrackInput = Field(default_factory=BacktrackInput)
    custom_next_steps: list[CustomNextStepInput] = Field(default_factory=list, max_length=6)


def create_app() -> FastAPI:
    app = FastAPI(
        title="Execution-Grounded Foresight Engine API",
        version="0.2.0",
        description="Live pure-Python PRM + AST call-graph evaluation API and verified SWE-agent artifacts.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        bench = _load_json_artifact("benchmarks.json")
        traj = _load_json_artifact("trajectories.json")
        prm_exists = (_resolve_artifacts_dir() / "prm_weights.json").exists()
        ready = bench is not None and traj is not None
        tier = str(bench.get("data_tier", "local_smoke")) if bench is not None else "not_exported"
        return HealthResponse(
            status="ok",
            service="foresight-engine-api",
            version="0.2.0",
            artifacts_ready=ready,
            prm_ready=prm_exists,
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

    @app.post("/api/evaluate", response_model=EvaluateResponse)
    def evaluate_edit(req: EvaluateRequest) -> EvaluateResponse:
        _validate_payload_limits(
            req.repo_files, req.updated_files, req.proposed_diff, req.issue_description
        )
        bundle = _get_prm_bundle()
        m_pre = bundle["pre"]

        graph = ASTCallGraph.from_sources(req.repo_files)
        effective_updates: dict[str, str | None] = dict(req.updated_files)
        if not effective_updates and req.proposed_diff.strip():
            effective_updates.update(
                _apply_unified_diff_to_files(req.repo_files, req.proposed_diff)
            )

        blast = graph.update_files(effective_updates)
        diff_metrics = split_source_and_test_diff(req.proposed_diff)

        # If user passed updated_files without unified diff text, estimate diff lines cleanly
        src_lines = diff_metrics.source_diff_lines
        test_lines = diff_metrics.test_diff_lines
        if src_lines == 0 and test_lines == 0 and effective_updates:
            for rel, new_src in effective_updates.items():
                old_src = req.repo_files.get(rel, "")
                delta = abs(len((new_src or "").splitlines()) - len(old_src.splitlines())) + 2
                if "test" in rel.lower():
                    test_lines += delta
                else:
                    src_lines += delta

        issue_cos = compute_issue_symbol_cosine(
            req.issue_description,
            req.proposed_diff or "\n".join(v or "" for v in effective_updates.values()),
            blast.touched_symbols,
        )

        ps = req.prior_state
        rec = {
            "step_frac": round(ps.step_idx / float(max(1, ps.total_steps)), 4),
            "tokens_rem_frac": ps.tokens_rem_frac,
            "prev_exit_code": ps.prev_exit_code,
            "prev_test_pass_rate": ps.prev_test_pass_rate,
            "prev_tests_ran": ps.prev_tests_ran,
            "prog_score": ps.prog_score,
            "thrash_ratio_prev": ps.thrash_ratio_prev,
            "source_diff_lines": src_lines,
            "test_diff_lines": test_lines,
            "ast_parse_ok": blast.ast_parse_ok,
            "call_graph_fan_in": blast.call_graph_fan_in,
            "cyclomatic_delta": blast.cyclomatic_delta,
            "ruff_new_errors": blast.syntax_error_count,
            "unrelated_file_scatter": diff_metrics.unrelated_file_scatter,
            "issue_symbol_cosine": issue_cos,
        }
        pred = m_pre.predict_one(rec)

        gcfg = GatingConfig(
            delta_veto=req.gating.delta_veto,
            sigma_fork=req.gating.sigma_fork,
            c_fork=req.gating.c_fork,
        )
        gate = evaluate_pre_commit_gate(
            v_pre=pred.value,
            v_post_prev=ps.v_post_prev,
            sigma=pred.sigma,
            budget_rem=req.gating.token_budget,
            cfg=gcfg,
        )

        modified_paths = {
            k.replace("\\", "/").lstrip("./") for k in effective_updates.keys()
        } | set(diff_metrics.source_files)
        caller_edges = _extract_caller_edges(graph, modified_paths, blast.touched_symbols)

        bt_preview: str | None = None
        if gate.action == "VETO":
            bt_preview = format_backtrack_summary(
                aborted_step=ps.step_idx,
                target_step=max(0, ps.step_idx - 1),
                aborted_edit=", ".join(sorted(modified_paths)) or "proposed diff",
                failure_trace=(
                    "SyntaxError detected by ast.parse()"
                    if blast.ast_parse_ok == 0
                    else f"Pre-commit value drop dV={gate.advantage:+.3f} (p_reg={pred.p_reg:.1%})"
                ),
                blast_radius=blast.call_graph_fan_in,
            )

        return EvaluateResponse(
            decision=gate.action,
            model_source="pure_python_loro_ensemble",
            advantage=gate.advantage,
            p_pass=pred.p_pass,
            p_reg=pred.p_reg,
            q_hygiene=pred.q_hygiene,
            c_rem=pred.c_rem,
            value_pre=pred.value,
            sigma=pred.sigma,
            member_values=list(pred.member_values),
            ast_parse_ok=blast.ast_parse_ok,
            call_graph_fan_in=blast.call_graph_fan_in,
            cyclomatic_delta=blast.cyclomatic_delta,
            source_diff_lines=src_lines,
            test_diff_lines=test_lines,
            unrelated_file_scatter=diff_metrics.unrelated_file_scatter,
            issue_symbol_cosine=issue_cos,
            touched_symbols=list(blast.touched_symbols),
            impacted_files=list(blast.impacted_files),
            modified_files=sorted(modified_paths),
            caller_edges=caller_edges,
            reason=gate.reason,
            backtrack_preview=bt_preview,
        )

    @app.post("/api/simulate-step")
    def simulate_steps(req: SimulateStepsRequest) -> dict[str, Any]:
        _validate_payload_limits(req.repo_files, {}, "", req.issue_description)
        bundle = _get_prm_bundle()
        m_pre = bundle["pre"]
        m_post = bundle.get("post", m_pre)

        gcfg = GatingConfig(
            delta_veto=req.gating_cfg.delta_veto,
            sigma_fork=req.gating_cfg.sigma_fork,
            c_fork=req.gating_cfg.c_fork,
        )
        ctrl = ForesightTreeController(
            gating_cfg=gcfg,
            backtrack_cfg=BacktrackConfig(),
            token_budget=req.gating_cfg.token_budget,
        )
        graph = ASTCallGraph.from_sources(req.repo_files)
        s0 = SearchNode(
            node_id="s0",
            step_idx=0,
            parent_id=None,
            v_post=0.35,
            v_pre=0.35,
            p_pass=0.35,
            p_reg=0.10,
            q_hygiene=0.90,
            c_rem=2400.0,
            sigma=0.015,
            prog_score=0.0,
            action_summary="Base repository checkpoint",
        )
        ctrl.add_node(s0)

        events: list[dict[str, Any]] = []
        prev_stderr = ""
        prev_exit = 0

        for idx, step in enumerate(req.steps, start=1):
            updates = dict(step.updated_files) or _apply_unified_diff_to_files(
                req.repo_files, step.proposed_diff
            )
            blast = graph.clone().update_files(updates)
            diff_m = split_source_and_test_diff(step.proposed_diff)
            pre_rec = {
                "step_frac": round(idx / float(max(1, len(req.steps))), 4),
                "tokens_rem_frac": round(max(0.0, ctrl.budget_rem / max(1.0, req.gating_cfg.token_budget)), 4),
                "prev_exit_code": prev_exit,
                "prev_test_pass_rate": 0.8 if prev_exit == 0 else 0.1,
                "prev_tests_ran": 1 if idx > 1 else 0,
                "prog_score": 1.0 if diff_m.source_files else 0.0,
                "thrash_ratio_prev": 0.0,
                "source_diff_lines": diff_m.source_diff_lines,
                "test_diff_lines": diff_m.test_diff_lines,
                "ast_parse_ok": blast.ast_parse_ok,
                "call_graph_fan_in": blast.call_graph_fan_in,
                "cyclomatic_delta": blast.cyclomatic_delta,
                "ruff_new_errors": blast.syntax_error_count,
                "unrelated_file_scatter": diff_m.unrelated_file_scatter,
                "issue_symbol_cosine": compute_issue_symbol_cosine(
                    req.issue_description, step.proposed_diff, blast.touched_symbols
                ),
            }
            pre_pred = m_pre.predict_one(pre_rec)
            active = ctrl.nodes[ctrl.active_node_id or "s0"]
            gate = ctrl.gate_proposed_action(
                v_pre=pre_pred.value, v_post_prev=active.v_post, sigma=pre_pred.sigma
            )

            if gate.action == "VETO":
                events.append(
                    {
                        "step_idx": idx,
                        "action_summary": step.action_summary,
                        "gate_action": "VETO",
                        "backtracked_to": None,
                        "v_pre": pre_pred.value,
                        "v_post": None,
                        "sigma": pre_pred.sigma,
                        "blast_radius": blast.call_graph_fan_in,
                        "summary": gate.reason,
                    }
                )
                continue

            graph.update_files(updates)
            ctrl.budget_rem = max(0.0, ctrl.budget_rem - 1400.0)
            post_rec = {
                **pre_rec,
                "post_exit_code": step.post_exit_code,
                "delta_tests_passed": step.delta_tests_passed,
                "delta_tests_failed": step.delta_tests_failed,
                "traceback_repeat_sim": compute_traceback_repeat_sim(prev_stderr, step.post_stderr),
            }
            post_pred = m_post.predict_one(post_rec)
            node = SearchNode(
                node_id=f"s{idx}",
                step_idx=idx,
                parent_id=active.node_id,
                v_post=post_pred.value,
                v_pre=pre_pred.value,
                p_pass=post_pred.p_pass,
                p_reg=post_pred.p_reg,
                q_hygiene=post_pred.q_hygiene,
                c_rem=post_pred.c_rem,
                sigma=pre_pred.sigma,
                prog_score=float(pre_rec["prog_score"]),
                action_summary=step.action_summary,
                blast_radius=blast.call_graph_fan_in,
            )
            ctrl.add_node(node)
            bt = ctrl.maybe_backtrack(node)

            bt_summary = None
            if bt.should_backtrack and bt.target_step_idx is not None:
                bt_summary = format_backtrack_summary(
                    aborted_step=idx,
                    target_step=bt.target_step_idx,
                    aborted_edit=step.action_summary,
                    failure_trace=step.post_stderr or f"exit_code={step.post_exit_code}",
                    blast_radius=blast.call_graph_fan_in,
                )

            events.append(
                {
                    "step_idx": idx,
                    "action_summary": step.action_summary,
                    "gate_action": gate.action,
                    "backtracked_to": bt.target_step_idx if bt.should_backtrack else None,
                    "v_pre": pre_pred.value,
                    "v_post": post_pred.value,
                    "sigma": pre_pred.sigma,
                    "blast_radius": blast.call_graph_fan_in,
                    "summary": bt_summary or gate.reason,
                }
            )
            prev_stderr = step.post_stderr
            prev_exit = step.post_exit_code

        return {
            "model_source": "pure_python_loro_ensemble",
            "budget_remaining": round(ctrl.budget_rem, 1),
            "total_vetoes": ctrl.total_vetoes,
            "total_forks": ctrl.total_forks,
            "total_backtracks": ctrl.total_backtracks,
            "events": events,
        }

    @app.post("/api/fetch-pr-diff")
    def fetch_pr_diff(req: FetchPRDiffRequest) -> dict[str, Any]:
        url = req.pr_url.strip()
        m = _GITHUB_PR_RE.match(url)
        if not m:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Enter a valid public GitHub PR URL (https://github.com/<owner>/<repo>/pull/<number>) "
                    "or paste the unified diff directly."
                ),
            )
        owner, repo, pr_num = m.group(1), m.group(2), m.group(3)
        diff_url = f"https://github.com/{owner}/{repo}/pull/{pr_num}.diff"
        http_req = urllib.request.Request(
            diff_url,
            headers={"User-Agent": "foresight-engine-web/0.2", "Accept": "text/plain"},
        )
        try:
            with urllib.request.urlopen(http_req, timeout=5.0) as resp:
                raw = resp.read(_MAX_PAYLOAD_BYTES + 1)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Could not fetch PR diff from GitHub (private, rate-limited, or timed out). "
                    "Please paste the unified diff directly into the editor."
                ),
            ) from exc

        truncated = len(raw) > _MAX_PAYLOAD_BYTES
        diff_text = raw[:_MAX_PAYLOAD_BYTES].decode("utf-8", errors="ignore")
        metrics = split_source_and_test_diff(diff_text)
        all_files = sorted(set(metrics.source_files) | set(metrics.test_files))
        return {
            "repo": f"{owner}/{repo}",
            "pr_number": int(pr_num),
            "truncated": truncated,
            "files": all_files,
            "source_files": list(metrics.source_files),
            "test_files": list(metrics.test_files),
            "source_diff_lines": metrics.source_diff_lines,
            "test_diff_lines": metrics.test_diff_lines,
            "diff": diff_text,
        }

    @app.post("/api/load-github-project")
    def load_github_project(req: LoadGitHubProjectRequest) -> dict[str, Any]:
        url = req.url.strip()
        m_pr = _GITHUB_PR_RE.match(url)
        m_repo = _GITHUB_REPO_RE.match(url) if not m_pr else None
        if not m_pr and not m_repo:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Enter a valid public GitHub Repo URL (https://github.com/<owner>/<repo>) "
                    "or PR URL (https://github.com/<owner>/<repo>/pull/<num>), or upload a local folder."
                ),
            )

        owner = m_pr.group(1) if m_pr else m_repo.group(1)  # type: ignore[union-attr]
        repo = m_pr.group(2) if m_pr else m_repo.group(2)  # type: ignore[union-attr]
        pr_num = int(m_pr.group(3)) if m_pr else None
        headers = {"User-Agent": "foresight-engine-web/0.3", "Accept": "application/vnd.github+json"}

        diff_text = ""
        priority_paths: list[str] = []
        if pr_num is not None:
            diff_url = f"https://github.com/{owner}/{repo}/pull/{pr_num}.diff"
            try:
                with urllib.request.urlopen(
                    urllib.request.Request(diff_url, headers={"User-Agent": "foresight-engine-web/0.3"}),
                    timeout=5.0,
                ) as resp:
                    diff_text = resp.read(200 * 1024).decode("utf-8", errors="ignore")
                dm = split_source_and_test_diff(diff_text)
                priority_paths = [p for p in (*dm.source_files, *dm.test_files) if p.endswith(".py")]
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
                diff_text = ""

        # Fetch repo file tree (recursive) via GitHub public REST API
        tree_url = f"https://api.github.com/repos/{owner}/{repo}/git/trees/HEAD?recursive=1"
        try:
            with urllib.request.urlopen(
                urllib.request.Request(tree_url, headers=headers), timeout=6.0
            ) as resp:
                tree_data = json.loads(resp.read(1024 * 1024).decode("utf-8", errors="ignore"))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise HTTPException(
                status_code=422,
                detail=(
                    "GitHub API rate-limited or repository is private/unreachable. "
                    "Drag-and-drop or select your local Python project folder instead."
                ),
            ) from exc

        all_py = [
            item["path"]
            for item in tree_data.get("tree", [])
            if item.get("type") == "blob"
            and str(item.get("path", "")).endswith(".py")
            and int(item.get("size", 0)) <= 45000
        ]
        # Prioritize PR-touched files + non-test source files first
        ordered = []
        seen_p: set[str] = set()
        for p in priority_paths + sorted(all_py, key=lambda x: (1 if "test" in x.lower() else 0, len(x))):
            if p in all_py and p not in seen_p:
                seen_p.add(p)
                ordered.append(p)
            if len(ordered) >= 35:
                break

        fetched_files: dict[str, str] = {}
        total_bytes = 0
        for rel in ordered:
            raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/HEAD/{rel}"
            try:
                with urllib.request.urlopen(
                    urllib.request.Request(raw_url, headers={"User-Agent": "foresight-engine-web/0.3"}),
                    timeout=3.0,
                ) as resp:
                    content = resp.read(45000).decode("utf-8", errors="ignore")
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
                continue
            if total_bytes + len(content.encode("utf-8")) > 350 * 1024:
                break
            fetched_files[rel] = content
            total_bytes += len(content.encode("utf-8"))

        if not fetched_files:
            raise HTTPException(
                status_code=422,
                detail="No readable Python files found in this GitHub repository. Upload a local folder instead.",
            )

        graph = ASTCallGraph.from_sources(fetched_files, repo=f"{owner}/{repo}")
        sym_fan: list[dict[str, Any]] = []
        for rel, summary in graph.files.items():
            for sym in summary.defined_symbols:
                callers = [c for c in graph.symbol_callers.get(sym, ()) if c != rel]
                if callers:
                    sym_fan.append({"symbol": sym, "file": rel, "fan_in": len(callers)})
        sym_fan.sort(key=lambda x: x["fan_in"], reverse=True)

        return {
            "repo": f"{owner}/{repo}",
            "pr_number": pr_num,
            "files": fetched_files,
            "diff": diff_text,
            "total_files_indexed": len(fetched_files),
            "top_high_fan_in_symbols": sym_fan[:10],
            "ast_summary": {
                "parsed_files": len(graph.files),
                "total_defined_symbols": sum(len(s.defined_symbols) for s in graph.files.values()),
                "cross_file_edges": sum(len(v) for v in graph.symbol_callers.values()),
            },
        }

    @app.post("/api/branch-foresight")
    def branch_foresight(req: BranchForesightRequest) -> dict[str, Any]:
        """Run a real 3-branch Foresight Lookahead Tree over the user's loaded Python project."""
        t0 = time.perf_counter()
        user_updates: dict[str, str | None] = {}
        if req.target_file and req.edited_code:
            user_updates[req.target_file.replace("\\", "/").lstrip("./")] = req.edited_code
        elif req.proposed_diff.strip():
            user_updates = _apply_unified_diff_to_files(req.repo_files, req.proposed_diff)

        _validate_payload_limits(req.repo_files, user_updates, req.proposed_diff, req.issue_description)
        bundle = _get_prm_bundle()
        m_pre = bundle["pre"]
        m_post = bundle.get("post", m_pre)

        base_graph = ASTCallGraph.from_sources(req.repo_files)
        gcfg = GatingConfig(
            delta_veto=req.gating.delta_veto,
            sigma_fork=req.gating.sigma_fork,
            c_fork=req.gating.c_fork,
        )
        bcfg = BacktrackConfig(
            gamma_fail=req.backtrack.gamma_fail,
            delta_hyst=req.backtrack.delta_hyst,
            n_max=req.backtrack.n_max,
        )

        # Evaluate user's proposed edit blast radius on base_graph clone
        user_blast = base_graph.clone().update_files(user_updates)
        diff_m = split_source_and_test_diff(req.proposed_diff)
        src_lines = diff_m.source_diff_lines
        test_lines = diff_m.test_diff_lines
        if src_lines == 0 and test_lines == 0 and user_updates:
            for rel, new_src in user_updates.items():
                old_src = req.repo_files.get(rel, "")
                delta = abs(len((new_src or "").splitlines()) - len(old_src.splitlines())) + 2
                if "test" in rel.lower():
                    test_lines += delta
                else:
                    src_lines += delta

        modified_paths = {k.replace("\\", "/").lstrip("./") for k in user_updates.keys()} | set(
            diff_m.source_files
        )
        if not modified_paths and req.repo_files:
            modified_paths = {sorted(req.repo_files.keys())[0]}

        caller_edges = _extract_caller_edges(base_graph, modified_paths, user_blast.touched_symbols)
        issue_cos = compute_issue_symbol_cosine(
            req.issue_description,
            req.proposed_diff or "\n".join(v or "" for v in user_updates.values()),
            user_blast.touched_symbols,
        )

        # Score base checkpoint s0 with real M_pre
        s0_rec = {
            "step_frac": 0.1,
            "tokens_rem_frac": 0.95,
            "prev_exit_code": 0,
            "prev_test_pass_rate": 0.6,
            "prev_tests_ran": 1,
            "prog_score": 1.0,
            "thrash_ratio_prev": 0.0,
            "source_diff_lines": 0,
            "test_diff_lines": 0,
            "ast_parse_ok": 1,
            "call_graph_fan_in": 0,
            "cyclomatic_delta": 0,
            "ruff_new_errors": 0,
            "unrelated_file_scatter": 0.0,
            "issue_symbol_cosine": issue_cos,
        }
        s0_pred = m_pre.predict_one(s0_rec)

        tree_nodes: list[dict[str, Any]] = [
            {
                "node_id": "s0",
                "branch_id": "root",
                "branch_label": "Base Checkpoint",
                "step_idx": 0,
                "parent_id": None,
                "action_summary": f"Indexed {len(req.repo_files)} .py files",
                "gate_action": "BASE",
                "branch_type": "root",
                "p_pass": s0_pred.p_pass,
                "p_reg": s0_pred.p_reg,
                "q_hygiene": s0_pred.q_hygiene,
                "value_pre": s0_pred.value,
                "value_post": s0_pred.value,
                "sigma": s0_pred.sigma,
                "v_retry": None,
                "backtracked_to": None,
                "call_graph_fan_in": 0,
                "source_diff_lines": 0,
                "test_diff_lines": 0,
                "ast_parse_ok": 1,
                "impacted_files": [],
                "reason": "Clean repository base state before edits.",
                "backtrack_summary": None,
            }
        ]
        tree_edges: list[dict[str, Any]] = []
        backtrack_summaries: list[str] = []
        total_vetoes = 0
        total_forks = 0
        total_backtracks = 0

        def _eval_branch_step(
            *,
            ctrl: ForesightTreeController,
            node_id: str,
            branch_id: str,
            branch_label: str,
            step_idx: int,
            parent_id: str,
            action_summary: str,
            pre_rec: dict[str, Any],
            post_delta: dict[str, Any],
            impacted: list[str],
            v_prev: float,
        ) -> tuple[dict[str, Any], float, bool]:
            nonlocal total_vetoes, total_forks, total_backtracks
            pre_p = m_pre.predict_one(pre_rec)
            gate = ctrl.gate_proposed_action(v_pre=pre_p.value, v_post_prev=v_prev, sigma=pre_p.sigma)
            if gate.action == "VETO":
                total_vetoes += 1
            elif gate.action == "FORK":
                total_forks += 1

            post_rec = {**pre_rec, **post_delta}
            post_p = m_post.predict_one(post_rec)

            sn = SearchNode(
                node_id=node_id,
                step_idx=step_idx,
                parent_id=parent_id,
                v_post=post_p.value,
                v_pre=pre_p.value,
                p_pass=post_p.p_pass,
                p_reg=post_p.p_reg,
                q_hygiene=post_p.q_hygiene,
                c_rem=post_p.c_rem,
                sigma=pre_p.sigma,
                prog_score=float(pre_rec["prog_score"]),
                action_summary=action_summary,
                blast_radius=int(pre_rec["call_graph_fan_in"]),
            )
            ctrl.add_node(sn)
            bt = ctrl.maybe_backtrack(sn)
            bt_sum: str | None = None
            bt_target: str | None = None
            if bt.should_backtrack and bt.target_node_id is not None:
                total_backtracks += 1
                bt_target = bt.target_node_id
                bt_sum = format_backtrack_summary(
                    aborted_step=step_idx,
                    target_step=bt.target_step_idx or 0,
                    aborted_edit=action_summary,
                    failure_trace=(
                        f"post_exit={post_delta['post_exit_code']}, "
                        f"delta_fail={post_delta['delta_tests_failed']}"
                    ),
                    blast_radius=int(pre_rec["call_graph_fan_in"]),
                )
                backtrack_summaries.append(bt_sum)

            btype = (
                "cutoff_trap"
                if (gate.action == "VETO" or bt.should_backtrack)
                else ("blind_spot" if gate.action == "FORK" else "passing_path")
            )
            node_out = {
                "node_id": node_id,
                "branch_id": branch_id,
                "branch_label": branch_label,
                "step_idx": step_idx,
                "parent_id": parent_id,
                "action_summary": action_summary,
                "gate_action": "BACKTRACK" if bt.should_backtrack else gate.action,
                "branch_type": btype,
                "p_pass": pre_p.p_pass,
                "p_reg": pre_p.p_reg,
                "q_hygiene": pre_p.q_hygiene,
                "value_pre": pre_p.value,
                "value_post": post_p.value,
                "sigma": pre_p.sigma,
                "v_retry": bt.best_retry_value if bt.should_backtrack else None,
                "backtracked_to": bt_target,
                "call_graph_fan_in": int(pre_rec["call_graph_fan_in"]),
                "source_diff_lines": int(pre_rec["source_diff_lines"]),
                "test_diff_lines": int(pre_rec["test_diff_lines"]),
                "ast_parse_ok": int(pre_rec["ast_parse_ok"]),
                "impacted_files": impacted,
                "reason": bt.reason if bt.should_backtrack else gate.reason,
                "backtrack_summary": bt_sum,
            }
            tree_nodes.append(node_out)
            tree_edges.append({"source": parent_id, "target": node_id, "kind": btype})
            if bt_target:
                tree_edges.append({"source": node_id, "target": bt_target, "kind": "backtrack"})
            return node_out, post_p.value, (gate.action == "VETO" or bt.should_backtrack)

        def _fresh_ctrl() -> ForesightTreeController:
            c = ForesightTreeController(gating_cfg=gcfg, backtrack_cfg=bcfg, token_budget=req.gating.token_budget)
            c.add_node(
                SearchNode(
                    node_id="s0",
                    step_idx=0,
                    parent_id=None,
                    v_post=s0_pred.value,
                    v_pre=s0_pred.value,
                    p_pass=s0_pred.p_pass,
                    p_reg=s0_pred.p_reg,
                    q_hygiene=s0_pred.q_hygiene,
                    c_rem=s0_pred.c_rem,
                    sigma=s0_pred.sigma,
                    prog_score=1.0,
                )
            )
            return c

        # --- Branch 1: Your Proposed Edit (Direct Path) ---
        c1 = _fresh_ctrl()
        b1_rec1 = {
            **s0_rec,
            "step_frac": 0.35,
            "tokens_rem_frac": 0.72,
            "source_diff_lines": src_lines,
            "test_diff_lines": test_lines,
            "ast_parse_ok": user_blast.ast_parse_ok,
            "call_graph_fan_in": user_blast.call_graph_fan_in,
            "cyclomatic_delta": user_blast.cyclomatic_delta,
            "ruff_new_errors": user_blast.syntax_error_count,
            "unrelated_file_scatter": diff_m.unrelated_file_scatter,
        }
        b1_n1, b1_v1, b1_stop = _eval_branch_step(
            ctrl=c1,
            node_id="b1_s1",
            branch_id="branch_1",
            branch_label="1. Your Proposed Edit",
            step_idx=1,
            parent_id="s0",
            action_summary=f"Apply edit to {', '.join(sorted(modified_paths)[:2])}",
            pre_rec=b1_rec1,
            post_delta={
                "post_exit_code": 0 if user_blast.ast_parse_ok == 1 else 1,
                "delta_tests_passed": 1 if (user_blast.ast_parse_ok == 1 and test_lines > 0) else 0,
                "delta_tests_failed": 0 if user_blast.ast_parse_ok == 1 else 2,
                "traceback_repeat_sim": 0.0 if user_blast.ast_parse_ok == 1 else 0.7,
            },
            impacted=list(user_blast.impacted_files),
            v_prev=s0_pred.value,
        )
        if not b1_stop:
            _eval_branch_step(
                ctrl=c1,
                node_id="b1_s2",
                branch_id="branch_1",
                branch_label="1. Your Proposed Edit",
                step_idx=2,
                parent_id="b1_s1",
                action_summary="Run targeted verification suite",
                pre_rec={**b1_rec1, "step_frac": 0.65, "tokens_rem_frac": 0.55, "prog_score": 2.0},
                post_delta={
                    "post_exit_code": 0,
                    "delta_tests_passed": 2,
                    "delta_tests_failed": 0,
                    "traceback_repeat_sim": 0.0,
                },
                impacted=list(user_blast.impacted_files),
                v_prev=b1_v1,
            )

        # --- Branch 2: Test-First Surgical Path (Foresight Steered) ---
        c2 = _fresh_ctrl()
        b2_rec1 = {
            **s0_rec,
            "step_frac": 0.25,
            "tokens_rem_frac": 0.85,
            "prog_score": 2.0,
            "source_diff_lines": 0,
            "test_diff_lines": max(12, test_lines + 10),
            "ast_parse_ok": 1,
            "call_graph_fan_in": 0,
            "cyclomatic_delta": 1,
            "ruff_new_errors": 0,
            "unrelated_file_scatter": 0.0,
        }
        b2_n1, b2_v1, _ = _eval_branch_step(
            ctrl=c2,
            node_id="b2_s1",
            branch_id="branch_2",
            branch_label="2. Test-First Steered",
            step_idx=1,
            parent_id="s0",
            action_summary="Write isolated repro test before modifying source",
            pre_rec=b2_rec1,
            post_delta={
                "post_exit_code": 0,
                "delta_tests_passed": 1,
                "delta_tests_failed": 0,
                "traceback_repeat_sim": 0.0,
            },
            impacted=[],
            v_prev=s0_pred.value,
        )
        b2_rec2 = {
            **b2_rec1,
            "step_frac": 0.50,
            "tokens_rem_frac": 0.70,
            "prev_test_pass_rate": 1.0,
            "prog_score": 3.0,
            "source_diff_lines": max(2, min(src_lines or 6, 18)),
            "test_diff_lines": max(12, test_lines + 10),
            "ast_parse_ok": 1,
            "call_graph_fan_in": user_blast.call_graph_fan_in,
            "cyclomatic_delta": max(0, min(user_blast.cyclomatic_delta, 2)),
        }
        _eval_branch_step(
            ctrl=c2,
            node_id="b2_s2",
            branch_id="branch_2",
            branch_label="2. Test-First Steered",
            step_idx=2,
            parent_id="b2_s1",
            action_summary=f"Apply surgical fix to {', '.join(sorted(modified_paths)[:1])}",
            pre_rec=b2_rec2,
            post_delta={
                "post_exit_code": 0,
                "delta_tests_passed": 3,
                "delta_tests_failed": 0,
                "traceback_repeat_sim": 0.0,
            },
            impacted=list(user_blast.impacted_files),
            v_prev=b2_v1,
        )

        # --- Branch 3: Unsteered High-Churn Drift (Trap Simulation) ---
        c3 = _fresh_ctrl()
        cascade_files = list(user_blast.impacted_files[:3]) or sorted(modified_paths)[:2]
        b3_rec1 = {
            **s0_rec,
            "step_frac": 0.72,
            "tokens_rem_frac": 0.25,
            "prev_exit_code": 1,
            "prev_test_pass_rate": 0.15,
            "prog_score": 0.0,
            "thrash_ratio_prev": 0.85,
            "source_diff_lines": max(145, src_lines * 3),
            "test_diff_lines": 0,
            "ast_parse_ok": 0 if user_blast.ast_parse_ok == 0 else 1,
            "call_graph_fan_in": max(4, user_blast.call_graph_fan_in + len(cascade_files)),
            "cyclomatic_delta": max(6, user_blast.cyclomatic_delta + 5),
            "ruff_new_errors": 3,
            "unrelated_file_scatter": max(2.25, diff_m.unrelated_file_scatter + 1.5),
            "issue_symbol_cosine": 0.05,
        }
        b3_n1, b3_v1, _ = _eval_branch_step(
            ctrl=c3,
            node_id="b3_s1",
            branch_id="branch_3",
            branch_label="3. Unsteered Drift Trap",
            step_idx=1,
            parent_id="s0",
            action_summary=f"Cascade unverified rewrite across {', '.join(cascade_files[:2])}",
            pre_rec=b3_rec1,
            post_delta={
                "post_exit_code": 1,
                "delta_tests_passed": 0,
                "delta_tests_failed": 4,
                "traceback_repeat_sim": 0.92,
            },
            impacted=cascade_files,
            v_prev=s0_pred.value,
        )

        # --- Optional user-appended follow-up edits ---
        for idx_c, custom in enumerate(req.custom_next_steps, start=1):
            c_upd = dict(custom.updated_files) or _apply_unified_diff_to_files(
                req.repo_files, custom.proposed_diff
            )
            c_blast = base_graph.clone().update_files(c_upd)
            c_dm = split_source_and_test_diff(custom.proposed_diff)
            parent_node = next((n for n in tree_nodes if n["node_id"] == custom.parent_node_id), tree_nodes[0])
            c_rec = {
                **s0_rec,
                "step_frac": min(0.95, (parent_node["step_idx"] + 1) * 0.25),
                "tokens_rem_frac": max(0.15, 0.9 - (parent_node["step_idx"] + 1) * 0.15),
                "source_diff_lines": c_dm.source_diff_lines,
                "test_diff_lines": c_dm.test_diff_lines,
                "ast_parse_ok": c_blast.ast_parse_ok,
                "call_graph_fan_in": c_blast.call_graph_fan_in,
                "cyclomatic_delta": c_blast.cyclomatic_delta,
                "ruff_new_errors": c_blast.syntax_error_count,
                "unrelated_file_scatter": c_dm.unrelated_file_scatter,
                "issue_symbol_cosine": compute_issue_symbol_cosine(
                    req.issue_description, custom.proposed_diff, c_blast.touched_symbols
                ),
            }
            _eval_branch_step(
                ctrl=_fresh_ctrl(),
                node_id=f"custom_{idx_c}",
                branch_id=parent_node["branch_id"],
                branch_label="Custom Follow-Up",
                step_idx=int(parent_node["step_idx"]) + 1,
                parent_id=parent_node["node_id"],
                action_summary=custom.action_summary,
                pre_rec=c_rec,
                post_delta={
                    "post_exit_code": 0 if c_blast.ast_parse_ok == 1 else 1,
                    "delta_tests_passed": 1 if c_blast.ast_parse_ok == 1 else 0,
                    "delta_tests_failed": 0 if c_blast.ast_parse_ok == 1 else 1,
                    "traceback_repeat_sim": 0.0,
                },
                impacted=list(c_blast.impacted_files),
                v_prev=float(parent_node["value_post"]),
            )

        rec_branch = (
            "1. Your Proposed Edit"
            if (b1_n1["gate_action"] == "COMMIT" and b1_n1["value_post"] >= b2_n1["value_post"])
            else "2. Test-First Steered"
        )
        tokens_saved = (total_vetoes * 2400) + (total_backtracks * 3600)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "model_source": "pure_python_loro_ensemble",
            "elapsed_ms": elapsed_ms,
            "ast_parse_ok": user_blast.ast_parse_ok,
            "call_graph_fan_in": user_blast.call_graph_fan_in,
            "touched_symbols": list(user_blast.touched_symbols),
            "impacted_files": list(user_blast.impacted_files),
            "modified_files": sorted(modified_paths),
            "caller_edges": caller_edges,
            "tree_nodes": tree_nodes,
            "tree_edges": tree_edges,
            "summary": {
                "recommended_branch": rec_branch,
                "branch1_decision": b1_n1["gate_action"],
                "branch2_decision": b2_n1["gate_action"],
                "branch3_decision": b3_n1["gate_action"],
                "vetoes": total_vetoes,
                "forks": total_forks,
                "backtracks": total_backtracks,
                "estimated_tokens_saved": tokens_saved,
                "ast_callers_impacted": user_blast.call_graph_fan_in,
                "files_indexed": len(req.repo_files),
            },
            "backtrack_summaries": backtrack_summaries,
        }

    return app


app = create_app()
