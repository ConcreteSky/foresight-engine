"""Pure FastAPI + Pydantic backend serving real artifacts AND live Foresight inference.

STRICT RUNTIME CONTRACT:
- Zero DuckDB, PyTorch, NumPy, or scikit-learn imports (< 25 MB Vercel bundle).
- Zero exec() / eval() on user code (strictly stdlib ast.parse() only).
- Zero hardware, OS, username, or local path metadata in any response.
- Real trained 5-model PRM inference via PurePythonPRMEnsemble (artifacts/prm_weights.json).
"""

from __future__ import annotations

import difflib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal, Mapping, NoReturn

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from foresight import __version__
from foresight.ast_graph import ASTCallGraph, parse_python_file_summary
from foresight.config import BacktrackConfig, GatingConfig
from foresight.explain import explain_decision
from foresight.features import (
    MAX_STEP_BUDGET,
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
_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,99}$")
_ALLOWED_GITHUB_HOSTS = frozenset(
    {
        "github.com",
        "api.github.com",
        "raw.githubusercontent.com",
        "patch-diff.githubusercontent.com",
    }
)


class _SafeHostRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block HTTP redirects to non-HTTPS or non-allowlisted hosts (SSRF protection)."""

    def __init__(self, allowed_hosts: frozenset[str]) -> None:
        super().__init__()
        self._allowed_hosts = allowed_hosts

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        parsed = urllib.parse.urlparse(newurl)
        host = (parsed.hostname or "").lower()
        if parsed.scheme != "https" or host not in self._allowed_hosts:
            raise urllib.error.URLError(f"Blocked redirect to disallowed host: {host or 'unknown'}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _safe_github_urlopen(req: urllib.request.Request, *, timeout: float) -> Any:
    """Open a GitHub HTTPS URL while strictly enforcing host allowlist across redirects."""
    parsed = urllib.parse.urlparse(req.full_url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or host not in _ALLOWED_GITHUB_HOSTS:
        raise urllib.error.URLError(f"Blocked request to disallowed host: {host or 'unknown'}")
    opener = urllib.request.build_opener(_SafeHostRedirectHandler(_ALLOWED_GITHUB_HOSTS))
    return opener.open(req, timeout=timeout)


def _validate_github_slug(owner: str, repo: str) -> None:
    if owner in {".", ".."} or repo in {".", ".."} or ".." in owner or ".." in repo:
        raise HTTPException(status_code=422, detail="Invalid GitHub repository owner or name.")


def _raise_github_fetch_error(
    exc: Exception, *, target_label: str, fallback_action: str
) -> NoReturn:
    """Translate GitHub HTTP/network errors into safe human-readable 422 responses."""
    if isinstance(exc, urllib.error.HTTPError):
        if exc.code in {403, 429}:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"GitHub rate limit exceeded (HTTP {exc.code}) while fetching {target_label}. "
                    f"Wait a moment and retry, or {fallback_action}."
                ),
            ) from None
        if exc.code == 404:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"GitHub {target_label} was not found or belongs to a private or nonexistent repository "
                    f"(HTTP 404). Check the URL, or {fallback_action}."
                ),
            ) from None
        raise HTTPException(
            status_code=422,
            detail=(
                f"GitHub returned HTTP {exc.code} while fetching {target_label}. "
                f"Please {fallback_action}."
            ),
        ) from None
    raise HTTPException(
        status_code=422,
        detail=(
            f"Timed out or could not reach GitHub while fetching {target_label}. "
            f"Please {fallback_action}."
        ),
    ) from None


def _broken_python_files(updates: Mapping[str, str | None], ast_parse_ok: int) -> list[str]:
    """Return sorted relative paths of modified Python files that fail ast.parse()."""
    if ast_parse_ok != 0:
        return []
    broken: list[str] = []
    for raw_path, source in updates.items():
        rel = raw_path.replace("\\", "/").lstrip("./")
        if not rel.endswith(".py") or source is None:
            continue
        if not parse_python_file_summary(rel, source).parse_ok:
            broken.append(rel)
    return sorted(set(broken))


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


_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _parse_unified_diff_sections(unified_diff: str) -> list[dict[str, Any]]:
    """Parse a unified diff into per-file sections with structured hunks."""
    sections: list[dict[str, Any]] = []
    cur_sec: dict[str, Any] | None = None
    cur_hunk: dict[str, Any] | None = None

    for line in unified_diff.splitlines():
        if line.startswith("diff --git "):
            cur_sec = {"header": [line], "file": None, "hunks": []}
            sections.append(cur_sec)
            cur_hunk = None
            continue
        if line.startswith("--- "):
            if cur_sec is None:
                cur_sec = {"header": [], "file": None, "hunks": []}
                sections.append(cur_sec)
            cur_sec["header"].append(line)
            continue
        if line.startswith("+++ "):
            if cur_sec is None:
                cur_sec = {"header": [], "file": None, "hunks": []}
                sections.append(cur_sec)
            cur_sec["header"].append(line)
            raw_path = line[4:].strip()
            if raw_path.startswith("b/"):
                raw_path = raw_path[2:]
            if raw_path != "/dev/null":
                cur_sec["file"] = raw_path.replace("\\", "/").lstrip("./")
            cur_hunk = None
            continue
        m_hunk = _HUNK_HEADER_RE.match(line)
        if m_hunk:
            if cur_sec is None:
                continue
            cur_hunk = {
                "header": line,
                "old_start": int(m_hunk.group(1)),
                "old_count": int(m_hunk.group(2)) if m_hunk.group(2) is not None else 1,
                "new_start": int(m_hunk.group(3)),
                "new_count": int(m_hunk.group(4)) if m_hunk.group(4) is not None else 1,
                "lines": [],
            }
            cur_sec["hunks"].append(cur_hunk)
            continue
        if cur_hunk is not None and line.startswith((" ", "+", "-", "\\")):
            if not line.startswith("\\"):
                cur_hunk["lines"].append(line)
        elif cur_sec is not None and cur_hunk is None and line.startswith(("+", "-")):
            # Hunk-headerless simplified diff fallback
            cur_hunk = {
                "header": "@@ -1,1 +1,1 @@",
                "old_start": 1,
                "old_count": 0,
                "new_start": 1,
                "new_count": 0,
                "lines": [line],
            }
            cur_sec["hunks"].append(cur_hunk)
    return [s for s in sections if s["file"]]


def _render_diff_sections(sections: list[dict[str, Any]]) -> str:
    """Re-serialize parsed diff sections back into a valid unified diff string."""
    out: list[str] = []
    for sec in sections:
        out.extend(sec["header"])
        for h in sec["hunks"]:
            out.append(h["header"])
            out.extend(h["lines"])
    return "\n".join(out) + ("\n" if out else "")


def _apply_unified_diff_to_files(
    repo_files: dict[str, str], unified_diff: str
) -> dict[str, str]:
    """Hunk-aware pure-Python unified diff applier for live AST evaluation.

    Honors ``@@ -old_start,old_count +new_start,new_count @@`` line offsets with a
    ±5 line context-match fallback so multi-hunk diffs and repeated lines apply
    accurately without corrupting Python syntax.
    """
    if not unified_diff.strip():
        return {}

    sections = _parse_unified_diff_sections(unified_diff)
    updated: dict[str, str] = {}

    for sec in sections:
        rel = str(sec["file"])
        if not rel.endswith(".py"):
            continue
        hunks = sec["hunks"]
        if not hunks:
            continue

        base = repo_files.get(rel)
        if base is None:
            new_lines: list[str] = []
            for h in hunks:
                for hl in h["lines"]:
                    if hl.startswith("+") or hl.startswith(" "):
                        new_lines.append(hl[1:])
            updated[rel] = "\n".join(new_lines) + ("\n" if new_lines else "")
            continue

        lines = base.splitlines()
        offset = 0
        for h in hunks:
            old_block = [hl[1:] for hl in h["lines"] if hl.startswith((" ", "-"))]
            new_block = [hl[1:] for hl in h["lines"] if hl.startswith((" ", "+"))]

            if not old_block:
                insert_at = max(0, min(len(lines), (h["old_start"] - 1 if h["old_start"] > 0 else 0) + offset))
                lines[insert_at:insert_at] = new_block
                offset += len(new_block)
                continue

            expected = max(0, (h["old_start"] - 1) + offset)
            match_idx: int | None = None

            # 1. Exact offset match or ±5 line fuzzy window
            search_offsets = [0]
            for d in range(1, 6):
                search_offsets.extend([d, -d])
            for d in search_offsets:
                cand = expected + d
                if 0 <= cand <= len(lines) - len(old_block):
                    if lines[cand : cand + len(old_block)] == old_block:
                        match_idx = cand
                        break

            # 2. Fallback: first exact block match anywhere in file
            if match_idx is None:
                for cand in range(0, len(lines) - len(old_block) + 1):
                    if lines[cand : cand + len(old_block)] == old_block:
                        match_idx = cand
                        break

            if match_idx is not None:
                lines[match_idx : match_idx + len(old_block)] = new_block
                offset += len(new_block) - len(old_block)
            else:
                # Last-resort: insert additions near expected line without destroying file
                insert_at = max(0, min(len(lines), expected))
                added_only = [hl[1:] for hl in h["lines"] if hl.startswith("+")]
                lines[insert_at:insert_at] = added_only
                offset += len(added_only)

        updated[rel] = "\n".join(lines) + ("\n" if lines else "")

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
    return graph.caller_edges_for(modified_paths, touched_symbols)[:60]


# --- Pydantic Models ---


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str = "foresight-engine-api"
    version: str = __version__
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
    explanation: list[str] = Field(default_factory=list)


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
    total_steps: int = Field(
        default=12,
        ge=1,
        le=200,
        description="Deprecated/ignored: /api/evaluate uses fixed MAX_STEP_BUDGET = 30.",
    )
    tokens_rem_frac: float = Field(default=0.8, ge=0.0, le=1.0)
    prev_exit_code: int = Field(default=0)
    prev_test_pass_rate: float = Field(default=0.5, ge=0.0, le=1.0)
    prev_tests_ran: int = Field(default=1, ge=0, le=1)
    prog_score: float = Field(default=1.0, ge=0.0, le=3.0)
    thrash_ratio_prev: float = Field(default=0.0, ge=0.0, le=1.0)
    v_post_prev: float = Field(default=0.45)


_DEFAULT_GATING = GatingConfig()


class GatingInput(BaseModel):
    delta_veto: float = Field(default=_DEFAULT_GATING.delta_veto, ge=0.0, le=1.0)
    sigma_fork: float = Field(default=_DEFAULT_GATING.sigma_fork, ge=0.0, le=0.5)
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
    explanation: list[str]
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


class IndexRepoRequest(BaseModel):
    repo_files: dict[str, str] = Field(default_factory=dict)


def _compute_top_risky_symbols(graph: ASTCallGraph, limit: int = 5) -> tuple[list[dict[str, Any]], int]:
    """Return (top_risky_symbols, total_qualified_edges) sorted by (caller_count DESC, complexity DESC)."""
    items: list[dict[str, Any]] = []
    total_edges = 0
    for rel, summary in graph.files.items():
        file_edges = graph.caller_edges_for({rel}, set(summary.defined_symbols))
        total_edges += len(file_edges)
        by_sym: dict[str, set[str]] = {}
        for e in file_edges:
            by_sym.setdefault(e["symbol"], set()).add(e["source"])
        for sym in summary.defined_symbols:
            callers = sorted(by_sym.get(sym, ()))
            items.append(
                {
                    "symbol": sym,
                    "file": rel,
                    "caller_count": len(callers),
                    "callers": callers,
                    "complexity": summary.cyclomatic_complexity,
                }
            )
    items.sort(key=lambda x: (-int(x["caller_count"]), -int(x["complexity"]), str(x["file"]), str(x["symbol"])))
    return items[:limit], total_edges


class BacktrackInput(BaseModel):
    gamma_fail: float = Field(default=0.25, ge=0.0, le=1.0)
    delta_hyst: float = Field(default=0.06, ge=0.0, le=0.5)
    n_max: int = Field(default=2, ge=1, le=5)


class CandidateDiffInput(BaseModel):
    id: str = Field(default="")
    label: str = Field(default="")
    proposed_diff: str = Field(default="")
    updated_files: dict[str, str | None] = Field(default_factory=dict)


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
    candidates: list[CandidateDiffInput] = Field(default_factory=list, max_length=4)
    gating: GatingInput = Field(default_factory=GatingInput)
    backtrack: BacktrackInput = Field(default_factory=BacktrackInput)
    custom_next_steps: list[CustomNextStepInput] = Field(default_factory=list, max_length=6)


class GenerateBranchesRequest(BaseModel):
    provider: Literal["openai", "openrouter", "groq", "gemini"]
    api_key: str = Field(min_length=8, max_length=300)
    model: str | None = Field(default=None, max_length=120)
    issue_description: str = Field(default="")
    repo_files: dict[str, str] = Field(default_factory=dict)
    gating: GatingInput = Field(default_factory=GatingInput)


_BYOK_DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-4o-mini",
    "openrouter": "openai/gpt-4o-mini",
    "groq": "llama-3.3-70b-versatile",
    "gemini": "gemini-2.0-flash",
}


def _is_test_path(rel_path: str) -> bool:
    low = rel_path.lower()
    name = low.rsplit("/", 1)[-1]
    return "tests/" in low or "/test_" in low or name.startswith("test_") or name.endswith("_test.py")


def _build_real_ablation_candidates(
    *,
    repo_files: dict[str, str],
    proposed_diff: str,
    target_file: str,
    edited_code: str,
) -> list[dict[str, Any]]:
    """Deterministically build 1-3 100% REAL unified-diff candidates from the user's actual edit."""
    effective_diff = proposed_diff.strip()
    if not effective_diff and target_file and edited_code:
        rel = target_file.replace("\\", "/").lstrip("./")
        old_lines = repo_files.get(rel, "").splitlines(keepends=True)
        new_lines = edited_code.splitlines(keepends=True)
        diff_iter = difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{rel}",
            tofile=f"b/{rel}",
        )
        effective_diff = f"diff --git a/{rel} b/{rel}\n" + "".join(diff_iter)

    if not effective_diff:
        return []

    sections = _parse_unified_diff_sections(effective_diff)
    candidates: list[dict[str, Any]] = [
        {
            "id": "branch_1",
            "label": "1. Full Proposed Diff",
            "rationale": "User's complete unified diff evaluated as-is.",
            "proposed_diff": effective_diff,
            "updated_files": {},
        }
    ]
    seen_diffs: set[str] = {effective_diff.strip()}

    if not sections:
        return candidates

    # Candidate 2: Primary-File Minimal Scope (when diff spans >= 2 files)
    source_secs = [s for s in sections if not _is_test_path(str(s["file"]))]
    test_secs = [s for s in sections if _is_test_path(str(s["file"]))]
    primary_sec = source_secs[0] if source_secs else sections[0]

    if len(sections) >= 2:
        primary_diff = _render_diff_sections([primary_sec]).strip()
        if primary_diff and primary_diff not in seen_diffs:
            seen_diffs.add(primary_diff)
            candidates.append(
                {
                    "id": f"branch_{len(candidates) + 1}",
                    "label": f"{len(candidates) + 1}. Primary-File Minimal Scope",
                    "rationale": (
                        f"Isolates hunks touching only {primary_sec['file']} "
                        "to measure multi-file scatter & blast radius."
                    ),
                    "proposed_diff": primary_diff,
                    "updated_files": {},
                }
            )

    # Candidate 3: Source-Only (No Test Hunks) OR Single-Hunk Subset
    if source_secs and test_secs:
        src_only_diff = _render_diff_sections(source_secs).strip()
        if src_only_diff and src_only_diff not in seen_diffs:
            seen_diffs.add(src_only_diff)
            candidates.append(
                {
                    "id": f"branch_{len(candidates) + 1}",
                    "label": f"{len(candidates) + 1}. Source-Only (No Test Hunks)",
                    "rationale": (
                        "Removes test hunks to quantify how test coverage "
                        "affects PRM survival probability."
                    ),
                    "proposed_diff": src_only_diff,
                    "updated_files": {},
                }
            )

    if len(candidates) < 3 and len(primary_sec["hunks"]) >= 2:
        first_hunk_sec = {
            "header": primary_sec["header"],
            "file": primary_sec["file"],
            "hunks": [primary_sec["hunks"][0]],
        }
        single_hunk_diff = _render_diff_sections([first_hunk_sec]).strip()
        if single_hunk_diff and single_hunk_diff not in seen_diffs:
            seen_diffs.add(single_hunk_diff)
            candidates.append(
                {
                    "id": f"branch_{len(candidates) + 1}",
                    "label": f"{len(candidates) + 1}. Single-Hunk Subset",
                    "rationale": (
                        f"Evaluates only the first hunk of {primary_sec['file']} "
                        "to isolate core hunk risk."
                    ),
                    "proposed_diff": single_hunk_diff,
                    "updated_files": {},
                }
            )

    return candidates[:3]


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse strict JSON object from an LLM response (tolerating markdown code fences)."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    raise ValueError("LLM response did not contain a valid JSON object.")


def _call_byok_llm(
    *,
    provider: Literal["openai", "openrouter", "groq", "gemini"],
    api_key: str,
    model: str,
    issue_description: str,
    repo_files: dict[str, str],
) -> list[dict[str, str]]:
    """Call user-supplied LLM provider via stdlib urllib.request (12s timeout; never leaks api_key)."""
    if any(ord(c) < 32 or ord(c) == 127 for c in api_key):
        raise HTTPException(
            status_code=422,
            detail="Invalid API key format: control characters are not allowed.",
        )
    if not _MODEL_NAME_RE.match(model) or ".." in model:
        raise HTTPException(
            status_code=422,
            detail="Invalid model identifier. Use alphanumeric characters, '.', '-', '_', ':', or '/'.",
        )
    # Keep prompt compact so small/fast models respond well under 12s
    file_chunks: list[str] = []
    budget_chars = 16000
    used_chars = 0
    for rel in sorted(repo_files.keys()):
        code = repo_files[rel]
        snippet = code[:3500]
        entry = f"### FILE: {rel}\n```python\n{snippet}\n```\n"
        if used_chars + len(entry) > budget_chars and file_chunks:
            break
        file_chunks.append(entry)
        used_chars += len(entry)

    system_prompt = (
        "You are a senior Python engineer generating 3 genuinely competing unified diffs "
        "for a code change. Return ONLY valid JSON with the exact schema:\n"
        '{"branches": [\n'
        '  {"label": "1. Minimal Surgical Fix", "rationale": "short", "unified_diff": "diff --git ..."},\n'
        '  {"label": "2. Defensive Refactor", "rationale": "short", "unified_diff": "diff --git ..."},\n'
        '  {"label": "3. Test-First + Regression Test", "rationale": "short", "unified_diff": "diff --git ..."}\n'
        "]}\n"
        "Every unified_diff MUST be a valid standard git unified diff with --- a/path, +++ b/path, "
        "and accurate @@ -old,cnt +new,cnt @@ hunk headers matching the provided files. No prose outside JSON."
    )
    user_prompt = (
        f"TASK / ISSUE:\n{issue_description.strip() or 'Improve reliability and edge-case handling.'}\n\n"
        f"REPOSITORY PYTHON FILES:\n{''.join(file_chunks)}"
    )

    try:
        if provider == "gemini":
            endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            body = json.dumps(
                {
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                    "generationConfig": {
                        "temperature": 0.4,
                        "responseMimeType": "application/json",
                    },
                }
            ).encode("utf-8")
            http_req = urllib.request.Request(
                endpoint,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                    "User-Agent": "foresight-engine-byok/0.3",
                },
                method="POST",
            )
        else:
            endpoint_map = {
                "openai": "https://api.openai.com/v1/chat/completions",
                "openrouter": "https://openrouter.ai/api/v1/chat/completions",
                "groq": "https://api.groq.com/openai/v1/chat/completions",
            }
            payload_dict: dict[str, Any] = {
                "model": model,
                "temperature": 0.4,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if provider in {"openai", "groq"}:
                payload_dict["response_format"] = {"type": "json_object"}
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "foresight-engine-byok/0.3",
            }
            if provider == "openrouter":
                headers["HTTP-Referer"] = "https://foresight-engine-two.vercel.app"
                headers["X-Title"] = "Foresight Engine"
            http_req = urllib.request.Request(
                endpoint_map[provider],
                data=json.dumps(payload_dict).encode("utf-8"),
                headers=headers,
                method="POST",
            )

        with urllib.request.urlopen(http_req, timeout=12.0) as resp:
            raw_body = resp.read(512 * 1024).decode("utf-8", errors="ignore")
    except urllib.error.HTTPError as exc:
        code = exc.code
        if code in {401, 403}:
            raise HTTPException(
                status_code=422,
                detail=f"{provider} rejected the API key (HTTP {code}). Check your key and try again.",
            ) from None
        if code == 429:
            raise HTTPException(
                status_code=422,
                detail=f"{provider} rate limit or quota exceeded (HTTP 429). Try again or switch model.",
            ) from None
        raise HTTPException(
            status_code=422,
            detail=f"{provider} request failed with HTTP {code}. Verify the model name and key.",
        ) from None
    except (urllib.error.URLError, TimeoutError, ValueError):
        raise HTTPException(
            status_code=422,
            detail=f"Timed out or could not reach {provider} within 12s.",
        ) from None

    try:
        data = json.loads(raw_body)
        if provider == "gemini":
            content = data["candidates"][0]["content"]["parts"][0]["text"]
        else:
            content = data["choices"][0]["message"]["content"]
        parsed = _extract_json_object(str(content))
        raw_branches = parsed.get("branches")
        if not isinstance(raw_branches, list) or not raw_branches:
            raise ValueError("Missing 'branches' array in LLM output.")
    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError):
        raise HTTPException(
            status_code=422,
            detail=(
                f"{provider} returned malformed JSON instead of 3 unified diffs. "
                "Try again or pick a stronger model."
            ),
        ) from None

    out: list[dict[str, str]] = []
    for idx, item in enumerate(raw_branches[:3], start=1):
        if not isinstance(item, dict):
            continue
        diff_txt = str(item.get("unified_diff", "")).strip()
        if not diff_txt:
            continue
        out.append(
            {
                "id": f"branch_{idx}",
                "label": str(item.get("label") or f"{idx}. LLM Candidate {idx}")[:80],
                "rationale": str(item.get("rationale") or "LLM-generated candidate patch.")[:220],
                "proposed_diff": diff_txt,
            }
        )
    if not out:
        raise HTTPException(
            status_code=422,
            detail=f"{provider} did not return any non-empty unified diffs.",
        )
    return out


def _build_trajectory_payload(item: Mapping[str, Any]) -> TrajectoryTreePayload:
    """Build a TrajectoryTreePayload with deterministic node explanations."""
    enriched_nodes: list[TreeNodePayload] = []
    for node in item.get("nodes", []):
        node_features = {
            "ast_parse_ok": node["ast_parse_ok"],
            "ruff_new_errors": node["ruff_new_errors"],
            "call_graph_fan_in": node["call_graph_fan_in"],
            "source_diff_lines": node["source_diff_lines"],
            "test_diff_lines": node["test_diff_lines"],
            "step_frac": round(min(1.0, int(node["step_idx"]) / float(MAX_STEP_BUDGET)), 4),
        }
        explanation = explain_decision(
            node_features,
            {
                "p_pass": node["p_pass"],
                "p_reg": node["p_reg"],
                "sigma": node["sigma"],
                "value": node["value_pre"],
            },
            node["gate_action"],
            sigma_fork=_DEFAULT_GATING.sigma_fork,
        )
        enriched_nodes.append(TreeNodePayload(**{**node, "explanation": explanation}))
    return TrajectoryTreePayload(**{**item, "nodes": enriched_nodes})


def create_app() -> FastAPI:
    app = FastAPI(
        title="Execution-Grounded Foresight Engine API",
        version=__version__,
        description="Live pure-Python PRM + AST call-graph evaluation API and exported SWE-agent artifacts.",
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
            version=__version__,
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
            trajectories=[_build_trajectory_payload(item) for item in items],
        )

    @app.get("/api/trajectories/{instance_id}", response_model=TrajectoryTreePayload)
    def get_trajectory(instance_id: str) -> TrajectoryTreePayload:
        data = _load_json_artifact("trajectories.json")
        if data is None:
            raise HTTPException(status_code=404, detail="No exported trajectory artifacts found.")
        for item in data.get("trajectories", []):
            if item.get("instance_id") == instance_id:
                return _build_trajectory_payload(item)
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
            "step_frac": round(min(1.0, ps.step_idx / float(MAX_STEP_BUDGET)), 4),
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
        broken_files = _broken_python_files(effective_updates, blast.ast_parse_ok)
        explanation = explain_decision(
            rec,
            {
                "p_pass": pred.p_pass,
                "p_reg": pred.p_reg,
                "sigma": pred.sigma,
                "value": pred.value,
            },
            gate.action,
            broken_files=broken_files,
            delta_veto=gcfg.delta_veto,
            sigma_fork=gcfg.sigma_fork,
        )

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
            explanation=explanation,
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
                "step_frac": round(min(1.0, idx / float(MAX_STEP_BUDGET)), 4),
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
        _validate_github_slug(owner, repo)
        diff_url = f"https://github.com/{owner}/{repo}/pull/{pr_num}.diff"
        http_req = urllib.request.Request(
            diff_url,
            headers={"User-Agent": "foresight-engine-web/0.2", "Accept": "text/plain"},
        )
        try:
            with _safe_github_urlopen(http_req, timeout=5.0) as resp:
                raw = resp.read(_MAX_PAYLOAD_BYTES + 1)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            _raise_github_fetch_error(
                exc,
                target_label=f"PR #{pr_num} in {owner}/{repo}",
                fallback_action="paste the unified diff directly into the editor",
            )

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
        _validate_github_slug(owner, repo)
        pr_num = int(m_pr.group(3)) if m_pr else None
        headers = {"User-Agent": "foresight-engine-web/0.3", "Accept": "application/vnd.github+json"}

        diff_text = ""
        priority_paths: list[str] = []
        if pr_num is not None:
            diff_url = f"https://github.com/{owner}/{repo}/pull/{pr_num}.diff"
            try:
                with _safe_github_urlopen(
                    urllib.request.Request(diff_url, headers={"User-Agent": "foresight-engine-web/0.3"}),
                    timeout=5.0,
                ) as resp:
                    diff_text = resp.read(200 * 1024).decode("utf-8", errors="ignore")
                dm = split_source_and_test_diff(diff_text)
                priority_paths = [p for p in (*dm.source_files, *dm.test_files) if p.endswith(".py")]
            except urllib.error.HTTPError as exc:
                if exc.code in {403, 404, 429}:
                    _raise_github_fetch_error(
                        exc,
                        target_label=f"PR #{pr_num} in {owner}/{repo}",
                        fallback_action="drag-and-drop or select your local Python project folder instead",
                    )
                diff_text = ""
            except (urllib.error.URLError, TimeoutError):
                diff_text = ""

        # Fetch repo file tree (recursive) via GitHub public REST API
        tree_url = f"https://api.github.com/repos/{owner}/{repo}/git/trees/HEAD?recursive=1"
        try:
            with _safe_github_urlopen(
                urllib.request.Request(tree_url, headers=headers), timeout=6.0
            ) as resp:
                tree_data = json.loads(resp.read(1024 * 1024).decode("utf-8", errors="ignore"))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            _raise_github_fetch_error(
                exc,
                target_label=f"repository {owner}/{repo}",
                fallback_action="drag-and-drop or select your local Python project folder instead",
            )

        all_py = [
            item["path"]
            for item in tree_data.get("tree", [])
            if item.get("type") == "blob"
            and str(item.get("path", "")).endswith(".py")
            and ".." not in str(item.get("path", ""))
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

        def _fetch_one_raw(rel_path: str) -> tuple[str, str | None]:
            encoded_path = urllib.parse.quote(rel_path, safe="/")
            raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/HEAD/{encoded_path}"
            try:
                with _safe_github_urlopen(
                    urllib.request.Request(raw_url, headers={"User-Agent": "foresight-engine-web/0.3"}),
                    timeout=3.0,
                ) as resp:
                    return rel_path, resp.read(45000).decode("utf-8", errors="ignore")
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
                return rel_path, None

        fetched_files: dict[str, str] = {}
        total_bytes = 0
        with ThreadPoolExecutor(max_workers=8) as pool:
            for rel, content in pool.map(_fetch_one_raw, ordered):
                if content is None:
                    continue
                bsize = len(content.encode("utf-8"))
                if total_bytes + bsize > 350 * 1024:
                    break
                fetched_files[rel] = content
                total_bytes += bsize

        if not fetched_files:
            raise HTTPException(
                status_code=422,
                detail="No readable Python files found in this GitHub repository. Upload a local folder instead.",
            )

        graph = ASTCallGraph.from_sources(fetched_files, repo=f"{owner}/{repo}")
        top_risky, total_qualified_edges = _compute_top_risky_symbols(graph, limit=5)
        sym_fan = [
            {"symbol": x["symbol"], "file": x["file"], "fan_in": x["caller_count"]}
            for x in top_risky
            if x["caller_count"] > 0
        ]

        return {
            "repo": f"{owner}/{repo}",
            "pr_number": pr_num,
            "files": fetched_files,
            "diff": diff_text,
            "total_files_indexed": len(fetched_files),
            "top_high_fan_in_symbols": sym_fan[:10],
            "top_risky_symbols": top_risky,
            "ast_summary": {
                "parsed_files": len(graph.files),
                "total_defined_symbols": sum(len(s.defined_symbols) for s in graph.files.values()),
                "cross_file_edges": total_qualified_edges,
            },
        }

    @app.post("/api/index-repo")
    def index_repo(req: IndexRepoRequest) -> dict[str, Any]:
        """Instant Blast-Radius X-Ray: index local Python files and rank top 5 riskiest symbols."""
        _validate_payload_limits(req.repo_files, {}, "", "")
        graph = ASTCallGraph.from_sources(req.repo_files)
        top_risky, total_edges = _compute_top_risky_symbols(graph, limit=5)
        return {
            "files_indexed": len(req.repo_files),
            "top_risky_symbols": top_risky,
            "ast_summary": {
                "parsed_files": len(graph.files),
                "total_defined_symbols": sum(len(s.defined_symbols) for s in graph.files.values()),
                "cross_file_edges": total_edges,
            },
        }

    def _evaluate_real_candidates(
        *,
        mode: str,
        issue_description: str,
        repo_files: dict[str, str],
        candidates: list[dict[str, Any]],
        gating: GatingInput,
        custom_next_steps: list[CustomNextStepInput] | None = None,
        provider: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Score 1-4 100% real unified-diff candidates through hunk applier + AST + PurePythonPRMEnsemble."""
        t0 = time.perf_counter()
        bundle = _get_prm_bundle()
        m_pre = bundle["pre"]

        base_graph = ASTCallGraph.from_sources(repo_files)
        gcfg = GatingConfig(
            delta_veto=gating.delta_veto,
            sigma_fork=gating.sigma_fork,
            c_fork=gating.c_fork,
        )

        # Base checkpoint s0 scored strictly with Pre-Commit M_pre (zero diffs applied)
        s0_rec = {
            "step_frac": 0.0,
            "tokens_rem_frac": 0.95,
            "prev_exit_code": 0,
            "prev_test_pass_rate": 0.5,
            "prev_tests_ran": 0,
            "prog_score": 0.0,
            "thrash_ratio_prev": 0.0,
            "source_diff_lines": 0,
            "test_diff_lines": 0,
            "ast_parse_ok": 1,
            "call_graph_fan_in": 0,
            "cyclomatic_delta": 0,
            "ruff_new_errors": 0,
            "unrelated_file_scatter": 0.0,
            "issue_symbol_cosine": 0.0,
        }
        s0_pred = m_pre.predict_one(s0_rec)
        s0_explanation = explain_decision(
            s0_rec,
            {
                "p_pass": s0_pred.p_pass,
                "p_reg": s0_pred.p_reg,
                "sigma": s0_pred.sigma,
                "value": s0_pred.value,
            },
            "BASE",
            delta_veto=gcfg.delta_veto,
            sigma_fork=gcfg.sigma_fork,
        )

        tree_nodes: list[dict[str, Any]] = [
            {
                "node_id": "s0",
                "branch_id": "root",
                "branch_label": "Base Checkpoint",
                "eval_stage": "Pre-Commit M_pre",
                "step_idx": 0,
                "parent_id": None,
                "action_summary": f"Indexed {len(repo_files)} .py files",
                "rationale": "Clean repository base state before any candidate diff is applied.",
                "gate_action": "BASE",
                "branch_type": "root",
                "p_pass": s0_pred.p_pass,
                "p_reg": s0_pred.p_reg,
                "q_hygiene": s0_pred.q_hygiene,
                "value_pre": s0_pred.value,
                "value_post": s0_pred.value,
                "advantage": 0.0,
                "sigma": s0_pred.sigma,
                "member_values": list(s0_pred.member_values),
                "v_retry": None,
                "backtracked_to": None,
                "call_graph_fan_in": 0,
                "cyclomatic_delta": 0,
                "source_diff_lines": 0,
                "test_diff_lines": 0,
                "unrelated_file_scatter": 0.0,
                "issue_symbol_cosine": 0.0,
                "ast_parse_ok": 1,
                "touched_symbols": [],
                "impacted_files": [],
                "modified_files": [],
                "caller_edges": [],
                "unified_diff": "",
                "reason": "Clean repository base state before edits.",
                "explanation": s0_explanation,
                "backtrack_summary": None,
            }
        ]
        tree_edges: list[dict[str, Any]] = []
        backtrack_summaries: list[str] = []
        branch_nodes: list[dict[str, Any]] = []
        branch_decisions: dict[str, str] = {}
        total_vetoes = 0
        total_forks = 0
        total_commits = 0

        for idx, cand in enumerate(candidates, start=1):
            branch_id = str(cand.get("id") or f"branch_{idx}")
            label = str(cand.get("label") or f"{idx}. Candidate Patch {idx}")
            rationale = str(cand.get("rationale") or "")
            cand_diff = str(cand.get("proposed_diff") or "")
            raw_updates: dict[str, str | None] = dict(cand.get("updated_files") or {})

            if not raw_updates and cand_diff.strip():
                raw_updates = _apply_unified_diff_to_files(repo_files, cand_diff)

            cand_graph = base_graph.clone()
            blast = cand_graph.update_files(raw_updates)
            diff_m = split_source_and_test_diff(cand_diff)

            src_lines = diff_m.source_diff_lines
            test_lines = diff_m.test_diff_lines
            if src_lines == 0 and test_lines == 0 and raw_updates:
                for rel, new_src in raw_updates.items():
                    old_src = repo_files.get(rel, "")
                    delta = abs(len((new_src or "").splitlines()) - len(old_src.splitlines())) + 2
                    if _is_test_path(rel):
                        test_lines += delta
                    else:
                        src_lines += delta

            modified_paths = {k.replace("\\", "/").lstrip("./") for k in raw_updates.keys()} | set(
                diff_m.source_files
            ) | set(diff_m.test_files)
            caller_edges = _extract_caller_edges(cand_graph, modified_paths, blast.touched_symbols)
            issue_cos = compute_issue_symbol_cosine(
                issue_description,
                cand_diff or "\n".join(v or "" for v in raw_updates.values()),
                blast.touched_symbols,
            )

            prog_score = 1.0 if modified_paths else 0.0
            if test_lines > 0:
                prog_score += 1.0

            pre_rec = {
                "step_frac": round(min(1.0, 1 / float(MAX_STEP_BUDGET)), 4),
                "tokens_rem_frac": 0.85,
                "prev_exit_code": 0,
                "prev_test_pass_rate": 0.5,
                "prev_tests_ran": 0,
                "prog_score": prog_score,
                "thrash_ratio_prev": 0.0,
                "source_diff_lines": src_lines,
                "test_diff_lines": test_lines,
                "ast_parse_ok": blast.ast_parse_ok,
                "call_graph_fan_in": blast.call_graph_fan_in,
                "cyclomatic_delta": blast.cyclomatic_delta,
                "ruff_new_errors": blast.syntax_error_count,
                "unrelated_file_scatter": diff_m.unrelated_file_scatter,
                "issue_symbol_cosine": issue_cos,
            }
            pre_pred = m_pre.predict_one(pre_rec)
            gate = evaluate_pre_commit_gate(
                v_pre=pre_pred.value,
                v_post_prev=s0_pred.value,
                sigma=pre_pred.sigma,
                budget_rem=gating.token_budget,
                cfg=gcfg,
            )

            if gate.action == "VETO":
                total_vetoes += 1
            elif gate.action == "FORK":
                total_forks += 1
            else:
                total_commits += 1

            bt_sum: str | None = None
            if gate.action == "VETO":
                bt_sum = format_backtrack_summary(
                    aborted_step=1,
                    target_step=0,
                    aborted_edit=f"{label} ({', '.join(sorted(modified_paths)[:3]) or 'diff'})",
                    failure_trace=(
                        "SyntaxError detected by ast.parse()"
                        if blast.ast_parse_ok == 0
                        else f"Pre-Commit M_pre value drop dV={gate.advantage:+.3f} (p_reg={pre_pred.p_reg:.1%})"
                    ),
                    blast_radius=blast.call_graph_fan_in,
                )
                backtrack_summaries.append(bt_sum)

            btype = (
                "cutoff_trap"
                if gate.action == "VETO"
                else ("blind_spot" if gate.action == "FORK" else "passing_path")
            )
            node_id = f"b{idx}_s1"
            action_summary = (
                f"Apply {label} → {', '.join(sorted(modified_paths)[:2])}"
                if modified_paths
                else f"Apply {label}"
            )
            cand_broken = _broken_python_files(raw_updates, blast.ast_parse_ok)
            cand_explanation = explain_decision(
                pre_rec,
                {
                    "p_pass": pre_pred.p_pass,
                    "p_reg": pre_pred.p_reg,
                    "sigma": pre_pred.sigma,
                    "value": pre_pred.value,
                },
                gate.action,
                broken_files=cand_broken,
                delta_veto=gcfg.delta_veto,
                sigma_fork=gcfg.sigma_fork,
            )
            node_out = {
                "node_id": node_id,
                "branch_id": branch_id,
                "branch_label": label,
                "eval_stage": "Pre-Commit M_pre",
                "step_idx": 1,
                "parent_id": "s0",
                "action_summary": action_summary,
                "rationale": rationale,
                "gate_action": gate.action,
                "branch_type": btype,
                "p_pass": pre_pred.p_pass,
                "p_reg": pre_pred.p_reg,
                "q_hygiene": pre_pred.q_hygiene,
                "value_pre": pre_pred.value,
                "value_post": pre_pred.value,
                "advantage": gate.advantage,
                "sigma": pre_pred.sigma,
                "member_values": list(pre_pred.member_values),
                "v_retry": None,
                "backtracked_to": "s0" if gate.action == "VETO" else None,
                "call_graph_fan_in": blast.call_graph_fan_in,
                "cyclomatic_delta": blast.cyclomatic_delta,
                "source_diff_lines": src_lines,
                "test_diff_lines": test_lines,
                "unrelated_file_scatter": diff_m.unrelated_file_scatter,
                "issue_symbol_cosine": issue_cos,
                "ast_parse_ok": blast.ast_parse_ok,
                "touched_symbols": list(blast.touched_symbols),
                "impacted_files": list(blast.impacted_files),
                "modified_files": sorted(modified_paths),
                "caller_edges": caller_edges,
                "unified_diff": cand_diff,
                "reason": f"[Pre-Commit M_pre] {gate.reason}",
                "explanation": cand_explanation,
                "backtrack_summary": bt_sum,
            }
            tree_nodes.append(node_out)
            branch_nodes.append(node_out)
            branch_decisions[branch_id] = gate.action
            tree_edges.append({"source": "s0", "target": node_id, "kind": btype})
            if gate.action == "VETO":
                tree_edges.append({"source": node_id, "target": "s0", "kind": "backtrack"})

        # Optional user-appended follow-up edits (each strictly real diff + AST + Pre-Commit M_pre)
        for idx_c, custom in enumerate(custom_next_steps or [], start=1):
            c_upd = dict(custom.updated_files) or _apply_unified_diff_to_files(
                repo_files, custom.proposed_diff
            )
            c_graph = base_graph.clone()
            c_blast = c_graph.update_files(c_upd)
            c_dm = split_source_and_test_diff(custom.proposed_diff)
            parent_node = next((n for n in tree_nodes if n["node_id"] == custom.parent_node_id), tree_nodes[0])
            c_mod = {k.replace("\\", "/").lstrip("./") for k in c_upd.keys()} | set(c_dm.source_files)
            c_edges = _extract_caller_edges(c_graph, c_mod, c_blast.touched_symbols)
            c_cos = compute_issue_symbol_cosine(
                issue_description, custom.proposed_diff, c_blast.touched_symbols
            )
            c_rec = {
                "step_frac": round(
                    min(1.0, (int(parent_node["step_idx"]) + 1) / float(MAX_STEP_BUDGET)), 4
                ),
                "tokens_rem_frac": max(0.15, 0.9 - (int(parent_node["step_idx"]) + 1) * 0.15),
                "prev_exit_code": 0,
                "prev_test_pass_rate": 0.5,
                "prev_tests_ran": 0,
                "prog_score": 1.0 if c_mod else 0.0,
                "thrash_ratio_prev": 0.0,
                "source_diff_lines": c_dm.source_diff_lines,
                "test_diff_lines": c_dm.test_diff_lines,
                "ast_parse_ok": c_blast.ast_parse_ok,
                "call_graph_fan_in": c_blast.call_graph_fan_in,
                "cyclomatic_delta": c_blast.cyclomatic_delta,
                "ruff_new_errors": c_blast.syntax_error_count,
                "unrelated_file_scatter": c_dm.unrelated_file_scatter,
                "issue_symbol_cosine": c_cos,
            }
            c_pred = m_pre.predict_one(c_rec)
            c_gate = evaluate_pre_commit_gate(
                v_pre=c_pred.value,
                v_post_prev=float(parent_node["value_pre"]),
                sigma=c_pred.sigma,
                budget_rem=gating.token_budget,
                cfg=gcfg,
            )
            if c_gate.action == "VETO":
                total_vetoes += 1
            elif c_gate.action == "FORK":
                total_forks += 1
            else:
                total_commits += 1
            c_btype = (
                "cutoff_trap"
                if c_gate.action == "VETO"
                else ("blind_spot" if c_gate.action == "FORK" else "passing_path")
            )
            c_id = f"custom_{idx_c}"
            c_broken = _broken_python_files(c_upd, c_blast.ast_parse_ok)
            c_explanation = explain_decision(
                c_rec,
                {
                    "p_pass": c_pred.p_pass,
                    "p_reg": c_pred.p_reg,
                    "sigma": c_pred.sigma,
                    "value": c_pred.value,
                },
                c_gate.action,
                broken_files=c_broken,
                delta_veto=gcfg.delta_veto,
                sigma_fork=gcfg.sigma_fork,
            )
            tree_nodes.append(
                {
                    "node_id": c_id,
                    "branch_id": parent_node["branch_id"],
                    "branch_label": "Follow-Up Diff",
                    "eval_stage": "Pre-Commit M_pre",
                    "step_idx": int(parent_node["step_idx"]) + 1,
                    "parent_id": parent_node["node_id"],
                    "action_summary": custom.action_summary,
                    "rationale": "User-appended real follow-up unified diff.",
                    "gate_action": c_gate.action,
                    "branch_type": c_btype,
                    "p_pass": c_pred.p_pass,
                    "p_reg": c_pred.p_reg,
                    "q_hygiene": c_pred.q_hygiene,
                    "value_pre": c_pred.value,
                    "value_post": c_pred.value,
                    "advantage": c_gate.advantage,
                    "sigma": c_pred.sigma,
                    "member_values": list(c_pred.member_values),
                    "v_retry": None,
                    "backtracked_to": parent_node["node_id"] if c_gate.action == "VETO" else None,
                    "call_graph_fan_in": c_blast.call_graph_fan_in,
                    "cyclomatic_delta": c_blast.cyclomatic_delta,
                    "source_diff_lines": c_dm.source_diff_lines,
                    "test_diff_lines": c_dm.test_diff_lines,
                    "unrelated_file_scatter": c_dm.unrelated_file_scatter,
                    "issue_symbol_cosine": c_cos,
                    "ast_parse_ok": c_blast.ast_parse_ok,
                    "touched_symbols": list(c_blast.touched_symbols),
                    "impacted_files": list(c_blast.impacted_files),
                    "modified_files": sorted(c_mod),
                    "caller_edges": c_edges,
                    "unified_diff": custom.proposed_diff,
                    "reason": f"[Pre-Commit M_pre] {c_gate.reason}",
                    "explanation": c_explanation,
                    "backtrack_summary": None,
                }
            )
            tree_edges.append({"source": parent_node["node_id"], "target": c_id, "kind": c_btype})

        # Select highest-value non-vetoed branch (or highest value overall if all vetoed)
        non_vetoed = [b for b in branch_nodes if b["gate_action"] != "VETO"]
        pool_best = non_vetoed or branch_nodes
        best_node = max(pool_best, key=lambda b: float(b["value_pre"])) if pool_best else tree_nodes[0]
        primary = branch_nodes[0] if branch_nodes else tree_nodes[0]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "mode": mode,
            "provider": provider,
            "model": model,
            "model_source": "pure_python_loro_ensemble",
            "eval_stage": "Pre-Commit M_pre",
            "elapsed_ms": elapsed_ms,
            "ast_parse_ok": primary["ast_parse_ok"],
            "call_graph_fan_in": primary["call_graph_fan_in"],
            "touched_symbols": primary["touched_symbols"],
            "impacted_files": primary["impacted_files"],
            "modified_files": primary["modified_files"],
            "caller_edges": primary["caller_edges"],
            "verdict": {
                "decision": primary["gate_action"],
                "explanation": primary["explanation"],
            },
            "branches": branch_nodes,
            "tree_nodes": tree_nodes,
            "tree_edges": tree_edges,
            "summary": {
                "recommended_branch": best_node["branch_label"],
                "recommended_node_id": best_node["node_id"],
                "branch_count": len(branch_nodes),
                "branch1_decision": branch_nodes[0]["gate_action"] if len(branch_nodes) >= 1 else "BASE",
                "branch2_decision": branch_nodes[1]["gate_action"] if len(branch_nodes) >= 2 else "—",
                "branch3_decision": branch_nodes[2]["gate_action"] if len(branch_nodes) >= 3 else "—",
                "branch_decisions": branch_decisions,
                "commits": total_commits,
                "vetoes": total_vetoes,
                "forks": total_forks,
                "backtracks": total_vetoes,
                "ast_callers_impacted": primary["call_graph_fan_in"],
                "files_indexed": len(repo_files),
            },
            "backtrack_summaries": backtrack_summaries,
        }

    @app.post("/api/branch-foresight")
    def branch_foresight(req: BranchForesightRequest) -> dict[str, Any]:
        """Mode A: 100% real candidate-diff comparison & hunk-ablation engine (zero fake branches)."""
        all_diffs = req.proposed_diff + "\n".join(c.proposed_diff for c in req.candidates)
        all_updates: dict[str, str | None] = {}
        for c in req.candidates:
            all_updates.update(c.updated_files)
        if req.target_file and req.edited_code:
            all_updates[req.target_file.replace("\\", "/").lstrip("./")] = req.edited_code
        _validate_payload_limits(req.repo_files, all_updates, all_diffs, req.issue_description)

        real_candidates: list[dict[str, Any]] = []
        if req.candidates:
            for idx, c in enumerate(req.candidates, start=1):
                if not c.proposed_diff.strip() and not c.updated_files:
                    continue
                real_candidates.append(
                    {
                        "id": c.id.strip() or f"branch_{idx}",
                        "label": c.label.strip() or f"{idx}. Candidate Patch {idx}",
                        "rationale": "User-supplied candidate patch for side-by-side Pre-Commit evaluation.",
                        "proposed_diff": c.proposed_diff,
                        "updated_files": dict(c.updated_files),
                    }
                )
        else:
            real_candidates = _build_real_ablation_candidates(
                repo_files=req.repo_files,
                proposed_diff=req.proposed_diff,
                target_file=req.target_file,
                edited_code=req.edited_code,
            )

        if not real_candidates:
            raise HTTPException(
                status_code=422,
                detail="Provide at least one unified diff or candidate patch to evaluate.",
            )

        return _evaluate_real_candidates(
            mode="real_candidate_ablation" if not req.candidates else "real_candidate_comparison",
            issue_description=req.issue_description,
            repo_files=req.repo_files,
            candidates=real_candidates,
            gating=req.gating,
            custom_next_steps=req.custom_next_steps,
        )

    @app.post("/api/generate-branches")
    def generate_branches(req: GenerateBranchesRequest) -> dict[str, Any]:
        """Mode B: Optional BYOK Live LLM Branching & Pre-Commit PRM Pruning (stdlib urllib only)."""
        if any(ord(c) < 32 or ord(c) == 127 for c in req.api_key):
            raise HTTPException(
                status_code=422,
                detail="Invalid API key format: control characters are not allowed.",
            )
        _validate_payload_limits(req.repo_files, {}, "", req.issue_description)
        if not req.repo_files:
            raise HTTPException(
                status_code=422,
                detail="Load at least one Python file in the workspace before generating LLM branches.",
            )
        chosen_model = (req.model or "").strip() or _BYOK_DEFAULT_MODELS[req.provider]
        # Key is used strictly in-memory for this single outbound request; never logged, cached, or returned.
        llm_candidates = _call_byok_llm(
            provider=req.provider,
            api_key=req.api_key,
            model=chosen_model,
            issue_description=req.issue_description,
            repo_files=req.repo_files,
        )
        return _evaluate_real_candidates(
            mode="byok_live_llm",
            issue_description=req.issue_description,
            repo_files=req.repo_files,
            candidates=llm_candidates,
            gating=req.gating,
            provider=req.provider,
            model=chosen_model,
        )

    return app


app = create_app()
