"""Static diff analysis, source/test separation, ruff diagnostics, and CPU embeddings."""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from foresight.ast_graph import BlastRadiusResult

_TEST_PATH_RE = re.compile(
    r"(^|/)(tests?|testing)/|(^|/)test_[^/]+\.py$|_test\.py$|conftest\.py$",
    re.IGNORECASE,
)
_DIFF_FILE_RE = re.compile(r"^(?:diff --git a/(.+?) b/(.+)|(?:\+\+\+) b/(.+))$")
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")

# Fixed inference-known budgets (prevents future trajectory-length leakage in step_frac / tokens_rem_frac)
MAX_STEP_BUDGET = 30
MAX_TOKEN_BUDGET = 40000.0


def estimate_step_tokens(
    thought: str,
    action: str,
    observation: str,
    logged_tokens: float | int | None = None,
) -> float:
    """Return exact logged step tokens when present, else causal text-length estimate (>= 200)."""
    if logged_tokens is not None:
        try:
            val = float(logged_tokens)
            if val > 0:
                return round(val, 1)
        except (TypeError, ValueError):
            pass
    chars = len(thought) + len(action) + len(observation)
    return float(max(200, chars // 4))


def compute_gold_patch_hygiene(
    model_patch: str,
    gold_patch: str,
    *,
    resolved: bool,
    had_regression: bool,
    final_thrash: float,
) -> tuple[float, str]:
    """Compute non-circular training-only y_hygiene from human gold_patch proximity or episode outcome.

    Never uses M_pre input features as a closed-form formula.
    Returns ``(y_hygiene, source_tag)``.
    """
    if gold_patch.strip():
        agent_m = split_source_and_test_diff(model_patch)
        gold_m = split_source_and_test_diff(gold_patch)
        a_files = set(agent_m.source_files)
        g_files = set(gold_m.source_files)
        union = a_files | g_files
        jaccard = (len(a_files & g_files) / float(len(union))) if union else 0.0
        bloat_ratio = agent_m.source_diff_lines / float(max(1, gold_m.source_diff_lines))
        bloat_score = 1.0 if bloat_ratio <= 1.5 else max(0.0, 1.0 - 0.2 * (bloat_ratio - 1.5))
        score = round(max(0.0, min(1.0, 0.65 * jaccard + 0.35 * bloat_score)), 4)
        return score, "gold_patch_jaccard"

    # Transparent held-out post-execution episode quality fallback when no gold_patch exists
    base = 0.85 if resolved else 0.25
    reg_pen = 0.25 if had_regression else 0.0
    thrash_pen = min(0.25, 0.25 * max(0.0, min(1.0, float(final_thrash))))
    score = round(max(0.05, min(1.0, base - reg_pen - thrash_pen)), 4)
    return score, "post_exec_outcome"


@dataclass(frozen=True)
class DiffSplitMetrics:
    """Strictly separated source vs. test diff metrics."""

    source_diff_lines: int
    test_diff_lines: int
    source_files: tuple[str, ...]
    test_files: tuple[str, ...]
    unrelated_file_scatter: float


def is_test_file(rel_path: str) -> bool:
    """Return True if ``rel_path`` is a test file (never penalized as source bloat)."""
    normalized = rel_path.replace("\\", "/").lstrip("./")
    return bool(_TEST_PATH_RE.search(normalized))


def split_source_and_test_diff(unified_diff: str) -> DiffSplitMetrics:
    """Parse a unified diff into strictly separated source vs. test line counts and scatter."""
    source_lines = 0
    test_lines = 0
    source_files: set[str] = set()
    test_files: set[str] = set()
    current_file: str | None = None

    for line in unified_diff.splitlines():
        m = _DIFF_FILE_RE.match(line)
        if m:
            candidate = m.group(2) or m.group(3)
            if candidate and candidate != "/dev/null":
                current_file = candidate.replace("\\", "/").lstrip("./")
                if is_test_file(current_file):
                    test_files.add(current_file)
                else:
                    source_files.add(current_file)
            continue

        if current_file is None:
            continue
        if line.startswith(("+++", "---", "@@")):
            continue
        if line.startswith(("+", "-")):
            if is_test_file(current_file):
                test_lines += 1
            else:
                source_lines += 1

    # Unrelated file scatter: number of distinct top-level/parent packages touched in source edits
    parent_dirs = {
        str(Path(f).parent).replace("\\", "/") for f in source_files if f
    }
    if len(source_files) <= 1:
        scatter = 0.0
    else:
        scatter = round(float(len(parent_dirs) - 1) + 0.25 * max(0, len(source_files) - 2), 4)

    return DiffSplitMetrics(
        source_diff_lines=source_lines,
        test_diff_lines=test_lines,
        source_files=tuple(sorted(source_files)),
        test_files=tuple(sorted(test_files)),
        unrelated_file_scatter=scatter,
    )


def compute_thrash_ratio(
    history_file_sets: Sequence[Iterable[str]],
    current_files: Iterable[str],
    window: int = 4,
) -> float:
    """Measure repeated re-editing of the same files across recent steps (0.0 to 1.0)."""
    cur = {f.replace("\\", "/").lstrip("./") for f in current_files if f}
    if not cur or not history_file_sets:
        return 0.0
    recent = history_file_sets[-window:]
    hits = 0
    for past in recent:
        past_set = {f.replace("\\", "/").lstrip("./") for f in past if f}
        if cur & past_set:
            hits += 1
    return round(hits / float(len(recent)), 4)


def compute_issue_symbol_cosine(
    issue_text: str,
    diff_text: str,
    touched_symbols: Sequence[str] = (),
) -> float:
    """Compute lexical cosine similarity between issue description and edited symbols/diff."""
    issue_tokens = [t.lower() for t in _TOKEN_RE.findall(issue_text)]
    edit_tokens = [t.lower() for t in _TOKEN_RE.findall(diff_text)]
    edit_tokens.extend(s.lower() for s in touched_symbols)
    if not issue_tokens or not edit_tokens:
        return 0.0

    c1: dict[str, int] = {}
    for tok in issue_tokens:
        c1[tok] = c1.get(tok, 0) + 1
    c2: dict[str, int] = {}
    for tok in edit_tokens:
        c2[tok] = c2.get(tok, 0) + 1

    dot = sum(v * c2.get(k, 0) for k, v in c1.items())
    if dot == 0:
        return 0.0
    norm1 = math.sqrt(sum(v * v for v in c1.values()))
    norm2 = math.sqrt(sum(v * v for v in c2.values()))
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0
    return round(dot / (norm1 * norm2), 4)


def compute_traceback_repeat_sim(prev_stderr: str, post_stderr: str) -> float:
    """Cosine similarity between previous and current stderr tracebacks (detects loops)."""
    return compute_issue_symbol_cosine(prev_stderr, post_stderr)


def hash_text_embedding(text: str, dim: int = 16) -> list[float]:
    """Deterministic lightweight CPU feature-hashing embedding (L2-normalized).

    Used on local CPU pipelines; Colab Pro replaces these with dense frozen
    code embeddings (e.g. BAAI/bge-small-en-v1.5 or Qwen-Coder).
    """
    vec = [0.0] * dim
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return vec
    for tok in tokens[:512]:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0.0:
        vec = [round(v / norm, 5) for v in vec]
    return vec


def run_ruff_error_count(file_paths: Sequence[Path], cwd: Path | None = None) -> int:
    """Run ``ruff check`` on the modified Python files and return total diagnostic count."""
    py_files = [str(p) for p in file_paths if p.suffix == ".py" and p.exists()]
    if not py_files:
        return 0
    try:
        proc = subprocess.run(
            ["ruff", "check", "--output-format=json", "--no-fix", *py_files],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if not proc.stdout.strip():
            return 0
        diagnostics = json.loads(proc.stdout)
        return len(diagnostics) if isinstance(diagnostics, list) else 0
    except (FileNotFoundError, subprocess.TimeoutExpired, json.JSONDecodeError, OSError):
        return 0


def build_step_feature_record(
    *,
    instance_id: str,
    repo: str,
    base_commit: str,
    rollout_id: str,
    step_idx: int,
    total_steps: int,
    tokens_rem_frac: float,
    prev_exit_code: int,
    prev_test_pass_rate: float,
    prev_tests_ran: int = 0,
    prev_stderr: str,
    prog_score: float,
    thrash_ratio_prev: float,
    unified_diff: str,
    issue_text: str,
    blast: BlastRadiusResult,
    ruff_new_errors: int,
    post_exit_code: int,
    delta_tests_passed: int,
    delta_tests_failed: int,
    post_stderr: str,
    resolved: bool,
    y_reg: int,
    y_hygiene: float,
    y_rem_tokens: float,
    y_delta_tests_next: float = 0.0,
    y_delta_thrash_next: float = 0.0,
    action_summary: str = "",
    step_tokens: float = 0.0,
    emb_dim: int = 16,
) -> dict[str, object]:
    """Assemble a complete, schema-compliant step feature dictionary (zero future-length leakage)."""
    diff_metrics = split_source_and_test_diff(unified_diff)
    # Fixed inference-known MAX_STEP_BUDGET (NEVER divide by future total_steps!)
    step_frac = round(min(1.0, step_idx / float(MAX_STEP_BUDGET)), 4)
    issue_cos = compute_issue_symbol_cosine(issue_text, unified_diff, blast.touched_symbols)
    tb_repeat = compute_traceback_repeat_sim(prev_stderr, post_stderr)

    # Label unverified failure: unresolved rollout OR regression/bloat/broken syntax
    y_pass = 1 if resolved else 0
    y_unverified_failure = 1 if (not resolved or y_reg == 1 or blast.ast_parse_ok == 0) else 0

    all_files = sorted(set(diff_metrics.source_files) | set(diff_metrics.test_files))

    return {
        # Metadata
        "instance_id": instance_id,
        "repo": repo,
        "base_commit": base_commit,
        "rollout_id": rollout_id,
        "step_idx": int(step_idx),
        "total_steps": int(total_steps),
        "step_tokens": round(float(step_tokens), 1),
        "resolved": bool(resolved),
        "action_summary": action_summary[:240],
        "diff_excerpt": unified_diff[:800],
        "prev_stderr_text": prev_stderr[:600],
        "post_stderr_text": post_stderr[:600],
        "files_touched": ",".join(all_files),
        # PRE_COMMIT_SCALAR_COLS
        "step_frac": step_frac,
        "tokens_rem_frac": round(max(0.0, min(1.0, float(tokens_rem_frac))), 4),
        "prev_exit_code": int(prev_exit_code),
        "prev_test_pass_rate": round(max(0.0, min(1.0, float(prev_test_pass_rate))), 4),
        "prev_tests_ran": 1 if int(prev_tests_ran) else 0,
        "prog_score": round(max(0.0, min(3.0, float(prog_score))), 4),
        "thrash_ratio_prev": round(max(0.0, min(1.0, float(thrash_ratio_prev))), 4),
        "source_diff_lines": int(diff_metrics.source_diff_lines),
        "test_diff_lines": int(diff_metrics.test_diff_lines),
        "ast_parse_ok": int(blast.ast_parse_ok),
        "call_graph_fan_in": int(blast.call_graph_fan_in),
        "cyclomatic_delta": int(blast.cyclomatic_delta),
        "ruff_new_errors": int(ruff_new_errors),
        "unrelated_file_scatter": float(diff_metrics.unrelated_file_scatter),
        "issue_symbol_cosine": float(issue_cos),
        # PRE_COMMIT_EMB_COLS
        "prev_stderr_emb": hash_text_embedding(prev_stderr, dim=emb_dim),
        "diff_emb": hash_text_embedding(unified_diff, dim=emb_dim),
        # POST_ONLY_SCALAR_COLS
        "post_exit_code": int(post_exit_code),
        "delta_tests_passed": int(delta_tests_passed),
        "delta_tests_failed": int(delta_tests_failed),
        "traceback_repeat_sim": float(tb_repeat),
        # POST_ONLY_EMB_COLS
        "post_stderr_emb": hash_text_embedding(post_stderr, dim=emb_dim),
        # TARGET_COLS
        "y_pass": int(y_pass),
        "y_reg": int(y_reg),
        "y_hygiene": round(max(0.0, min(1.0, float(y_hygiene))), 4),
        "y_rem_tokens": float(max(0.0, y_rem_tokens)),
        "y_delta_tests_next": float(y_delta_tests_next),
        "y_delta_thrash_next": float(y_delta_thrash_next),
        "y_unverified_failure": int(y_unverified_failure),
    }
