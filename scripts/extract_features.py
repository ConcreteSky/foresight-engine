"""Extract Pre-Commit & Post-Execution features with cached repo-wide AST call-graph & ruff.

v1.1 Fixes:
- Supports ``--mirrors-dir`` for bare-mirror git cloning/caching per repo, checking out
  ``base_commit`` once per issue into a scratch worktree, building & caching the full-repo
  ``ASTCallGraph``, and incrementally updating only the modified files per step.
- Zero future-patch leakage: NEVER initializes step 0 from the final ``model_patch``.
- Stops wrapping raw bash commands (e.g. ``str_replace_editor ...``) as fake Python ``+`` diffs;
  only parses actual Python code blocks / unified diffs, and calls real ``run_ruff_error_count()``.
- Multi-runner test telemetry parser supporting ``pytest``, ``unittest``, ``nose2``, and
  ``exit_code == 0`` test invocations, plus explicit ``prev_tests_ran`` (0/1) flag.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from foresight.ast_graph import ASTCallGraph, BlastRadiusResult  # noqa: E402
from foresight.features import (  # noqa: E402
    MAX_TOKEN_BUDGET,
    build_step_feature_record,
    compute_gold_patch_hygiene,
    compute_thrash_ratio,
    estimate_step_tokens,
    run_ruff_error_count,
    split_source_and_test_diff,
)
from foresight.store import TrajectoryStore  # noqa: E402
from foresight.tree_search import compute_progress_score  # noqa: E402

_PY_FILE_RE = re.compile(r"([A-Za-z0-9_./-]+\.py)")
_OPEN_CMD_RE = re.compile(r"\b(?:open|goto|view)\s+([A-Za-z0-9_./-]+\.py)", re.IGNORECASE)
_EDIT_CMD_RE = re.compile(r"edit\s+(\d+):(\d+)\s*\n(.*?)(?:\nend_of_edit|\Z)", re.DOTALL | re.IGNORECASE)
_STR_REPLACE_RE = re.compile(
    r"(?:str_replace_editor|str_replace|insert)\b.*?(?:--path|path=|\s)([A-Za-z0-9_./-]+\.py)",
    re.IGNORECASE,
)
_HEREDOC_PY_RE = re.compile(
    r"cat\s+<<\s*['\"]?(\w+)['\"]?\s*>\s*([A-Za-z0-9_./-]+\.py)\s*\n(.*?)\n\1",
    re.DOTALL,
)
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_FILE_VIEWER_RE = re.compile(r"^\s*\[File:", re.MULTILINE)
_EXIT_CODE_RE = re.compile(r"exit(?:ed with| code| status)[:\s]+(\d+)", re.IGNORECASE)
_PYTEST_PASS_RE = re.compile(r"(\d+)\s+passed", re.IGNORECASE)
_PYTEST_FAIL_RE = re.compile(r"(\d+)\s+(?:failed|error|errors)", re.IGNORECASE)
_REFRAME_RE = re.compile(
    r"Ran\s+(\d+)/(\d+)\s+test\s+case\(s\)\s+from\s+\d+\s+check\(s\)\s*"
    r"\((\d+)\s+failure\(s\)(?:,\s*(\d+)\s+skipped)?(?:,\s*(\d+)\s+aborted)?\)",
    re.IGNORECASE,
)
_UNITTEST_RAN_RE = re.compile(r"Ran\s+(\d+)\s+tests?\s+in", re.IGNORECASE)
_UNITTEST_FAIL_RE = re.compile(r"failures=(\d+)", re.IGNORECASE)
_UNITTEST_ERR_RE = re.compile(r"errors=(\d+)", re.IGNORECASE)
_TEST_CMD_RE = re.compile(r"\b(pytest|py\.test|unittest|nose2|nosetests|tox|manage\.py\s+test)\b", re.IGNORECASE)
_PY_TEST_SCRIPT_RE = re.compile(
    r"\bpython[23]?(?:\.\d+)?\s+(?:-m\s+\S*test\S*|\S*(?:test|repro)\S*\.py)\b",
    re.IGNORECASE,
)
_EXPLICIT_PASS_RE = re.compile(r"\b(?:all\s+)?tests?\s+passed\b", re.IGNORECASE)
_PYTEST_E_ASSERT_RE = re.compile(r"^E\s+AssertionError\b", re.MULTILINE)
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\n(.*?)```", re.DOTALL)


def _extract_code_from_diff(unified_diff: str) -> dict[str, str]:
    """Extract added/context Python lines per file from a real unified diff."""
    per_file: dict[str, list[str]] = {}
    current: str | None = None
    for line in unified_diff.splitlines():
        if line.startswith("+++ b/"):
            cand = line[6:].strip()
            current = cand if cand.endswith(".py") else None
            if current and current not in per_file:
                per_file[current] = []
            continue
        if current is None or line.startswith(("@@", "---", "+++")):
            continue
        if line.startswith("+"):
            per_file[current].append(line[1:])
        elif not line.startswith("-"):
            per_file[current].append(line[1:] if line.startswith(" ") else line)
    return {k: "\n".join(v) for k, v in per_file.items() if v}


def _extract_step_python_edits(
    action: str,
    current_open_file: str | None = None,
) -> tuple[str, dict[str, str]]:
    """Extract real Python edits from unified diffs, SWE-agent edit/str_replace, heredocs, or code blocks."""
    if "diff --git " in action and "+++ b/" in action:
        return action, _extract_code_from_diff(action)

    # 1. Heredoc file write: cat << 'EOF' > path/to/file.py
    m_here = _HEREDOC_PY_RE.search(action)
    if m_here:
        target = m_here.group(2).replace("\\", "/").lstrip("./")
        code = m_here.group(3).strip()
        if code:
            diff_lines = [f"diff --git a/{target} b/{target}", f"+++ b/{target}"]
            diff_lines.extend("+" + ln for ln in code.splitlines()[:80])
            return "\n".join(diff_lines), {target: code}

    # 2. Classic SWE-agent `edit <start>:<end>\n<code>\nend_of_edit` targeting open .py file
    m_edit = _EDIT_CMD_RE.search(action)
    if m_edit:
        mentioned = _PY_FILE_RE.findall(action)
        target = (mentioned[0] if mentioned else (current_open_file or "")).replace("\\", "/").lstrip("./")
        code = m_edit.group(3).strip()
        if target.endswith(".py") and code:
            diff_lines = [f"diff --git a/{target} b/{target}", f"+++ b/{target}"]
            diff_lines.extend("+" + ln for ln in code.splitlines()[:80])
            return "\n".join(diff_lines), {target: code}

    # 3. str_replace_editor / str_replace / insert with new_str / file_text
    m_sr = _STR_REPLACE_RE.search(action)
    if m_sr:
        target = m_sr.group(1).replace("\\", "/").lstrip("./")
        # Extract code after new_str / file_text or fenced block
        blocks = _CODE_BLOCK_RE.findall(action)
        if blocks:
            code = blocks[-1].strip()
        else:
            m_new = re.search(r"(?:new_str|file_text)\s*[=:]\s*['\"]{1,3}(.*?)['\"]{1,3}", action, re.DOTALL)
            code = m_new.group(1).strip() if m_new else ""
        if code:
            diff_lines = [f"diff --git a/{target} b/{target}", f"+++ b/{target}"]
            diff_lines.extend("+" + ln for ln in code.splitlines()[:80])
            return "\n".join(diff_lines), {target: code}

    # 4. Explicit fenced Python code blocks targeting a mentioned .py file
    mentioned = _PY_FILE_RE.findall(action)
    blocks = _CODE_BLOCK_RE.findall(action)
    if mentioned and blocks:
        target = mentioned[0].replace("\\", "/").lstrip("./")
        code = blocks[-1].strip()
        if code and any(kw in code for kw in ("def ", "class ", "import ", "return ", "=")):
            diff_lines = [f"diff --git a/{target} b/{target}", f"+++ b/{target}"]
            diff_lines.extend("+" + ln for ln in code.splitlines()[:80])
            return "\n".join(diff_lines), {target: code}

    return "", {}


def _parse_obs_telemetry(action: str, obs: str) -> tuple[int, int, int, str, int]:
    """Multi-runner test telemetry parser (pytest, ReFrame, unittest, nose2/nosetests, and python test scripts).

    Returns ``(exit_code, passed, failed, stderr_text, tests_ran)``.
    """
    clean_obs = _ANSI_ESCAPE_RE.sub("", obs)
    is_file_viewer = bool(_FILE_VIEWER_RE.search(clean_obs))

    exit_code = 0
    m_exit = _EXIT_CODE_RE.search(clean_obs)
    if m_exit:
        exit_code = int(m_exit.group(1))
    elif (
        "Traceback (most recent call last)" in clean_obs
        or "SyntaxError" in clean_obs
        or "FAILED" in clean_obs
    ):
        exit_code = 1

    tests_ran = 0
    passed = 0
    failed = 0

    if not is_file_viewer:
        # 1. ReFrame style: "[ PASSED ] Ran 2/2 test case(s) from 2 check(s) (0 failure(s), 0 skipped, 0 aborted)"
        m_rf = _REFRAME_RE.search(clean_obs)
        if m_rf:
            tests_ran = 1
            ran_cnt = int(m_rf.group(1))
            failures = int(m_rf.group(3))
            aborted = int(m_rf.group(5) or 0)
            failed = failures + aborted
            passed = max(0, ran_cnt - failed)
        else:
            # 2. pytest / nose2 style: "N passed", "N failed" / "N errors"
            m_pass = _PYTEST_PASS_RE.search(clean_obs)
            m_fail = _PYTEST_FAIL_RE.search(clean_obs)
            if m_pass or m_fail:
                tests_ran = 1
                passed = int(m_pass.group(1)) if m_pass else 0
                failed = int(m_fail.group(1)) if m_fail else 0
            else:
                # 3. unittest / nosetests style: "Ran N tests in ..." + "OK" or "FAILED (failures=X, errors=Y)"
                m_ran = _UNITTEST_RAN_RE.search(clean_obs)
                if m_ran:
                    tests_ran = 1
                    total = int(m_ran.group(1))
                    if re.search(r"\bOK\b", clean_obs) and "FAILED" not in clean_obs:
                        passed = total
                        failed = 0
                    else:
                        f_cnt = int(m_f.group(1)) if (m_f := _UNITTEST_FAIL_RE.search(clean_obs)) else 0
                        e_cnt = int(m_e.group(1)) if (m_e := _UNITTEST_ERR_RE.search(clean_obs)) else 0
                        failed = max(1, f_cnt + e_cnt) if "FAILED" in clean_obs else (f_cnt + e_cnt)
                        passed = max(0, total - failed)
                elif _PYTEST_E_ASSERT_RE.search(clean_obs) or (
                    "AssertionError" in clean_obs
                    and (_PY_TEST_SCRIPT_RE.search(action) or _TEST_CMD_RE.search(action))
                ):
                    # 4. Standalone python test/repro AssertionError or truncated pytest E AssertionError
                    tests_ran = 1
                    passed = 0
                    failed = 1
                    if exit_code == 0:
                        exit_code = 1
                elif _EXPLICIT_PASS_RE.search(clean_obs) and (
                    exit_code == 0 or "Script completed successfully" in clean_obs
                ):
                    # 5. Standalone python test/repro explicit pass output
                    tests_ran = 1
                    passed = 1
                    failed = 0
                elif _TEST_CMD_RE.search(action):
                    # 6. Explicit test command executed without standard summary line
                    tests_ran = 1
                    if exit_code == 0 and "FAIL" not in clean_obs and "Error" not in clean_obs:
                        passed = 1
                        failed = 0
                    else:
                        passed = 0
                        failed = 1

    stderr_text = obs if (exit_code != 0 or failed > 0) else ""
    return exit_code, passed, failed, stderr_text, tests_ran


def _load_or_build_repo_graph(
    *,
    repo: str,
    base_commit: str,
    mirrors_dir: Path | None,
    cache_dir: Path,
    clone_missing: bool,
    mem_cache: dict[tuple[str, str], ASTCallGraph],
) -> ASTCallGraph:
    """Build or load cached full-repo ASTCallGraph at base_commit (zero future-patch leakage)."""
    key = (repo, base_commit)
    if key in mem_cache:
        return mem_cache[key].clone()

    # Check disk cache first even if mirrors_dir is not provided
    safe_repo = re.sub(r"[^A-Za-z0-9._-]+", "_", repo)
    safe_commit = re.sub(r"[^A-Za-z0-9._-]+", "_", base_commit)[:16]
    disk_cache = cache_dir / f"{safe_repo}__{safe_commit}.json"
    if disk_cache.exists():
        g = ASTCallGraph.load_cache(disk_cache)
        mem_cache[key] = g
        return g.clone()

    if mirrors_dir is not None and "/" in repo:
        mirror_path = mirrors_dir / f"{safe_repo}.git"
        if not mirror_path.exists() and clone_missing:
            mirrors_dir.mkdir(parents=True, exist_ok=True)
            # Blobless bare clone supports true historical base_commit checkouts without full blob download
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--bare",
                    "--filter=blob:none",
                    f"https://github.com/{repo}.git",
                    str(mirror_path),
                ],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        if mirror_path.exists():
            wt_tmp = Path(tempfile.mkdtemp(prefix="foresight_base_"))
            try:
                ref = base_commit if base_commit and base_commit != "HEAD" else "HEAD"
                proc = subprocess.run(
                    ["git", "--git-dir", str(mirror_path), "worktree", "add", "--detach", str(wt_tmp), ref],
                    capture_output=True,
                    text=True,
                    timeout=90,
                    check=False,
                )
                if proc.returncode != 0 and ref != "HEAD":
                    proc = subprocess.run(
                        ["git", "--git-dir", str(mirror_path), "worktree", "add", "--detach", str(wt_tmp), "HEAD"],
                        capture_output=True,
                        text=True,
                        timeout=90,
                        check=False,
                    )
                if proc.returncode == 0:
                    g = ASTCallGraph.from_directory(
                        wt_tmp, repo=repo, base_commit=base_commit, cache_dir=cache_dir
                    )
                    mem_cache[key] = g
                    return g.clone()
            except subprocess.TimeoutExpired:
                pass
            finally:
                subprocess.run(
                    ["git", "--git-dir", str(mirror_path), "worktree", "remove", "--force", str(wt_tmp)],
                    capture_output=True,
                    check=False,
                )
                shutil.rmtree(wt_tmp, ignore_errors=True)

    # Clean empty base graph (never seeded with future model_patch!)
    empty = ASTCallGraph(repo=repo, base_commit=base_commit)
    mem_cache[key] = empty
    return empty.clone()


def _ruff_count_for_snippets(snippets: dict[str, str], use_ruff: bool) -> int:
    if not use_ruff or not snippets:
        return 0
    with tempfile.TemporaryDirectory(prefix="foresight_ruff_") as tmp_dir:
        root = Path(tmp_dir)
        paths: list[Path] = []
        for rel, code in snippets.items():
            if not rel.endswith(".py"):
                continue
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(code, encoding="utf-8")
            paths.append(p)
        return run_ruff_error_count(paths, cwd=root)


def _load_swebench_meta() -> dict[str, dict[str, str]]:
    """Load exact (base_commit, gold_patch) lookup from SWE-bench_Lite & SWE-bench_Verified."""
    meta: dict[str, dict[str, str]] = {}
    try:
        from datasets import load_dataset
    except ImportError:
        return meta
    for ds_name in ("princeton-nlp/SWE-bench_Lite", "princeton-nlp/SWE-bench_Verified"):
        try:
            ds = load_dataset(ds_name, split="test")
            for row in ds:
                iid = str(row.get("instance_id") or "")
                if iid and iid not in meta:
                    meta[iid] = {
                        "base_commit": str(row.get("base_commit") or "HEAD"),
                        "gold_patch": str(row.get("patch") or ""),
                    }
        except Exception:
            continue
    return meta


def extract_features_from_trajectories(
    trajectories: list[dict[str, Any]],
    *,
    cache_dir: Path,
    mirrors_dir: Path | None = None,
    clone_missing: bool = False,
    use_ruff: bool = False,
    swebench_meta: dict[str, dict[str, str]] | None = None,
    emb_dim: int = 16,
) -> list[dict[str, Any]]:
    """Convert raw multi-rollout trajectories into leak-free, schema-compliant step feature records."""
    all_records: list[dict[str, Any]] = []
    mem_cache: dict[tuple[str, str], ASTCallGraph] = {}
    sb_meta = swebench_meta or {}

    for traj in trajectories:
        instance_id = str(traj["instance_id"])
        repo = str(traj["repo"])
        matched_sb = sb_meta.get(instance_id, {})
        base_commit = str(matched_sb.get("base_commit") or traj.get("base_commit") or "HEAD")
        gold_patch = str(matched_sb.get("gold_patch") or traj.get("gold_patch") or "")
        rollout_id = str(traj["rollout_id"])
        resolved = bool(traj["resolved"])
        issue_text = str(traj.get("problem_statement", ""))
        model_patch = str(traj.get("model_patch", ""))
        steps = list(traj.get("steps") or [])
        if not steps:
            steps = [
                {
                    "step_idx": 0,
                    "thought": "apply patch",
                    "action": "apply_patch",
                    "observation": "exit code: 0" if resolved else "FAILED",
                }
            ]

        total_steps = len(steps)
        per_step_tokens = [
            estimate_step_tokens(
                str(s.get("thought", "")),
                str(s.get("action", "")),
                str(s.get("observation", "")),
                s.get("tokens"),
            )
            for s in steps
        ]
        total_tokens = float(sum(per_step_tokens))

        # Strictly base_commit graph (zero future model_patch leakage at step 0!)
        graph = _load_or_build_repo_graph(
            repo=repo,
            base_commit=base_commit,
            mirrors_dir=mirrors_dir,
            cache_dir=cache_dir,
            clone_missing=clone_missing,
            mem_cache=mem_cache,
        )

        prev_exit_code = 0
        prev_pass_rate = 0.0
        prev_tests_ran = 0
        prev_passed = 0
        prev_failed = 0
        prev_stderr = ""
        best_pass_rate = 0.0
        localized = False
        has_repro = False
        history_files: list[set[str]] = []
        current_open_file: str | None = None
        cum_tokens = 0.0
        had_any_regression = False

        step_records_for_rollout: list[dict[str, Any]] = []

        for s_idx, step in enumerate(steps):
            action = str(step.get("action", ""))
            obs = str(step.get("observation", ""))
            thought = str(step.get("thought", ""))
            step_tok = per_step_tokens[s_idx]

            # Track currently opened .py file for classic SWE-agent `edit start:end` commands
            m_open = _OPEN_CMD_RE.search(action)
            if m_open:
                current_open_file = m_open.group(1).replace("\\", "/").lstrip("./")

            is_last_step = s_idx == total_steps - 1
            if is_last_step and model_patch:
                step_diff = model_patch
                mod_snippets = _extract_code_from_diff(model_patch)
            else:
                step_diff, mod_snippets = _extract_step_python_edits(
                    action, current_open_file=current_open_file
                )

            diff_metrics = split_source_and_test_diff(step_diff)
            touched = set(diff_metrics.source_files) | set(diff_metrics.test_files) | set(mod_snippets.keys())
            if not touched:
                touched = set(_PY_FILE_RE.findall(action))

            if diff_metrics.source_files or mod_snippets:
                localized = True
            if diff_metrics.test_files or _TEST_CMD_RE.search(action):
                has_repro = True

            # Incremental AST update ONLY on real modified Python code
            if mod_snippets:
                blast = graph.update_files(mod_snippets)
            else:
                if "SyntaxError" in obs:
                    blast = BlastRadiusResult(
                        ast_parse_ok=0,
                        syntax_error_count=1,
                        call_graph_fan_in=graph.last_valid_fan_in,
                        cyclomatic_delta=0,
                        touched_symbols=(),
                        impacted_files=(),
                    )
                else:
                    # Query existing base_commit call graph for any referenced source files
                    fan = 0
                    for rel in touched:
                        norm_rel = rel.replace("\\", "/").lstrip("./")
                        summary = graph.files.get(norm_rel)
                        if summary is not None:
                            edges = graph.caller_edges_for({norm_rel}, set(summary.defined_symbols))
                            fan += len({e["source"] for e in edges})
                    blast = BlastRadiusResult(
                        ast_parse_ok=1,
                        syntax_error_count=0,
                        call_graph_fan_in=fan,
                        cyclomatic_delta=0,
                        touched_symbols=(),
                        impacted_files=(),
                    )

            post_exit, passed, failed, post_stderr, tests_ran = _parse_obs_telemetry(action, obs)
            total_tests = passed + failed
            cur_pass_rate = (passed / float(total_tests)) if total_tests > 0 else prev_pass_rate
            delta_passed = passed - prev_passed
            delta_failed = failed - prev_failed
            improved = tests_ran == 1 and cur_pass_rate > best_pass_rate
            if improved:
                best_pass_rate = cur_pass_rate

            prog_score = compute_progress_score(
                localized_relevant_file=localized,
                valid_repro_test_written=has_repro,
                best_test_pass_improved=improved or best_pass_rate > 0.0,
            )
            thrash_prev = compute_thrash_ratio(history_files, touched)

            # Causal prefix-only token budget fraction (ZERO future-length leakage!)
            cum_tokens += step_tok
            tokens_rem_frac = max(0.0, 1.0 - cum_tokens / MAX_TOKEN_BUDGET)
            y_rem_tokens = max(0.0, total_tokens - cum_tokens)

            y_reg = 1 if (delta_failed > 0 or (prev_tests_ran == 1 and cur_pass_rate < prev_pass_rate)) else 0
            if y_reg == 1:
                had_any_regression = True

            ruff_errs = blast.syntax_error_count + _ruff_count_for_snippets(mod_snippets, use_ruff)

            summary_text = (action.splitlines()[0] if action else thought[:100]).strip()
            rec = build_step_feature_record(
                instance_id=instance_id,
                repo=repo,
                base_commit=base_commit,
                rollout_id=rollout_id,
                step_idx=s_idx,
                total_steps=total_steps,
                tokens_rem_frac=tokens_rem_frac,
                prev_exit_code=prev_exit_code,
                prev_test_pass_rate=prev_pass_rate,
                prev_tests_ran=prev_tests_ran,
                prev_stderr=prev_stderr,
                prog_score=prog_score,
                thrash_ratio_prev=thrash_prev,
                unified_diff=step_diff,
                issue_text=issue_text,
                blast=blast,
                ruff_new_errors=ruff_errs,
                post_exit_code=post_exit,
                delta_tests_passed=delta_passed,
                delta_tests_failed=delta_failed,
                post_stderr=post_stderr,
                resolved=resolved,
                y_reg=y_reg,
                y_hygiene=0.5,  # Filled episode-level below from non-circular gold_patch / outcome
                y_rem_tokens=y_rem_tokens,
                action_summary=summary_text,
                step_tokens=step_tok,
                emb_dim=emb_dim,
            )
            step_records_for_rollout.append(rec)

            history_files.append(touched)
            prev_exit_code = post_exit
            prev_pass_rate = cur_pass_rate
            prev_tests_ran = max(prev_tests_ran, tests_ran)
            prev_passed = passed
            prev_failed = failed
            prev_stderr = post_stderr

        # Non-circular training-only y_hygiene (gold_patch proximity or held-out episode outcome)
        final_thrash = (
            float(step_records_for_rollout[-1]["thrash_ratio_prev"])
            if step_records_for_rollout
            else 0.0
        )
        ep_hygiene, _ = compute_gold_patch_hygiene(
            model_patch,
            gold_patch,
            resolved=resolved,
            had_regression=had_any_regression,
            final_thrash=final_thrash,
        )
        for cur in step_records_for_rollout:
            cur["y_hygiene"] = ep_hygiene

        for i in range(len(step_records_for_rollout) - 1):
            nxt = step_records_for_rollout[i + 1]
            cur = step_records_for_rollout[i]
            cur["y_delta_tests_next"] = float(nxt["delta_tests_passed"])
            cur["y_delta_thrash_next"] = round(
                float(nxt["thrash_ratio_prev"]) - float(cur["thrash_ratio_prev"]), 4
            )

        all_records.extend(step_records_for_rollout)

    return all_records


def _extract_worker_chunk(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Worker entrypoint for ProcessPoolExecutor (CPU-only)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    return extract_features_from_trajectories(
        payload["trajs"],
        cache_dir=Path(payload["cache_dir"]),
        mirrors_dir=Path(payload["mirrors_dir"]) if payload["mirrors_dir"] else None,
        clone_missing=False,
        use_ruff=bool(payload["use_ruff"]),
        swebench_meta=payload["swebench_meta"],
    )


def extract_features_parallel(
    trajectories: list[dict[str, Any]],
    *,
    cache_dir: Path,
    mirrors_dir: Path | None = None,
    clone_missing: bool = False,
    use_ruff: bool = False,
    swebench_meta: dict[str, dict[str, str]] | None = None,
    workers: int = 4,
) -> list[dict[str, Any]]:
    """Extract features in parallel across CPU workers grouped by repo for cache locality."""
    if workers <= 1 or len(trajectories) < 32:
        return extract_features_from_trajectories(
            trajectories,
            cache_dir=cache_dir,
            mirrors_dir=mirrors_dir,
            clone_missing=clone_missing,
            use_ruff=use_ruff,
            swebench_meta=swebench_meta,
        )

    from collections import defaultdict
    from concurrent.futures import ProcessPoolExecutor

    # Pre-warm base_commit AST disk caches once sequentially so workers never race on git worktree
    if mirrors_dir is not None:
        mem_cache: dict[tuple[str, str], ASTCallGraph] = {}
        seen_keys: set[tuple[str, str]] = set()
        sb = swebench_meta or {}
        for t in trajectories:
            iid = str(t["instance_id"])
            repo = str(t["repo"])
            bc = str(sb.get(iid, {}).get("base_commit") or t.get("base_commit") or "HEAD")
            if (repo, bc) not in seen_keys:
                seen_keys.add((repo, bc))
                _load_or_build_repo_graph(
                    repo=repo,
                    base_commit=bc,
                    mirrors_dir=mirrors_dir,
                    cache_dir=cache_dir,
                    clone_missing=clone_missing,
                    mem_cache=mem_cache,
                )

    # Group trajectories by repo and round-robin assign repos to worker buckets
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in trajectories:
        by_repo[str(t["repo"])].append(t)
    sorted_repos = sorted(by_repo.values(), key=len, reverse=True)
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(workers)]
    for r_idx, r_trajs in enumerate(sorted_repos):
        buckets[r_idx % workers].extend(r_trajs)

    payloads = [
        {
            "trajs": b,
            "cache_dir": str(cache_dir),
            "mirrors_dir": str(mirrors_dir) if mirrors_dir else "",
            "use_ruff": use_ruff,
            "swebench_meta": swebench_meta or {},
        }
        for b in buckets
        if b
    ]

    all_records: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=len(payloads)) as pool:
        for chunk_recs in pool.map(_extract_worker_chunk, payloads):
            all_records.extend(chunk_recs)
    return all_records


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract AST/diff/telemetry features into Parquet.")
    parser.add_argument("--db-path", default="data/foresight.duckdb")
    parser.add_argument("--out-parquet", default="data/step_features.parquet")
    parser.add_argument("--cache-dir", default="data/ast_cache")
    parser.add_argument("--mirrors-dir", default="", help="Optional bare-mirror directory for repo-wide AST.")
    parser.add_argument("--clone-missing", action="store_true", help="Clone missing bare mirrors from GitHub.")
    parser.add_argument("--use-ruff", action="store_true", help="Run real ruff check on modified .py edits.")
    parser.add_argument(
        "--align-swebench",
        action="store_true",
        help="Align base_commit & gold_patch from SWE-bench.",
    )
    parser.add_argument("--workers", type=int, default=4, help="CPU worker processes for extraction.")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on trajectories.")
    args = parser.parse_args()

    mirrors_path = Path(args.mirrors_dir) if args.mirrors_dir else None
    sb_meta = _load_swebench_meta() if args.align_swebench else {}
    with TrajectoryStore(Path(args.db_path)) as store:
        trajs = store.load_trajectories(limit=args.limit or None)
        records = extract_features_parallel(
            trajs,
            cache_dir=Path(args.cache_dir),
            mirrors_dir=mirrors_path,
            clone_missing=args.clone_missing,
            use_ruff=args.use_ruff,
            swebench_meta=sb_meta,
            workers=max(1, args.workers),
        )
        if not records:
            print("Error: no step feature records extracted.", file=sys.stderr)
            return 2
        out_path = store.write_features_parquet(records, Path(args.out_parquet))

    edit_steps = [r for r in records if int(r["source_diff_lines"]) > 0 or int(r["test_diff_lines"]) > 0]
    nonzero_fan = sum(1 for r in records if int(r["call_graph_fan_in"]) > 0)
    edit_nonzero_fan = sum(1 for r in edit_steps if int(r["call_graph_fan_in"]) > 0)
    nonzero_ruff = sum(1 for r in records if int(r["ruff_new_errors"]) > 0)
    tests_ran_cnt = sum(1 for r in records if int(r["prev_tests_ran"]) == 1)
    sb_matched = sum(1 for t in trajs if str(t["instance_id"]) in sb_meta)
    print(
        json.dumps(
            {
                "trajectories_processed": len(trajs),
                "swebench_aligned_trajectories": sb_matched,
                "step_records": len(records),
                "edit_steps": len(edit_steps),
                "nonzero_call_graph_fan_in_steps": nonzero_fan,
                "edit_steps_with_fan_in_pct": round(100.0 * edit_nonzero_fan / max(1, len(edit_steps)), 2),
                "nonzero_ruff_steps": nonzero_ruff,
                "prev_tests_ran_steps": tests_ran_cnt,
                "out_parquet": str(out_path),
                "compute_env": "local_cpu",
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
