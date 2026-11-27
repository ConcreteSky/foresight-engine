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
    build_step_feature_record,
    compute_thrash_ratio,
    run_ruff_error_count,
    split_source_and_test_diff,
)
from foresight.store import TrajectoryStore  # noqa: E402
from foresight.tree_search import compute_progress_score  # noqa: E402

_PY_FILE_RE = re.compile(r"([A-Za-z0-9_./-]+\.py)")
_EXIT_CODE_RE = re.compile(r"exit(?:ed with| code| status)[:\s]+(\d+)", re.IGNORECASE)
_PYTEST_PASS_RE = re.compile(r"(\d+)\s+passed", re.IGNORECASE)
_PYTEST_FAIL_RE = re.compile(r"(\d+)\s+(?:failed|error|errors)", re.IGNORECASE)
_UNITTEST_RAN_RE = re.compile(r"Ran\s+(\d+)\s+tests?\s+in", re.IGNORECASE)
_UNITTEST_FAIL_RE = re.compile(r"failures=(\d+)", re.IGNORECASE)
_UNITTEST_ERR_RE = re.compile(r"errors=(\d+)", re.IGNORECASE)
_TEST_CMD_RE = re.compile(r"\b(pytest|py\.test|unittest|nose2|tox|manage\.py\s+test)\b", re.IGNORECASE)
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


def _extract_step_python_edits(action: str) -> tuple[str, dict[str, str]]:
    """Extract ONLY real unified diffs or fenced Python code blocks from an agent action.

    Never wraps raw bash tool commands (``str_replace_editor ...``) as fake Python diffs.
    """
    if "diff --git " in action and "+++ b/" in action:
        return action, _extract_code_from_diff(action)

    # Check for explicit fenced Python code blocks targeting a mentioned .py file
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
    """Multi-runner test telemetry parser (pytest, unittest, nose2, and exit_code==0 test cmds).

    Returns ``(exit_code, passed, failed, stderr_text, tests_ran)``.
    """
    exit_code = 0
    m_exit = _EXIT_CODE_RE.search(obs)
    if m_exit:
        exit_code = int(m_exit.group(1))
    elif "Traceback (most recent call last)" in obs or "SyntaxError" in obs or "FAILED" in obs:
        exit_code = 1

    tests_ran = 0
    passed = 0
    failed = 0

    # 1. pytest / nose2 style: "N passed", "N failed" / "N errors"
    m_pass = _PYTEST_PASS_RE.search(obs)
    m_fail = _PYTEST_FAIL_RE.search(obs)
    if m_pass or m_fail:
        tests_ran = 1
        passed = int(m_pass.group(1)) if m_pass else 0
        failed = int(m_fail.group(1)) if m_fail else 0
    else:
        # 2. unittest style: "Ran N tests in ..." + "OK" or "FAILED (failures=X, errors=Y)"
        m_ran = _UNITTEST_RAN_RE.search(obs)
        if m_ran:
            tests_ran = 1
            total = int(m_ran.group(1))
            if re.search(r"\bOK\b", obs) and "FAILED" not in obs:
                passed = total
                failed = 0
            else:
                f_cnt = int(m_f.group(1)) if (m_f := _UNITTEST_FAIL_RE.search(obs)) else 0
                e_cnt = int(m_e.group(1)) if (m_e := _UNITTEST_ERR_RE.search(obs)) else 0
                failed = max(1, f_cnt + e_cnt) if "FAILED" in obs else (f_cnt + e_cnt)
                passed = max(0, total - failed)
        elif _TEST_CMD_RE.search(action):
            # 3. Explicit test command executed without standard summary line
            tests_ran = 1
            if exit_code == 0 and "FAIL" not in obs and "Error" not in obs:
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
            subprocess.run(
                ["git", "clone", "--bare", "--depth", "1", f"https://github.com/{repo}.git", str(mirror_path)],
                capture_output=True,
                text=True,
                timeout=45,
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
                    timeout=30,
                    check=False,
                )
                if proc.returncode != 0 and ref != "HEAD":
                    proc = subprocess.run(
                        ["git", "--git-dir", str(mirror_path), "worktree", "add", "--detach", str(wt_tmp), "HEAD"],
                        capture_output=True,
                        text=True,
                        timeout=30,
                        check=False,
                    )
                if proc.returncode == 0:
                    g = ASTCallGraph.from_directory(
                        wt_tmp, repo=repo, base_commit=base_commit, cache_dir=cache_dir
                    )
                    mem_cache[key] = g
                    return g.clone()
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


def extract_features_from_trajectories(
    trajectories: list[dict[str, Any]],
    *,
    cache_dir: Path,
    mirrors_dir: Path | None = None,
    clone_missing: bool = False,
    use_ruff: bool = False,
    emb_dim: int = 16,
) -> list[dict[str, Any]]:
    """Convert raw multi-rollout trajectories into schema-compliant step feature records."""
    all_records: list[dict[str, Any]] = []
    mem_cache: dict[tuple[str, str], ASTCallGraph] = {}

    for traj in trajectories:
        instance_id = str(traj["instance_id"])
        repo = str(traj["repo"])
        base_commit = str(traj.get("base_commit", "HEAD"))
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
        total_tokens = float(traj.get("total_tokens", total_steps * 1400.0))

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

        step_records_for_rollout: list[dict[str, Any]] = []

        for s_idx, step in enumerate(steps):
            action = str(step.get("action", ""))
            obs = str(step.get("observation", ""))
            thought = str(step.get("thought", ""))

            is_last_step = s_idx == total_steps - 1
            if is_last_step and model_patch:
                step_diff = model_patch
                mod_snippets = _extract_code_from_diff(model_patch)
            else:
                step_diff, mod_snippets = _extract_step_python_edits(action)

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
                        summary = graph.files.get(rel.replace("\\", "/").lstrip("./"))
                        if summary is not None:
                            for sym in summary.defined_symbols:
                                fan += len(graph.symbol_callers.get(sym, ()))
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
            tokens_rem_frac = max(0.0, 1.0 - (s_idx + 1) / float(max(1, total_steps)))
            y_rem_tokens = total_tokens * tokens_rem_frac

            bloat_pen = min(0.5, diff_metrics.source_diff_lines / 300.0)
            scatter_pen = min(0.3, diff_metrics.unrelated_file_scatter * 0.1)
            syntax_pen = 0.5 if blast.ast_parse_ok == 0 else 0.0
            y_hygiene = max(0.0, min(1.0, 1.0 - bloat_pen - scatter_pen - syntax_pen))
            y_reg = 1 if (delta_failed > 0 or (prev_tests_ran == 1 and cur_pass_rate < prev_pass_rate)) else 0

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
                y_hygiene=y_hygiene,
                y_rem_tokens=y_rem_tokens,
                action_summary=summary_text,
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

        for i in range(len(step_records_for_rollout) - 1):
            nxt = step_records_for_rollout[i + 1]
            cur = step_records_for_rollout[i]
            cur["y_delta_tests_next"] = float(nxt["delta_tests_passed"])
            cur["y_delta_thrash_next"] = round(
                float(nxt["thrash_ratio_prev"]) - float(cur["thrash_ratio_prev"]), 4
            )

        all_records.extend(step_records_for_rollout)

    return all_records


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract AST/diff/telemetry features into Parquet.")
    parser.add_argument("--db-path", default="data/foresight.duckdb")
    parser.add_argument("--out-parquet", default="data/step_features.parquet")
    parser.add_argument("--cache-dir", default="data/ast_cache")
    parser.add_argument("--mirrors-dir", default="", help="Optional bare-mirror directory for repo-wide AST.")
    parser.add_argument("--clone-missing", action="store_true", help="Clone missing bare mirrors from GitHub.")
    parser.add_argument("--use-ruff", action="store_true", help="Run real ruff check on modified .py edits.")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on trajectories.")
    args = parser.parse_args()

    mirrors_path = Path(args.mirrors_dir) if args.mirrors_dir else None
    with TrajectoryStore(Path(args.db_path)) as store:
        trajs = store.load_trajectories(limit=args.limit or None)
        records = extract_features_from_trajectories(
            trajs,
            cache_dir=Path(args.cache_dir),
            mirrors_dir=mirrors_path,
            clone_missing=args.clone_missing,
            use_ruff=args.use_ruff,
        )
        if not records:
            print("Error: no step feature records extracted.", file=sys.stderr)
            return 2
        out_path = store.write_features_parquet(records, Path(args.out_parquet))

    nonzero_fan = sum(1 for r in records if int(r["call_graph_fan_in"]) > 0)
    tests_ran_cnt = sum(1 for r in records if int(r["prev_tests_ran"]) == 1)
    print(
        json.dumps(
            {
                "trajectories_processed": len(trajs),
                "step_records": len(records),
                "nonzero_call_graph_fan_in_steps": nonzero_fan,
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
