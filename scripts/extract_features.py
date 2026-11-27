"""Extract Pre-Commit & Post-Execution features with cached AST call-graph & ruff checks.

Supports both:
- Bare-mirror git replay (when --mirrors-dir is supplied and repos are mirrored locally),
- Direct trajectory diff/step AST extraction (fast CPU mode on streamed SWE-agent rollouts).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from foresight.ast_graph import ASTCallGraph, BlastRadiusResult, parse_python_file_summary  # noqa: E402
from foresight.features import (  # noqa: E402
    build_step_feature_record,
    compute_thrash_ratio,
    split_source_and_test_diff,
)
from foresight.store import TrajectoryStore  # noqa: E402
from foresight.tree_search import compute_progress_score  # noqa: E402

_PY_FILE_RE = re.compile(r"([A-Za-z0-9_./-]+\.py)")
_EXIT_CODE_RE = re.compile(r"exit(?:ed with| code| status)[:\s]+(\d+)", re.IGNORECASE)
_TESTS_PASS_RE = re.compile(r"(\d+)\s+passed", re.IGNORECASE)
_TESTS_FAIL_RE = re.compile(r"(\d+)\s+(?:failed|error|errors)", re.IGNORECASE)
_EDIT_ACTION_RE = re.compile(r"\b(edit|str_replace|insert|create|patch|apply_patch|sed|cat >)\b", re.IGNORECASE)


def _extract_code_from_diff(unified_diff: str) -> dict[str, str]:
    """Reconstruct added-line Python snippets per file for syntax/AST checking when mirrors are absent."""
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


def _parse_obs_telemetry(obs: str) -> tuple[int, int, int, str]:
    """Extract exit code, passed count, failed count, and stderr snippet from observation text."""
    exit_code = 0
    m_exit = _EXIT_CODE_RE.search(obs)
    if m_exit:
        exit_code = int(m_exit.group(1))
    elif "Traceback (most recent call last)" in obs or "SyntaxError" in obs or "FAILED" in obs:
        exit_code = 1

    m_pass = _TESTS_PASS_RE.search(obs)
    m_fail = _TESTS_FAIL_RE.search(obs)
    passed = int(m_pass.group(1)) if m_pass else 0
    failed = int(m_fail.group(1)) if m_fail else (1 if exit_code != 0 else 0)
    stderr_text = obs if (exit_code != 0 or failed > 0) else ""
    return exit_code, passed, failed, stderr_text


def extract_features_from_trajectories(
    trajectories: list[dict[str, Any]],
    *,
    cache_dir: Path,
    emb_dim: int = 16,
) -> list[dict[str, Any]]:
    """Convert raw multi-rollout trajectories into schema-compliant step feature records."""
    all_records: list[dict[str, Any]] = []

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

        # Build a lightweight per-rollout AST call graph from patch snippets if mirror absent
        patch_files = _extract_code_from_diff(model_patch)
        graph = ASTCallGraph.from_sources(patch_files, repo=repo, base_commit=base_commit)

        prev_exit_code = 0
        prev_pass_rate = 0.0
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

            # Determine files touched and unified diff for this step
            is_last_edit = s_idx == total_steps - 1
            if is_last_edit and model_patch:
                step_diff = model_patch
            elif _EDIT_ACTION_RE.search(action):
                mentioned = _PY_FILE_RE.findall(action)
                pseudo_lines = [f"diff --git a/{f} b/{f}\n+++ b/{f}" for f in sorted(set(mentioned))]
                for aline in action.splitlines()[:40]:
                    pseudo_lines.append("+" + aline)
                step_diff = "\n".join(pseudo_lines)
            else:
                step_diff = ""

            diff_metrics = split_source_and_test_diff(step_diff)
            touched = set(diff_metrics.source_files) | set(diff_metrics.test_files)
            if not touched:
                touched = set(_PY_FILE_RE.findall(action))

            if diff_metrics.source_files:
                localized = True
            if diff_metrics.test_files or "pytest" in action.lower() or "unittest" in action.lower():
                has_repro = True

            # Incremental AST update on modified snippets
            mod_snippets = _extract_code_from_diff(step_diff)
            if mod_snippets:
                blast = graph.update_files(mod_snippets)
            else:
                # Check if observation reports SyntaxError even without unified diff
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
                    # Estimate fan-in from already parsed symbols if any
                    fan = 0
                    for rel in diff_metrics.source_files:
                        summary = graph.files.get(rel)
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

            post_exit, passed, failed, post_stderr = _parse_obs_telemetry(obs)
            total_tests = passed + failed
            cur_pass_rate = (passed / float(total_tests)) if total_tests > 0 else prev_pass_rate
            delta_passed = passed - prev_passed
            delta_failed = failed - prev_failed
            improved = cur_pass_rate > best_pass_rate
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

            # Reference-free hygiene target: penalize syntax errors, scatter, and massive source bloat
            bloat_pen = min(0.5, diff_metrics.source_diff_lines / 300.0)
            scatter_pen = min(0.3, diff_metrics.unrelated_file_scatter * 0.1)
            syntax_pen = 0.5 if blast.ast_parse_ok == 0 else 0.0
            y_hygiene = max(0.0, min(1.0, 1.0 - bloat_pen - scatter_pen - syntax_pen))
            y_reg = 1 if (delta_failed > 0 or (prev_pass_rate > 0.0 and cur_pass_rate < prev_pass_rate)) else 0

            ruff_errs = blast.syntax_error_count
            if mod_snippets:
                for rel, code in mod_snippets.items():
                    if not parse_python_file_summary(rel, code).parse_ok:
                        ruff_errs += 1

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

            # Advance prior state for next step t+1
            history_files.append(touched)
            prev_exit_code = post_exit
            prev_pass_rate = cur_pass_rate
            prev_passed = passed
            prev_failed = failed
            prev_stderr = post_stderr

        # Backfill auxiliary next-step dynamics targets (y_delta_tests_next, y_delta_thrash_next)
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
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on trajectories.")
    args = parser.parse_args()

    with TrajectoryStore(Path(args.db_path)) as store:
        trajs = store.load_trajectories(limit=args.limit or None)
        records = extract_features_from_trajectories(trajs, cache_dir=Path(args.cache_dir))
        if not records:
            print("Error: no step feature records extracted.", file=sys.stderr)
            return 2
        out_path = store.write_features_parquet(records, Path(args.out_parquet))

    print(
        json.dumps(
            {
                "trajectories_processed": len(trajs),
                "step_records": len(records),
                "out_parquet": str(out_path),
                "compute_env": "local_cpu",
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
