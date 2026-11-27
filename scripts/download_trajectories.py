"""Streaming Hugging Face downloader for real multi-rollout SWE-agent trajectories.

Strictly enforces:
- Single internally consistent trajectory source (default: nebius/SWE-agent-trajectories).
- Mandatory streaming=True with --max-issues / --max-trajectories caps.
- Idempotent DuckDB storage in data/foresight.duckdb.
- CPU-only execution (CUDA_VISIBLE_DEVICES="").
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from foresight.store import TrajectoryStore  # noqa: E402

_REPO_FROM_INSTANCE_RE = re.compile(r"^([A-Za-z0-9_.-]+?)__([A-Za-z0-9_.-]+?)-\d+$")


def infer_repo_from_instance_id(instance_id: str) -> str:
    m = _REPO_FROM_INSTANCE_RE.match(instance_id)
    if m:
        return f"{m.group(1)}/{m.group(2)}"
    if "__" in instance_id:
        owner, rest = instance_id.split("__", 1)
        repo = rest.rsplit("-", 1)[0]
        return f"{owner}/{repo}"
    return "unknown/unknown"


def _parse_trajectory_steps(raw_row: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    """Normalize SWE-agent trajectory turns across common Hugging Face dataset schemas.

    Supports both:
    - ``nebius/SWE-agent-trajectories`` chat turns (``role`` in {'system','user','ai'}, ``text``)
    - classic SWE-agent dicts (``thought``, ``action``, ``observation``)
    Returns ``(steps, problem_statement)``.
    """
    raw_traj = raw_row.get("trajectory") or raw_row.get("messages") or raw_row.get("history")
    if isinstance(raw_traj, str):
        try:
            raw_traj = json.loads(raw_traj)
        except json.JSONDecodeError:
            raw_traj = []
    if not isinstance(raw_traj, list):
        raw_traj = []

    problem_statement = str(raw_row.get("problem_statement") or raw_row.get("issue") or "")
    steps: list[dict[str, Any]] = []

    # Detect chat-style turns (role + text/content) used by nebius/SWE-agent-trajectories
    has_chat_turns = any(isinstance(m, dict) and "role" in m and ("text" in m or "content" in m) for m in raw_traj)
    if has_chat_turns:
        pending_action: dict[str, Any] | None = None
        for idx, item in enumerate(raw_traj):
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or "").lower()
            text = str(item.get("text") or item.get("content") or "").strip()
            if not text:
                continue
            if role == "user" and not problem_statement and pending_action is None:
                problem_statement = text[:2000]
                continue
            if role in {"ai", "assistant"}:
                if pending_action is not None:
                    steps.append(pending_action)
                lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
                thought = lines[0] if lines else ""
                pending_action = {
                    "step_idx": len(steps),
                    "raw_turn": idx,
                    "thought": thought[:400],
                    "action": text[:1200],
                    "observation": "",
                }
            elif role in {"user", "tool", "observation"} and pending_action is not None:
                pending_action["observation"] = text[:1200]
                steps.append(pending_action)
                pending_action = None
        if pending_action is not None:
            steps.append(pending_action)
        return steps, problem_statement

    for idx, item in enumerate(raw_traj):
        if not isinstance(item, dict):
            continue
        action = str(item.get("action") or item.get("content") or "").strip()
        thought = str(item.get("thought") or item.get("role") or "").strip()
        obs = str(item.get("observation") or item.get("response") or "").strip()
        if not action and not obs:
            continue
        steps.append(
            {
                "step_idx": len(steps),
                "raw_turn": idx,
                "thought": thought[:400],
                "action": action[:1200],
                "observation": obs[:1200],
            }
        )
    return steps, problem_statement


def normalize_hf_row(raw_row: dict[str, Any], row_index: int, dataset_id: str) -> dict[str, Any] | None:
    """Validate and normalize a single streamed Hugging Face row."""
    instance_id = str(raw_row.get("instance_id") or "").strip()
    if not instance_id:
        return None
    repo = str(raw_row.get("repo") or infer_repo_from_instance_id(instance_id)).strip()
    base_commit = str(raw_row.get("base_commit") or "HEAD").strip()

    # Determine ground-truth resolved status cleanly
    resolved_val = raw_row.get("resolved")
    if resolved_val is None:
        resolved_val = raw_row.get("target")
    if resolved_val is None:
        resolved_val = raw_row.get("is_resolved")
    if isinstance(resolved_val, str):
        resolved = resolved_val.strip().lower() in {"1", "true", "yes", "resolved", "pass", "passed"}
    else:
        resolved = bool(resolved_val)

    steps, problem_statement = _parse_trajectory_steps(raw_row)
    model_patch = str(
        raw_row.get("generated_patch")
        or raw_row.get("model_patch")
        or raw_row.get("patch")
        or ""
    )
    rollout_id = str(
        raw_row.get("traj_id")
        or raw_row.get("rollout_id")
        or f"{instance_id}__r{row_index:05d}"
    )

    if not steps and not model_patch:
        return None

    # Estimate total tokens from character lengths when exact token counts are absent
    total_chars = sum(
        len(s["thought"]) + len(s["action"]) + len(s["observation"]) for s in steps
    ) + len(model_patch)
    est_tokens = float(raw_row.get("total_tokens") or max(1400, int(total_chars / 3.8)))

    return {
        "rollout_id": rollout_id,
        "instance_id": instance_id,
        "repo": repo,
        "base_commit": base_commit,
        "resolved": resolved,
        "num_steps": max(1, len(steps)),
        "total_tokens": round(est_tokens, 1),
        "source_dataset": dataset_id,
        "problem_statement": problem_statement[:2000],
        "model_patch": model_patch[:20000],
        "steps": steps[:40],
    }


def download_trajectories(
    *,
    dataset_id: str,
    split: str,
    max_issues: int,
    max_trajectories: int,
    max_rollouts_per_issue: int,
    max_scan: int,
    db_path: Path,
    out_jsonl: Path,
) -> dict[str, Any]:
    from datasets import load_dataset

    stream = load_dataset(dataset_id, split=split, streaming=True)
    by_issue: dict[str, list[dict[str, Any]]] = defaultdict(list)
    collected: list[dict[str, Any]] = []

    for row_idx, raw in enumerate(stream):
        if row_idx >= max_scan:
            break
        norm = normalize_hf_row(dict(raw), row_idx, dataset_id)
        if norm is None:
            continue
        inst = norm["instance_id"]
        if inst not in by_issue and len(by_issue) >= max_issues:
            continue
        if len(by_issue[inst]) >= max_rollouts_per_issue:
            continue
        by_issue[inst].append(norm)
        collected.append(norm)
        if len(collected) >= max_trajectories:
            break

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for rec in collected:
            fh.write(json.dumps(rec) + "\n")

    with TrajectoryStore(db_path) as store:
        store.upsert_trajectories(collected)
        stats = store.summary_stats()

    stats["dataset_id"] = dataset_id
    stats["split"] = split
    stats["out_jsonl"] = str(out_jsonl)
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Stream real SWE-agent trajectories into DuckDB.")
    parser.add_argument("--dataset", default="nebius/SWE-agent-trajectories")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-issues", type=int, default=350)
    parser.add_argument("--max-trajectories", type=int, default=2000)
    parser.add_argument("--max-rollouts-per-issue", type=int, default=6)
    parser.add_argument("--max-scan", type=int, default=25000)
    parser.add_argument("--smoke-test", action="store_true", help="Cap at 20 trajectories across <= 6 issues.")
    parser.add_argument("--db-path", default="data/foresight.duckdb")
    parser.add_argument("--out-jsonl", default="data/trajectories.jsonl")
    args = parser.parse_args()

    max_issues = 6 if args.smoke_test else args.max_issues
    max_trajectories = 20 if args.smoke_test else args.max_trajectories
    max_rollouts_per_issue = 4 if args.smoke_test else args.max_rollouts_per_issue
    max_scan = 400 if args.smoke_test else args.max_scan

    stats = download_trajectories(
        dataset_id=args.dataset,
        split=args.split,
        max_issues=max_issues,
        max_trajectories=max_trajectories,
        max_rollouts_per_issue=max_rollouts_per_issue,
        max_scan=max_scan,
        db_path=Path(args.db_path),
        out_jsonl=Path(args.out_jsonl),
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
