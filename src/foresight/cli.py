"""Drop-in `foresight` CLI middleware.

Exposes:
- ``foresight eval-step``: Evaluate a proposed unified diff against AST blast radius & PRM gate.
- ``foresight inspect-tree``: Inspect a pre-exported real multi-rollout Foresight tree.
- ``foresight benchmark``: Run 4-way Equal Token Cap (40k) benchmark on extracted Parquet features.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from foresight.ast_graph import ASTCallGraph, parse_python_file_summary
from foresight.config import BacktrackConfig, BenchmarkConfig, GatingConfig, ModelConfig
from foresight.explain import explain_decision
from foresight.features import (
    MAX_STEP_BUDGET,
    compute_issue_symbol_cosine,
    run_ruff_error_count,
    split_source_and_test_diff,
)
from foresight.tree_search import evaluate_pre_commit_gate

_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _parse_unified_diff_sections(unified_diff: str) -> list[dict[str, Any]]:
    """Parse a unified diff into per-file sections with structured hunks."""
    sections: list[dict[str, Any]] = []
    cur_sec: dict[str, Any] | None = None
    cur_hunk: dict[str, Any] | None = None

    for line in unified_diff.splitlines():
        if line.startswith("diff --git "):
            cur_sec = {"file": None, "old_file": None, "deleted": False, "hunks": []}
            sections.append(cur_sec)
            cur_hunk = None
            continue
        if line.startswith("--- "):
            if cur_sec is None:
                cur_sec = {"file": None, "old_file": None, "deleted": False, "hunks": []}
                sections.append(cur_sec)
            raw_old = line[4:].strip()
            if raw_old.startswith("a/"):
                raw_old = raw_old[2:]
            if raw_old != "/dev/null":
                cur_sec["old_file"] = raw_old.replace("\\", "/").lstrip("./")
            continue
        if line.startswith("+++ "):
            if cur_sec is None:
                cur_sec = {"file": None, "old_file": None, "deleted": False, "hunks": []}
                sections.append(cur_sec)
            raw_path = line[4:].strip()
            if raw_path.startswith("b/"):
                raw_path = raw_path[2:]
            if raw_path == "/dev/null":
                cur_sec["deleted"] = True
                cur_sec["file"] = cur_sec["old_file"]
            else:
                cur_sec["file"] = raw_path.replace("\\", "/").lstrip("./")
            cur_hunk = None
            continue
        m_hunk = _HUNK_HEADER_RE.match(line)
        if m_hunk:
            if cur_sec is None:
                continue
            cur_hunk = {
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
            cur_hunk = {
                "old_start": 1,
                "old_count": 0,
                "new_start": 1,
                "new_count": 0,
                "lines": [line],
            }
            cur_sec["hunks"].append(cur_hunk)
    return [s for s in sections if s["file"]]


def _apply_unified_diff_to_files(
    base_files: Mapping[str, str], unified_diff: str
) -> dict[str, str | None]:
    """Hunk-aware pure-Python unified diff applier returning patched file contents."""
    if not unified_diff.strip():
        return {}

    sections = _parse_unified_diff_sections(unified_diff)
    patched: dict[str, str | None] = {}

    for sec in sections:
        rel = str(sec["file"])
        if sec.get("deleted"):
            patched[rel] = None
            continue
        hunks = sec["hunks"]
        if not hunks:
            continue

        base = patched[rel] if rel in patched and patched[rel] is not None else base_files.get(rel, "")
        lines = base.splitlines()
        offset = 0
        for h in hunks:
            old_block = [hl[1:] for hl in h["lines"] if hl.startswith((" ", "-"))]
            new_block = [hl[1:] for hl in h["lines"] if hl.startswith((" ", "+"))]

            if not old_block:
                insert_at = max(
                    0, min(len(lines), (h["old_start"] - 1 if h["old_start"] > 0 else 0) + offset)
                )
                lines[insert_at:insert_at] = new_block
                offset += len(new_block)
                continue

            expected = max(0, (h["old_start"] - 1) + offset)
            match_idx: int | None = None

            search_offsets = [0]
            for d in range(1, 6):
                search_offsets.extend([d, -d])
            for d in search_offsets:
                cand = expected + d
                if 0 <= cand <= len(lines) - len(old_block):
                    if lines[cand : cand + len(old_block)] == old_block:
                        match_idx = cand
                        break

            if match_idx is None:
                for cand in range(0, len(lines) - len(old_block) + 1):
                    if lines[cand : cand + len(old_block)] == old_block:
                        match_idx = cand
                        break

            if match_idx is not None:
                lines[match_idx : match_idx + len(old_block)] = new_block
                offset += len(new_block) - len(old_block)
            else:
                insert_at = max(0, min(len(lines), expected))
                added_only = [hl[1:] for hl in h["lines"] if hl.startswith("+")]
                lines[insert_at:insert_at] = added_only
                offset += len(added_only)

        patched[rel] = "\n".join(lines) + ("\n" if lines else "")

    return patched


def _compute_ruff_errors(
    modified_sources: Mapping[str, str | None], syntax_error_count: int
) -> int:
    """Run ruff on patched Python sources in a temp dir, falling back to AST syntax errors."""
    py_updates = {k: v for k, v in modified_sources.items() if k.endswith(".py") and v is not None}
    if not py_updates:
        return 0
    if shutil.which("ruff") is None:
        return syntax_error_count
    with tempfile.TemporaryDirectory(prefix="foresight_cli_ruff_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        paths: list[Path] = []
        for rel, code in py_updates.items():
            p = tmp_root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(code or "", encoding="utf-8")
            paths.append(p)
        return max(syntax_error_count, run_ruff_error_count(paths, cwd=tmp_root))


def _cmd_eval_step(args: argparse.Namespace) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    diff_path = Path(args.diff)
    if not diff_path.exists():
        print(f"Error: diff file not found: {diff_path}", file=sys.stderr)
        return 2

    unified_diff = diff_path.read_text(encoding="utf-8", errors="ignore")
    diff_metrics = split_source_and_test_diff(unified_diff)

    repo_dir = Path(args.repo_dir).resolve()
    graph = ASTCallGraph.from_directory(repo_dir)

    touched_files = sorted(set(diff_metrics.source_files) | set(diff_metrics.test_files))
    base_files: dict[str, str] = {}
    for rel in touched_files:
        fpath = repo_dir / rel
        if fpath.exists():
            base_files[rel] = fpath.read_text(encoding="utf-8", errors="ignore")
        else:
            base_files[rel] = ""

    modified_sources = _apply_unified_diff_to_files(base_files, unified_diff)
    blast = graph.update_files(modified_sources)

    step_frac = (
        float(args.step_frac)
        if args.step_frac is not None
        else round(min(1.0, max(0, int(args.step_idx)) / float(MAX_STEP_BUDGET)), 4)
    )
    ruff_new_errors = _compute_ruff_errors(modified_sources, blast.syntax_error_count)
    issue_cos = compute_issue_symbol_cosine(
        args.issue_text, unified_diff, blast.touched_symbols
    )

    rec = {
        "step_frac": step_frac,
        "tokens_rem_frac": args.tokens_rem_frac,
        "prev_exit_code": args.prev_exit_code,
        "prev_test_pass_rate": args.prev_test_pass_rate,
        "prev_tests_ran": 1 if args.prev_tests_ran else 0,
        "prog_score": args.prog_score,
        "thrash_ratio_prev": args.thrash_ratio_prev,
        "source_diff_lines": diff_metrics.source_diff_lines,
        "test_diff_lines": diff_metrics.test_diff_lines,
        "ast_parse_ok": blast.ast_parse_ok,
        "call_graph_fan_in": blast.call_graph_fan_in,
        "cyclomatic_delta": blast.cyclomatic_delta,
        "ruff_new_errors": ruff_new_errors,
        "unrelated_file_scatter": diff_metrics.unrelated_file_scatter,
        "issue_symbol_cosine": issue_cos,
    }

    # Load trained model (.json PurePythonPRMEnsemble bundle or .pkl TabularPRMEnsemble)
    model_path = Path(args.model) if args.model else None
    if model_path and model_path.exists():
        if model_path.suffix.lower() == ".json":
            from foresight.pure_prm import PurePythonPRMEnsemble

            model: Any = PurePythonPRMEnsemble.load_bundle(model_path)["pre"]
        else:
            from foresight.model import TabularPRMEnsemble

            model = TabularPRMEnsemble.load(model_path)

        pred = model.predict_one(rec)
        v_pre = pred.value
        sigma = pred.sigma
        p_pass = pred.p_pass
        p_reg = pred.p_reg
    else:
        # Reference-free static heuristic fallback when no model checkpoint is supplied
        syntax_pen = 0.45 if blast.ast_parse_ok == 0 else 0.0
        bloat_pen = min(0.35, diff_metrics.source_diff_lines / 400.0)
        fan_pen = min(0.25, blast.call_graph_fan_in / 40.0)
        p_pass = round(max(0.05, 0.70 - syntax_pen - bloat_pen - 0.5 * fan_pen), 4)
        p_reg = round(min(0.95, 0.12 + syntax_pen + fan_pen + 0.5 * bloat_pen), 4)
        q_hyg = round(max(0.05, 1.0 - bloat_pen - syntax_pen), 4)
        cfg = ModelConfig()
        v_pre = round(p_pass - cfg.w_reg * p_reg + cfg.w_q * q_hyg, 4)
        sigma = round(0.05 + 0.02 * min(5, blast.call_graph_fan_in), 4)

    gate_cfg = GatingConfig(delta_veto=args.delta_veto, sigma_fork=args.sigma_fork)
    decision = evaluate_pre_commit_gate(
        v_pre=v_pre,
        v_post_prev=args.prev_v_post,
        sigma=sigma,
        budget_rem=args.budget_rem,
        cfg=gate_cfg,
    )
    broken_files = (
        [
            rel
            for rel, code in sorted(
                (k.replace("\\", "/").lstrip("./"), v) for k, v in modified_sources.items()
            )
            if rel.endswith(".py")
            and code is not None
            and not parse_python_file_summary(rel, code).parse_ok
        ]
        if blast.ast_parse_ok == 0
        else []
    )
    explanation = explain_decision(
        rec,
        {"p_pass": p_pass, "p_reg": p_reg, "sigma": sigma, "value": v_pre},
        decision.action,
        broken_files=broken_files,
        delta_veto=gate_cfg.delta_veto,
        sigma_fork=gate_cfg.sigma_fork,
    )

    payload: dict[str, Any] = {
        "decision": decision.action,
        "advantage": decision.advantage,
        "sigma": decision.sigma,
        "reason": decision.reason,
        "explanation": explanation,
        "p_pass": p_pass,
        "p_reg": p_reg,
        "v_pre": v_pre,
        "step_frac": step_frac,
        "ast_parse_ok": blast.ast_parse_ok,
        "call_graph_fan_in": blast.call_graph_fan_in,
        "cyclomatic_delta": blast.cyclomatic_delta,
        "ruff_new_errors": ruff_new_errors,
        "source_diff_lines": diff_metrics.source_diff_lines,
        "test_diff_lines": diff_metrics.test_diff_lines,
        "unrelated_file_scatter": diff_metrics.unrelated_file_scatter,
        "issue_symbol_cosine": issue_cos,
        "touched_symbols": list(blast.touched_symbols),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"[Foresight Gate] {decision.action} | dV={decision.advantage:+.3f} | sigma={sigma:.3f}")
        print(
            f"  p_pass={p_pass:.2%}  p_reg={p_reg:.2%}  fan_in={blast.call_graph_fan_in}  "
            f"src_lines={diff_metrics.source_diff_lines}  test_lines={diff_metrics.test_diff_lines}"
        )
        print(f"  {decision.reason}")
        for sentence in explanation:
            print(f"  - {sentence}")
    return 0


def _cmd_inspect_tree(args: argparse.Namespace) -> int:
    artifacts_path = Path(args.artifacts_dir) / "trajectories.json"
    if not artifacts_path.exists():
        print(f"Error: exported trajectories not found at {artifacts_path}", file=sys.stderr)
        return 2
    data = json.loads(artifacts_path.read_text(encoding="utf-8"))
    trees = data.get("trajectories", [])
    if args.instance_id:
        trees = [t for t in trees if t.get("instance_id") == args.instance_id]
        if not trees:
            print(f"Error: instance_id '{args.instance_id}' not found.", file=sys.stderr)
            return 2

    if args.json:
        print(json.dumps(trees, indent=2))
    else:
        for t in trees:
            print(
                f"{t['instance_id']} ({t['repo']}) | rollouts={t['num_rollouts']} | "
                f"nodes={len(t['nodes'])} | golden_resolved={t.get('has_resolved_rollout')}"
            )
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    """Run 4-way benchmark using IN-SAMPLE fits on ``args.features``.

    Warning (D-12): fits TabularPRMEnsemble on all records and predicts on the same
    records (in-sample). Use ``scripts/run_exp0b_benchmark.py`` for strict out-of-fold
    LORO evaluation.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from foresight.baselines import evaluate_four_way_benchmark
    from foresight.model import TabularPRMEnsemble
    from foresight.store import TrajectoryStore

    parquet_path = Path(args.features)
    if not parquet_path.exists():
        print(f"Error: features Parquet not found: {parquet_path}", file=sys.stderr)
        return 2

    print(
        "[Warning] `foresight benchmark` fits and evaluates in-sample; "
        "use `scripts/run_exp0b_benchmark.py` for strict out-of-fold LORO evaluation.",
        file=sys.stderr,
    )

    records = TrajectoryStore.read_features_parquet(parquet_path)
    pre_model = TabularPRMEnsemble(mode="pre").fit(records)
    post_model = TabularPRMEnsemble(mode="post").fit(records)
    pre_preds = pre_model.predict_batch(records)
    post_preds = post_model.predict_batch(records)

    res = evaluate_four_way_benchmark(
        records,
        pre_preds,
        post_preds,
        gating_cfg=GatingConfig(),
        backtrack_cfg=BacktrackConfig(),
        bench_cfg=BenchmarkConfig(token_budget=args.token_budget, compute_env="local_cpu"),
    )
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    if args.json:
        print(json.dumps(res["summaries"], indent=2))
    else:
        print(
            f"4-Way Equal Token Cap Benchmark (in-sample; budget={args.token_budget:.0f}, "
            f"issues={res['num_issues']}):"
        )
        for name, s in res["summaries"].items():
            print(
                f"  {name:24s} | clean_pass={s['clean_pass_rate']:.2%} | "
                f"reg={s['regression_rate']:.2%} | mean_tokens={s['mean_tokens_used']:.0f}"
            )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="foresight",
        description="Execution-Grounded Foresight Engine CLI middleware for AI coding agents.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    default_gating = GatingConfig()

    p_eval = sub.add_parser("eval-step", help="Evaluate a proposed diff with AST + PRM gate.")
    p_eval.add_argument("--diff", required=True, help="Path to unified diff file.")
    p_eval.add_argument("--repo-dir", default=".", help="Repository checkout directory.")
    p_eval.add_argument(
        "--model",
        default="",
        help="Optional path to PRM weights (.json PurePythonPRMEnsemble bundle or .pkl TabularPRMEnsemble).",
    )
    p_eval.add_argument(
        "--issue-text",
        default="",
        help="Issue description text used to compute issue_symbol_cosine (default: '').",
    )
    p_eval.add_argument(
        "--step-idx",
        type=int,
        default=1,
        help="1-based agent step index used with MAX_STEP_BUDGET to compute step_frac (default: 1).",
    )
    p_eval.add_argument(
        "--step-frac",
        type=float,
        default=None,
        help="Optional explicit step_frac override; defaults to min(1.0, step_idx / MAX_STEP_BUDGET).",
    )
    p_eval.add_argument(
        "--tokens-rem-frac",
        type=float,
        default=0.75,
        help="Fraction of token budget remaining (default: 0.75).",
    )
    p_eval.add_argument(
        "--prev-exit-code",
        type=int,
        default=0,
        help="Exit code of previous command/test run (default: 0).",
    )
    p_eval.add_argument(
        "--prev-test-pass-rate",
        type=float,
        default=0.0,
        help="Previous step test pass rate in [0, 1] (default: 0.0).",
    )
    p_eval.add_argument(
        "--prev-tests-ran",
        type=int,
        default=0,
        help="Whether tests ran in the previous step: 0 or 1 (default: 0).",
    )
    p_eval.add_argument(
        "--prev-v-post",
        type=float,
        default=0.45,
        help="Previous post-execution scalar value V_post(s_{t-1}) (default: 0.45).",
    )
    p_eval.add_argument("--budget-rem", type=float, default=30000.0)
    p_eval.add_argument(
        "--delta-veto",
        type=float,
        default=default_gating.delta_veto,
        help="Pre-commit veto advantage threshold (default: GatingConfig().delta_veto).",
    )
    p_eval.add_argument(
        "--sigma-fork",
        type=float,
        default=default_gating.sigma_fork,
        help="Pre-commit fork uncertainty threshold (default: GatingConfig().sigma_fork).",
    )
    p_eval.add_argument("--prog-score", type=float, default=1.0)
    p_eval.add_argument("--thrash-ratio-prev", type=float, default=0.0)
    p_eval.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_eval.set_defaults(func=_cmd_eval_step)

    p_tree = sub.add_parser("inspect-tree", help="Inspect exported real Foresight trees.")
    p_tree.add_argument("--artifacts-dir", default="artifacts", help="Artifacts directory.")
    p_tree.add_argument("--instance-id", default="", help="Optional SWE-bench instance_id filter.")
    p_tree.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_tree.set_defaults(func=_cmd_inspect_tree)

    p_bench = sub.add_parser(
        "benchmark",
        help="Run Equal Token Cap (40k) 4-way benchmark on Parquet (in-sample; see scripts/run_exp0b_benchmark.py for LORO OOF).",
    )
    p_bench.add_argument("--features", required=True, help="Path to extracted features Parquet.")
    p_bench.add_argument("--token-budget", type=float, default=40000.0)
    p_bench.add_argument("--out", default="", help="Optional JSON output path.")
    p_bench.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_bench.set_defaults(func=_cmd_benchmark)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
