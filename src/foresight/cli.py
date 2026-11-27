"""Drop-in `foresight` CLI middleware.

Exposes:
- ``foresight eval-step``: Evaluate a proposed unified diff against AST blast radius & PRM gate.
- ``foresight inspect-tree``: Inspect a pre-exported real multi-rollout Foresight tree.
- ``foresight benchmark``: Run 4-way matched-token-budget benchmark on extracted Parquet features.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from foresight.ast_graph import ASTCallGraph
from foresight.config import BacktrackConfig, BenchmarkConfig, GatingConfig, ModelConfig
from foresight.features import split_source_and_test_diff
from foresight.tree_search import evaluate_pre_commit_gate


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

    modified_sources: dict[str, str | None] = {}
    for rel in diff_metrics.source_files:
        fpath = repo_dir / rel
        if fpath.exists():
            modified_sources[rel] = fpath.read_text(encoding="utf-8", errors="ignore")

    blast = graph.update_files(modified_sources)

    # Load trained model if provided, otherwise derive conservative static risk score
    if args.model and Path(args.model).exists():
        from foresight.model import TabularPRMEnsemble

        model = TabularPRMEnsemble.load(Path(args.model))
        rec = {
            "step_frac": args.step_frac,
            "tokens_rem_frac": args.tokens_rem_frac,
            "prev_exit_code": args.prev_exit_code,
            "prev_test_pass_rate": args.prev_test_pass_rate,
            "prev_tests_ran": 1 if args.prev_test_pass_rate > 0 else 0,
            "prog_score": args.prog_score,
            "thrash_ratio_prev": args.thrash_ratio_prev,
            "source_diff_lines": diff_metrics.source_diff_lines,
            "test_diff_lines": diff_metrics.test_diff_lines,
            "ast_parse_ok": blast.ast_parse_ok,
            "call_graph_fan_in": blast.call_graph_fan_in,
            "cyclomatic_delta": blast.cyclomatic_delta,
            "ruff_new_errors": 0,
            "unrelated_file_scatter": diff_metrics.unrelated_file_scatter,
            "issue_symbol_cosine": 0.25,
        }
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

    payload: dict[str, Any] = {
        "decision": decision.action,
        "advantage": decision.advantage,
        "sigma": decision.sigma,
        "reason": decision.reason,
        "p_pass": p_pass,
        "p_reg": p_reg,
        "v_pre": v_pre,
        "ast_parse_ok": blast.ast_parse_ok,
        "call_graph_fan_in": blast.call_graph_fan_in,
        "cyclomatic_delta": blast.cyclomatic_delta,
        "source_diff_lines": diff_metrics.source_diff_lines,
        "test_diff_lines": diff_metrics.test_diff_lines,
        "unrelated_file_scatter": diff_metrics.unrelated_file_scatter,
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
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from foresight.baselines import evaluate_four_way_benchmark
    from foresight.model import TabularPRMEnsemble
    from foresight.store import TrajectoryStore

    parquet_path = Path(args.features)
    if not parquet_path.exists():
        print(f"Error: features Parquet not found: {parquet_path}", file=sys.stderr)
        return 2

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
        print(f"4-Way Matched-Token Benchmark (budget={args.token_budget:.0f}, issues={res['num_issues']}):")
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

    p_eval = sub.add_parser("eval-step", help="Evaluate a proposed diff with AST + PRM gate.")
    p_eval.add_argument("--diff", required=True, help="Path to unified diff file.")
    p_eval.add_argument("--repo-dir", default=".", help="Repository checkout directory.")
    p_eval.add_argument("--model", default="", help="Optional path to pickled TabularPRMEnsemble.")
    p_eval.add_argument("--prev-v-post", type=float, default=0.35)
    p_eval.add_argument("--budget-rem", type=float, default=30000.0)
    p_eval.add_argument("--delta-veto", type=float, default=0.08)
    p_eval.add_argument("--sigma-fork", type=float, default=0.12)
    p_eval.add_argument("--step-frac", type=float, default=0.3)
    p_eval.add_argument("--tokens-rem-frac", type=float, default=0.7)
    p_eval.add_argument("--prev-exit-code", type=int, default=0)
    p_eval.add_argument("--prev-test-pass-rate", type=float, default=0.5)
    p_eval.add_argument("--prog-score", type=float, default=1.0)
    p_eval.add_argument("--thrash-ratio-prev", type=float, default=0.0)
    p_eval.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_eval.set_defaults(func=_cmd_eval_step)

    p_tree = sub.add_parser("inspect-tree", help="Inspect exported real Foresight trees.")
    p_tree.add_argument("--artifacts-dir", default="artifacts", help="Artifacts directory.")
    p_tree.add_argument("--instance-id", default="", help="Optional SWE-bench instance_id filter.")
    p_tree.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_tree.set_defaults(func=_cmd_inspect_tree)

    p_bench = sub.add_parser("benchmark", help="Run matched-token 4-way benchmark on Parquet.")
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
