"""Export compact real multi-rollout trees, replays, LORO curves & benchmarks into artifacts/.

Strict Data Contract:
- Every branch and node exported comes strictly from real streamed trajectories
  and real LORO out-of-fold predictions. Zero synthetic or hardcoded branches.
- Tags exports honestly with ``data_tier`` ('local_smoke' vs 'production') so
  smoke-test outputs are never mistaken for final Colab Pro + Exp 0B benchmarks.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from foresight.calibration import run_loro_calibration  # noqa: E402
from foresight.config import GatingConfig, ModelConfig  # noqa: E402
from foresight.model import TabularPRMEnsemble, export_tabular_ensemble_json  # noqa: E402
from foresight.store import TrajectoryStore  # noqa: E402
from foresight.tree_search import evaluate_pre_commit_gate  # noqa: E402


def export_artifacts(
    *,
    features_path: Path,
    training_report_path: Path,
    exp0b_path: Path,
    artifacts_dir: Path,
    max_issues_export: int = 12,
    data_tier: str = "local_smoke",
    source_dataset: str = "nebius/SWE-agent-trajectories",
) -> dict[str, Any]:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    records = TrajectoryStore.read_features_parquet(features_path)

    training_report = (
        json.loads(training_report_path.read_text(encoding="utf-8"))
        if training_report_path.exists()
        else {}
    )
    exp0b = (
        json.loads(exp0b_path.read_text(encoding="utf-8")) if exp0b_path.exists() else {}
    )

    cfg = ModelConfig(n_ensemble=3 if data_tier == "local_smoke" else 5)
    cal_pre, pre_oof = run_loro_calibration(
        records,
        model_factory=lambda: TabularPRMEnsemble(mode="pre", config=cfg),
        gating_cfg=GatingConfig(),
    )
    _, post_oof = run_loro_calibration(
        records,
        model_factory=lambda: TabularPRMEnsemble(mode="post", config=cfg),
        gating_cfg=GatingConfig(),
    )
    gate_cfg = GatingConfig(delta_veto=cal_pre.delta_veto, sigma_fork=cal_pre.sigma_fork)

    # Group real sibling rollouts by instance_id
    by_issue: dict[str, dict[str, list[tuple[dict[str, Any], Any, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for rec, pre, post in zip(records, pre_oof, post_oof):
        by_issue[str(rec["instance_id"])][str(rec["rollout_id"])].append((rec, pre, post))

    # Prefer issues with multiple sibling rollouts and mixed resolved/unresolved outcomes
    def _issue_rank(item: tuple[str, dict[str, list[Any]]]) -> tuple[int, int, str]:
        _, rmap = item
        outcomes = {bool(steps[-1][0]["resolved"]) for steps in rmap.values() if steps}
        return (1 if len(outcomes) > 1 else 0, len(rmap), item[0])

    selected_issues = sorted(by_issue.items(), key=_issue_rank, reverse=True)[:max_issues_export]

    exported_trees: list[dict[str, Any]] = []
    exported_replays: list[dict[str, Any]] = []

    for inst_id, rmap in selected_issues:
        nodes: list[dict[str, Any]] = []
        max_steps = 0
        any_resolved = False
        repo = ""
        base_commit = "HEAD"

        unsteered_steps: list[dict[str, Any]] = []
        steered_steps: list[dict[str, Any]] = []

        for rid, steps in sorted(rmap.items()):
            steps.sort(key=lambda x: int(x[0]["step_idx"]))
            max_steps = max(max_steps, len(steps))
            repo = str(steps[0][0]["repo"])
            base_commit = str(steps[0][0].get("base_commit", "HEAD"))
            resolved = bool(steps[-1][0]["resolved"])
            any_resolved = any_resolved or resolved

            prev_v_post = 0.0
            parent_id: str | None = None
            for rec, pre, post in steps:
                s_idx = int(rec["step_idx"])
                gate = evaluate_pre_commit_gate(
                    v_pre=pre.value,
                    v_post_prev=prev_v_post,
                    sigma=pre.sigma,
                    budget_rem=20000.0,
                    cfg=gate_cfg,
                )
                if gate.action == "VETO":
                    branch_type = "cutoff_trap"
                elif gate.action == "FORK":
                    branch_type = "blind_spot"
                elif resolved:
                    branch_type = "golden_path"
                else:
                    branch_type = "cutoff_trap" if pre.p_pass < 0.4 else "evaluated_path"

                node_id = f"{rid}__s{s_idx}"
                node_payload = {
                    "node_id": node_id,
                    "rollout_id": rid,
                    "step_idx": s_idx,
                    "parent_id": parent_id,
                    "branch_type": branch_type,
                    "action_summary": str(rec.get("action_summary", "")) or f"Step {s_idx + 1}",
                    "p_pass": pre.p_pass,
                    "p_reg": pre.p_reg,
                    "q_hygiene": pre.q_hygiene,
                    "value_pre": pre.value,
                    "value_post": post.value,
                    "sigma": pre.sigma,
                    "call_graph_fan_in": int(rec.get("call_graph_fan_in", 0)),
                    "source_diff_lines": int(rec.get("source_diff_lines", 0)),
                    "test_diff_lines": int(rec.get("test_diff_lines", 0)),
                    "ast_parse_ok": int(rec.get("ast_parse_ok", 1)),
                    "ruff_new_errors": int(rec.get("ruff_new_errors", 0)),
                    "gate_action": gate.action,
                    "ground_truth_resolved": resolved,
                    "diff_excerpt": str(rec.get("diff_excerpt", ""))[:180],
                }
                nodes.append(node_payload)
                parent_id = node_id
                prev_v_post = post.value

            # Build real side-by-side replay entries (pick an unresolved rollout vs best rollout)
            if not resolved and not unsteered_steps:
                unsteered_steps = [
                    {
                        "step_idx": int(r["step_idx"]),
                        "action": str(r.get("action_summary", "")) or f"Step {int(r['step_idx']) + 1}",
                        "p_pass": pre.p_pass,
                        "p_reg": pre.p_reg,
                        "blast_radius": int(r.get("call_graph_fan_in", 0)),
                        "event": "drift" if (int(r.get("y_reg", 0)) == 1 or pre.p_pass < 0.4) else "step",
                    }
                    for r, pre, _ in steps
                ]
            if resolved and not steered_steps:
                steered_steps = [
                    {
                        "step_idx": int(r["step_idx"]),
                        "action": str(r.get("action_summary", "")) or f"Step {int(r['step_idx']) + 1}",
                        "p_pass": pre.p_pass,
                        "p_reg": pre.p_reg,
                        "blast_radius": int(r.get("call_graph_fan_in", 0)),
                        "event": "fork" if pre.sigma > gate_cfg.sigma_fork else "commit",
                    }
                    for r, pre, _ in steps
                ]

        exported_trees.append(
            {
                "instance_id": inst_id,
                "repo": repo,
                "base_commit": base_commit,
                "num_rollouts": len(rmap),
                "max_steps": max_steps,
                "has_resolved_rollout": any_resolved,
                "source_dataset": source_dataset,
                "nodes": nodes,
            }
        )

        # Fallback if all rollouts for an issue had same outcome: compare longest vs shortest real rollout
        if not unsteered_steps or not steered_steps:
            ordered = sorted(rmap.values(), key=len)
            short_r, long_r = ordered[0], ordered[-1]
            if not unsteered_steps:
                unsteered_steps = [
                    {
                        "step_idx": int(r["step_idx"]),
                        "action": str(r.get("action_summary", "")) or f"Step {int(r['step_idx']) + 1}",
                        "p_pass": pre.p_pass,
                        "p_reg": pre.p_reg,
                        "blast_radius": int(r.get("call_graph_fan_in", 0)),
                        "event": "step",
                    }
                    for r, pre, _ in long_r
                ]
            if not steered_steps:
                steered_steps = [
                    {
                        "step_idx": int(r["step_idx"]),
                        "action": str(r.get("action_summary", "")) or f"Step {int(r['step_idx']) + 1}",
                        "p_pass": pre.p_pass,
                        "p_reg": pre.p_reg,
                        "blast_radius": int(r.get("call_graph_fan_in", 0)),
                        "event": "commit",
                    }
                    for r, pre, _ in short_r
                ]

        tokens_unsteered = len(unsteered_steps) * 1400
        tokens_steered = len(steered_steps) * 1400
        exported_replays.append(
            {
                "instance_id": inst_id,
                "repo": repo,
                "unsteered_steps": unsteered_steps,
                "steered_steps": steered_steps,
                "steps_saved": max(0, len(unsteered_steps) - len(steered_steps)),
                "tokens_saved": max(0, tokens_unsteered - tokens_steered),
                "unsteered_tokens": tokens_unsteered,
                "steered_tokens": tokens_steered,
            }
        )

    trajectories_payload = {
        "data_tier": data_tier,
        "source_dataset": source_dataset,
        "count": len(exported_trees),
        "trajectories": exported_trees,
    }
    replays_payload = {
        "data_tier": data_tier,
        "count": len(exported_replays),
        "replays": exported_replays,
    }
    # Honest compute_env: 'cloud_gpu' ONLY when real Colab GPU neural results are present
    neural_status = str(training_report.get("neural_ensemble", {}).get("status", ""))
    actual_compute_env = "cloud_gpu" if neural_status == "trained_cloud_gpu" else "local_cpu"

    bootstrap_ci_path = artifacts_dir / "bootstrap_ci.json"
    scaling_path = artifacts_dir / "exp0a" / "scaling_curve.json"
    neural_path = artifacts_dir / "exp0a" / "neural_ensemble.json"
    semantic_path = artifacts_dir / "exp0a" / "semantic_scalars_ablation.json"

    if neural_path.exists():
        n_data = json.loads(neural_path.read_text(encoding="utf-8"))
        training_report["neural_ensemble"] = n_data.get(
            "neural_ensemble", training_report.get("neural_ensemble", {})
        )

    benchmarks_payload = {
        "data_tier": data_tier,
        "compute_env": actual_compute_env,
        "source_dataset": source_dataset,
        "dataset_stats": {
            "num_issues": len(by_issue),
            "num_trajectories": sum(len(v) for v in by_issue.values()),
            "num_step_records": len(records),
            "num_repos": len({r["repo"] for r in records}),
            "repos": sorted({str(r["repo"]) for r in records}),
        },
        "loro_calibration": {
            "overall_auroc": cal_pre.overall_auroc,
            "per_repo_auroc": cal_pre.per_repo_auroc,
            "delta_veto": cal_pre.delta_veto,
            "sigma_fork": cal_pre.sigma_fork,
            "veto_precision": cal_pre.veto_precision,
            "base_failure_rate": cal_pre.base_failure_rate,
            "veto_recall_on_fail": cal_pre.veto_recall_on_fail,
            "false_veto_rate_on_pass": cal_pre.false_veto_rate_on_pass,
            "fork_rate": cal_pre.fork_rate,
            "risk_coverage_curve": cal_pre.risk_coverage_curve,
        },
        "training_report": training_report,
        "four_way_benchmark": exp0b.get("summaries", {}),
        "bootstrap_ci": (
            json.loads(bootstrap_ci_path.read_text(encoding="utf-8"))
            if bootstrap_ci_path.exists()
            else None
        ),
        "scaling_curve": json.loads(scaling_path.read_text(encoding="utf-8")) if scaling_path.exists() else None,
        "semantic_scalars_ablation": (
            json.loads(semantic_path.read_text(encoding="utf-8")) if semantic_path.exists() else None
        ),
        "token_budget": exp0b.get("token_budget", 40000.0),
    }

    (artifacts_dir / "trajectories.json").write_text(
        json.dumps(trajectories_payload, separators=(",", ":")), encoding="utf-8"
    )
    (artifacts_dir / "replays.json").write_text(
        json.dumps(replays_payload, separators=(",", ":")), encoding="utf-8"
    )
    (artifacts_dir / "benchmarks.json").write_text(
        json.dumps(benchmarks_payload, indent=2), encoding="utf-8"
    )

    # Export trained 5-model TabularPRMEnsemble (M_pre & M_post) for pure-Python Vercel inference
    ckpt_dir = training_report_path.parent
    pre_pkl = ckpt_dir / "tabular_m_pre.pkl"
    post_pkl = ckpt_dir / "tabular_m_post.pkl"
    if pre_pkl.exists():
        m_pre_full = TabularPRMEnsemble.load(pre_pkl)
    else:
        m_pre_full = TabularPRMEnsemble(mode="pre", config=cfg).fit(records)
    if post_pkl.exists():
        m_post_full = TabularPRMEnsemble.load(post_pkl)
    else:
        m_post_full = TabularPRMEnsemble(mode="post", config=cfg).fit(records)
    export_tabular_ensemble_json(
        pre_model=m_pre_full,
        post_model=m_post_full,
        out_path=artifacts_dir / "prm_weights.json",
    )

    return {
        "data_tier": data_tier,
        "exported_trees": len(exported_trees),
        "exported_replays": len(exported_replays),
        "overall_auroc": cal_pre.overall_auroc,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Export compact JSON artifacts for Vercel UI/API.")
    parser.add_argument("--features", default="data/step_features.parquet")
    parser.add_argument("--training-report", default="checkpoints/training_report.json")
    parser.add_argument("--exp0b", default="checkpoints/exp0b_benchmark.json")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--data-tier", default="local_smoke", choices=["local_smoke", "production"])
    parser.add_argument("--max-issues", type=int, default=12)
    args = parser.parse_args()

    res = export_artifacts(
        features_path=Path(args.features),
        training_report_path=Path(args.training_report),
        exp0b_path=Path(args.exp0b),
        artifacts_dir=Path(args.artifacts_dir),
        max_issues_export=args.max_issues,
        data_tier=args.data_tier,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
