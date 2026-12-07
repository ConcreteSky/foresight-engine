"""Equal Token Cap (40k) 4-way evaluation baselines & Foresight Tree Search policy.

Evaluates four policies on identical multi-rollout issue bundles under the exact
same total token cap (40k tokens):
1. Strong Heuristic Baseline (repro-first + ruff/diff-bloat guard + regression backtrack)
2. Equal Token Cap (40k) Best-of-N (unsteered parallel rollouts capped at 40k tokens)
3. Depth-1 PRM (Pre-Commit M_pre gate only; no backtracking tree, no worktree forking)
4. Full Uncertainty-Gated Foresight Tree Search (M_pre + M_post additive backtrack + 2-worktree fork)
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

from foresight.config import BacktrackConfig, BenchmarkConfig, GatingConfig
from foresight.model import ForesightPrediction
from foresight.tree_search import ForesightTreeController, SearchNode


@dataclass(frozen=True)
class PolicyIssueOutcome:
    """Outcome of running a single policy on one held-out issue."""

    instance_id: str
    repo: str
    policy: str
    resolved: bool
    had_regression: bool
    tokens_used: float
    steps_taken: int
    vetoes: int
    forks: int
    backtracks: int
    selected_rollout_id: str


@dataclass(frozen=True)
class PolicySummary:
    """Aggregated matched-compute metrics for a single policy."""

    policy: str
    num_issues: int
    clean_pass_rate: float
    raw_pass_rate: float
    regression_rate: float
    mean_tokens_used: float
    mean_steps: float
    total_vetoes: int
    total_forks: int
    total_backtracks: int


def _group_issue_rollouts(
    records: Sequence[dict[str, Any]],
    pre_preds: Sequence[ForesightPrediction],
    post_preds: Sequence[ForesightPrediction],
) -> dict[str, dict[str, list[tuple[dict[str, Any], ForesightPrediction, ForesightPrediction]]]]:
    grouped: dict[
        str, dict[str, list[tuple[dict[str, Any], ForesightPrediction, ForesightPrediction]]]
    ] = defaultdict(lambda: defaultdict(list))
    for rec, pre, post in zip(records, pre_preds, post_preds):
        grouped[str(rec["instance_id"])][str(rec["rollout_id"])].append((rec, pre, post))
    for inst in grouped:
        for rid in grouped[inst]:
            grouped[inst][rid].sort(key=lambda item: int(item[0]["step_idx"]))
    return grouped


def _step_tokens(rec: dict[str, Any]) -> float:
    """Return real per-step token cost from logged/estimated step_tokens (fallback 1400.0 if absent)."""
    val = rec.get("step_tokens")
    if val is not None:
        try:
            fval = float(val)
            if fval > 0:
                return fval
        except (TypeError, ValueError):
            pass
    return 1400.0


def _rollout_tokens(steps: Sequence[tuple[dict[str, Any], Any, Any]]) -> float:
    return float(sum(_step_tokens(r) for r, _, _ in steps)) if steps else 1400.0


def _rollout_has_regression(steps: Sequence[tuple[dict[str, Any], Any, Any]]) -> bool:
    return any(int(r.get("y_reg", 0)) == 1 for r, _, _ in steps)


def _rollout_resolved(steps: Sequence[tuple[dict[str, Any], Any, Any]]) -> bool:
    return bool(steps and steps[-1][0].get("resolved", False))


def run_matched_token_best_of_n(
    instance_id: str,
    rollouts: dict[str, list[tuple[dict[str, Any], ForesightPrediction, ForesightPrediction]]],
    bench_cfg: BenchmarkConfig,
) -> PolicyIssueOutcome:
    """Unsteered parallel rollouts within the fixed token budget, picking best final test pass."""
    rids = sorted(rollouts.keys())
    budget = bench_cfg.token_budget
    used = 0.0
    total_steps = 0
    best_rid = rids[0]
    best_score = -1e9
    repo = str(rollouts[rids[0]][0][0]["repo"])

    for rid in rids:
        steps = rollouts[rid]
        cost = _rollout_tokens(steps)
        if used > 0 and used + cost > budget:
            break
        used += cost
        total_steps += len(steps)
        # Unsteered selector uses observable test pass rate and exit code
        last_rec = steps[-1][0]
        obs_score = float(last_rec.get("prev_test_pass_rate", 0.0)) + (
            0.5 if int(last_rec.get("post_exit_code", 1)) == 0 else -0.2
        )
        if obs_score > best_score:
            best_score = obs_score
            best_rid = rid

    chosen = rollouts[best_rid]
    return PolicyIssueOutcome(
        instance_id=instance_id,
        repo=repo,
        policy="matched_token_best_of_n",
        resolved=_rollout_resolved(chosen),
        had_regression=_rollout_has_regression(chosen),
        tokens_used=round(used, 1),
        steps_taken=total_steps,
        vetoes=0,
        forks=0,
        backtracks=0,
        selected_rollout_id=best_rid,
    )


def run_strong_heuristic_baseline(
    instance_id: str,
    rollouts: dict[str, list[tuple[dict[str, Any], ForesightPrediction, ForesightPrediction]]],
    bench_cfg: BenchmarkConfig,
) -> PolicyIssueOutcome:
    """Repro-first + ruff/diff-bloat guard + auto-backtrack on test regression."""
    rids = sorted(rollouts.keys())
    budget = bench_cfg.token_budget
    used = 0.0
    total_steps = 0
    vetoes = 0
    backtracks = 0
    repo = str(rollouts[rids[0]][0][0]["repo"])
    chosen_rid = rids[0]

    for rid in rids:
        steps = rollouts[rid]
        aborted = False
        for rec, _, _ in steps:
            scost = _step_tokens(rec)
            if used + scost > budget:
                aborted = True
                break
            # Heuristic bloat / lint guard (does NOT penalize test_diff_lines)
            if (
                int(rec.get("ast_parse_ok", 1)) == 0
                or int(rec.get("ruff_new_errors", 0)) >= 3
                or int(rec.get("source_diff_lines", 0)) > 160
            ):
                vetoes += 1
                used += round(0.35 * scost, 1)
                aborted = True
                break
            used += scost
            total_steps += 1
            if int(rec.get("delta_tests_failed", 0)) > 0:
                backtracks += 1
                used += round(0.85 * scost, 1)
                aborted = True
                break
        chosen_rid = rid
        if not aborted:
            break

    chosen = rollouts[chosen_rid]
    return PolicyIssueOutcome(
        instance_id=instance_id,
        repo=repo,
        policy="strong_heuristic",
        resolved=_rollout_resolved(chosen),
        had_regression=_rollout_has_regression(chosen),
        tokens_used=round(used, 1),
        steps_taken=total_steps,
        vetoes=vetoes,
        forks=0,
        backtracks=backtracks,
        selected_rollout_id=chosen_rid,
    )


def run_depth1_prm_baseline(
    instance_id: str,
    rollouts: dict[str, list[tuple[dict[str, Any], ForesightPrediction, ForesightPrediction]]],
    gating_cfg: GatingConfig,
    bench_cfg: BenchmarkConfig,
) -> PolicyIssueOutcome:
    """Pre-Commit M_pre gate only (no backtracking tree, no worktree forking)."""
    rids = sorted(rollouts.keys())
    budget = bench_cfg.token_budget
    used = 0.0
    total_steps = 0
    vetoes = 0
    repo = str(rollouts[rids[0]][0][0]["repo"])
    best_rid = rids[0]
    best_v = -1e9

    for rid in rids:
        steps = rollouts[rid]
        v_prev = 0.0
        aborted = False
        for idx, (rec, pre, _) in enumerate(steps):
            scost = _step_tokens(rec)
            if used + scost > budget:
                aborted = True
                break
            adv = pre.value - v_prev
            if idx > 0 and adv <= -gating_cfg.delta_veto and pre.sigma <= gating_cfg.sigma_fork:
                vetoes += 1
                used += round(0.32 * scost, 1)  # re-propose cost without execution
                aborted = True
                break
            used += scost
            total_steps += 1
            v_prev = pre.value
        if v_prev > best_v:
            best_v = v_prev
            best_rid = rid
        if not aborted and steps[-1][1].p_pass >= 0.65:
            best_rid = rid
            break

    chosen = rollouts[best_rid]
    return PolicyIssueOutcome(
        instance_id=instance_id,
        repo=repo,
        policy="depth1_prm",
        resolved=_rollout_resolved(chosen),
        had_regression=_rollout_has_regression(chosen),
        tokens_used=round(used, 1),
        steps_taken=total_steps,
        vetoes=vetoes,
        forks=0,
        backtracks=0,
        selected_rollout_id=best_rid,
    )


def run_full_foresight_tree_search(
    instance_id: str,
    rollouts: dict[str, list[tuple[dict[str, Any], ForesightPrediction, ForesightPrediction]]],
    gating_cfg: GatingConfig,
    backtrack_cfg: BacktrackConfig,
    bench_cfg: BenchmarkConfig,
) -> PolicyIssueOutcome:
    """Full Uncertainty-Gated Foresight Tree Search (M_pre + M_post backtrack + 2-worktree fork).

    Fixes FORK token double-charging: when a Blind-Spot fork selects the sibling branch,
    execution continues seamlessly on that sibling from ``s_idx + 1`` (paying only the
    incremental fork cost once) and enforces ``gating_cfg.max_forks_per_issue``.
    """
    rids = sorted(rollouts.keys())
    repo = str(rollouts[rids[0]][0][0]["repo"])
    ctrl = ForesightTreeController(
        gating_cfg=gating_cfg,
        backtrack_cfg=backtrack_cfg,
        token_budget=bench_cfg.token_budget,
    )

    total_steps = 0
    best_rid = rids[0]
    best_final_v = -1e9
    explored: set[str] = set()
    # Queue of (rollout_id, start_step_idx, initial_v_prev)
    queue: list[tuple[str, int, float]] = [(r, 0, 0.0) for r in rids]

    while queue and ctrl.budget_rem >= 1400.0:
        rid, start_idx, v_prev = queue.pop(0)
        if rid in explored:
            continue
        explored.add(rid)
        steps = rollouts[rid]
        parent_id: str | None = None
        aborted = False

        for s_idx in range(start_idx, len(steps)):
            rec, pre, post = steps[s_idx]
            scost = _step_tokens(rec)
            if ctrl.budget_rem < scost:
                aborted = True
                break

            # Enforce per-issue fork cap so Blind-Spot forking stays selective
            # Note (D-11): gate_proposed_action increments ctrl.total_vetoes on all steps
            # (including s_idx == 0), while `if s_idx > 0` below skips acting/charging on step-0 vetoes.
            effective_sigma = pre.sigma if ctrl.total_forks < gating_cfg.max_forks_per_issue else 0.0
            gate = ctrl.gate_proposed_action(
                v_pre=pre.value, v_post_prev=v_prev, sigma=effective_sigma
            )
            if s_idx > 0 and gate.action == "VETO":
                ctrl.budget_rem = max(0.0, ctrl.budget_rem - round(0.32 * scost, 1))
                aborted = True
                break

            if gate.action == "FORK":
                # Pick next unexplored sibling branch to probe in parallel isolated worktree
                next_sib = next((r for r in rids if r not in explored and r != rid), None)
                if next_sib is not None:
                    sib_steps = rollouts[next_sib]
                    probe_idx = min(s_idx, len(sib_steps) - 1)
                    sib_post = sib_steps[probe_idx][2]
                    if sib_post.value > post.value:
                        # Switch seamlessly to winning sibling starting at probe_idx + 1 (no double-charge!)
                        queue.insert(0, (next_sib, probe_idx + 1, sib_post.value))
                        if sib_post.value > best_final_v:
                            best_final_v = sib_post.value
                            best_rid = next_sib
                        aborted = True
                        break

            ctrl.budget_rem = max(0.0, ctrl.budget_rem - scost)
            total_steps += 1
            node = SearchNode(
                node_id=f"{rid}_s{s_idx}",
                step_idx=s_idx,
                parent_id=parent_id,
                v_post=post.value,
                v_pre=pre.value,
                p_pass=post.p_pass,
                p_reg=post.p_reg,
                q_hygiene=post.q_hygiene,
                c_rem=post.c_rem,
                sigma=pre.sigma,
                prog_score=float(rec.get("prog_score", 0.0)),
                action_summary=str(rec.get("action_summary", "")),
                blast_radius=int(rec.get("call_graph_fan_in", 0)),
                source_diff_lines=int(rec.get("source_diff_lines", 0)),
                test_diff_lines=int(rec.get("test_diff_lines", 0)),
            )
            ctrl.add_node(node)
            parent_id = node.node_id
            v_prev = post.value

            bt = ctrl.maybe_backtrack(node)
            if bt.should_backtrack:
                aborted = True
                break

        if v_prev > best_final_v:
            best_final_v = v_prev
            best_rid = rid

        if not aborted and steps[-1][2].p_pass >= 0.70 and steps[-1][2].p_reg <= 0.25:
            best_rid = rid
            break

    chosen = rollouts[best_rid]
    tokens_used = max(0.0, bench_cfg.token_budget - ctrl.budget_rem)
    return PolicyIssueOutcome(
        instance_id=instance_id,
        repo=repo,
        policy="foresight_tree_search",
        resolved=_rollout_resolved(chosen),
        had_regression=_rollout_has_regression(chosen),
        tokens_used=round(tokens_used, 1),
        steps_taken=total_steps,
        vetoes=ctrl.total_vetoes,
        forks=ctrl.total_forks,
        backtracks=ctrl.total_backtracks,
        selected_rollout_id=best_rid,
    )


def summarize_policy(outcomes: Sequence[PolicyIssueOutcome]) -> PolicySummary:
    """Aggregate per-issue outcomes into headline matched-compute metrics."""
    n = len(outcomes)
    if n == 0:
        return PolicySummary("empty", 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0)
    clean_pass = sum(1 for o in outcomes if o.resolved and not o.had_regression)
    raw_pass = sum(1 for o in outcomes if o.resolved)
    regs = sum(1 for o in outcomes if o.had_regression)
    return PolicySummary(
        policy=outcomes[0].policy,
        num_issues=n,
        clean_pass_rate=round(clean_pass / n, 4),
        raw_pass_rate=round(raw_pass / n, 4),
        regression_rate=round(regs / n, 4),
        mean_tokens_used=round(sum(o.tokens_used for o in outcomes) / n, 1),
        mean_steps=round(sum(o.steps_taken for o in outcomes) / n, 2),
        total_vetoes=sum(o.vetoes for o in outcomes),
        total_forks=sum(o.forks for o in outcomes),
        total_backtracks=sum(o.backtracks for o in outcomes),
    )


def evaluate_four_way_benchmark(
    records: Sequence[dict[str, Any]],
    pre_preds: Sequence[ForesightPrediction],
    post_preds: Sequence[ForesightPrediction],
    *,
    gating_cfg: GatingConfig | None = None,
    backtrack_cfg: BacktrackConfig | None = None,
    bench_cfg: BenchmarkConfig | None = None,
) -> dict[str, Any]:
    """Run all 4 policies on identical held-out issues under an equal token cap (40k)."""
    g_cfg = gating_cfg or GatingConfig()
    b_cfg = backtrack_cfg or BacktrackConfig()
    m_cfg = bench_cfg or BenchmarkConfig()

    grouped = _group_issue_rollouts(records, pre_preds, post_preds)
    per_policy: dict[str, list[PolicyIssueOutcome]] = {
        "strong_heuristic": [],
        "matched_token_best_of_n": [],
        "depth1_prm": [],
        "foresight_tree_search": [],
    }

    for inst_id in sorted(grouped.keys()):
        rollouts = grouped[inst_id]
        per_policy["strong_heuristic"].append(
            run_strong_heuristic_baseline(inst_id, rollouts, m_cfg)
        )
        per_policy["matched_token_best_of_n"].append(
            run_matched_token_best_of_n(inst_id, rollouts, m_cfg)
        )
        per_policy["depth1_prm"].append(
            run_depth1_prm_baseline(inst_id, rollouts, g_cfg, m_cfg)
        )
        per_policy["foresight_tree_search"].append(
            run_full_foresight_tree_search(inst_id, rollouts, g_cfg, b_cfg, m_cfg)
        )

    summaries = {k: summarize_policy(v).__dict__ for k, v in per_policy.items()}
    return {
        "token_budget": m_cfg.token_budget,
        "compute_env": m_cfg.compute_env,
        "num_issues": len(grouped),
        "summaries": summaries,
        "per_issue": {
            k: [o.__dict__ for o in v] for k, v in per_policy.items()
        },
    }
