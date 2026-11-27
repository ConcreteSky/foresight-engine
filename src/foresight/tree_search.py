"""Step-relative Pre-Commit 3-way gating, additive V_retry backtracking, and tree controller."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, Sequence

from foresight.config import BacktrackConfig, GatingConfig

GateAction = Literal["COMMIT", "VETO", "FORK"]


@dataclass(frozen=True)
class GateDecision:
    """Output of the Pre-Commit 3-Way Gate."""

    action: GateAction
    advantage: float
    sigma: float
    reason: str
    extra_tokens: float


@dataclass
class SearchNode:
    """A single state node in the Foresight search tree."""

    node_id: str
    step_idx: int
    parent_id: str | None
    v_post: float
    v_pre: float
    p_pass: float
    p_reg: float
    q_hygiene: float
    c_rem: float
    sigma: float
    prog_score: float
    n_fail: int = 0
    status: Literal["active", "golden", "vetoed", "backtracked", "blind_spot"] = "active"
    commit_ref: str = ""
    action_summary: str = ""
    blast_radius: int = 0
    source_diff_lines: int = 0
    test_diff_lines: int = 0
    children: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class BacktrackDecision:
    """Decision whether to backtrack to an earlier node k*."""

    should_backtrack: bool
    target_node_id: str | None
    target_step_idx: int | None
    best_retry_value: float
    current_v_post: float
    reason: str


def compute_progress_score(
    *,
    localized_relevant_file: bool,
    valid_repro_test_written: bool,
    best_test_pass_improved: bool,
) -> float:
    """Compute forward progress score prog(s_k) in [0, 3] to eliminate do-nothing s_0 bias."""
    score = 0.0
    if localized_relevant_file:
        score += 1.0
    if valid_repro_test_written:
        score += 1.0
    if best_test_pass_improved:
        score += 1.0
    return score


def evaluate_pre_commit_gate(
    *,
    v_pre: float,
    v_post_prev: float,
    sigma: float,
    budget_rem: float,
    cfg: GatingConfig,
) -> GateDecision:
    """Evaluate the 3-way Pre-Commit gate using step-relative advantage and uncertainty.

    1. VETO: delta_V <= -delta_veto AND sigma <= sigma_fork
    2. FORK: sigma > sigma_fork AND budget_rem >= 2 * c_fork
    3. COMMIT: otherwise (0 extra tokens)
    """
    advantage = round(v_pre - v_post_prev, 6)

    if advantage <= -cfg.delta_veto and sigma <= cfg.sigma_fork:
        return GateDecision(
            action="VETO",
            advantage=advantage,
            sigma=sigma,
            reason=(
                f"Confident value drop (dV={advantage:+.3f} <= -{cfg.delta_veto:.3f}, "
                f"sigma={sigma:.3f} <= {cfg.sigma_fork:.3f}); re-proposing before execution."
            ),
            extra_tokens=0.0,
        )

    if sigma > cfg.sigma_fork and budget_rem >= 2.0 * cfg.c_fork:
        return GateDecision(
            action="FORK",
            advantage=advantage,
            sigma=sigma,
            reason=(
                f"Calibrated uncertainty blind spot (sigma={sigma:.3f} > {cfg.sigma_fork:.3f}) "
                f"with sufficient budget ({budget_rem:.0f} >= {2.0 * cfg.c_fork:.0f}); "
                "forking 2 isolated git worktrees."
            ),
            extra_tokens=2.0 * cfg.c_fork,
        )

    return GateDecision(
        action="COMMIT",
        advantage=advantage,
        sigma=sigma,
        reason=f"Viable edit (dV={advantage:+.3f}, sigma={sigma:.3f}); committing directly.",
        extra_tokens=0.0,
    )


def compute_retry_value(
    *,
    candidate: SearchNode,
    current_prog: float,
    budget_rem: float,
    cfg: BacktrackConfig,
) -> float:
    """Compute additive retry value V_retry(s_k | B_rem).

    Strictly monotonic even when V(s_k) < 0 (eliminating negative-value division bugs)
    and returns -inf when budget is insufficient or n_fail(s_k) >= N_max.
    """
    if budget_rem < candidate.c_rem + cfg.c_overhead:
        return -math.inf
    if candidate.n_fail >= cfg.n_max:
        return -math.inf

    prog_loss = max(0.0, current_prog - candidate.prog_score)
    return (
        candidate.v_post
        - cfg.gamma_fail * float(candidate.n_fail)
        - cfg.lambda_bt * cfg.c_overhead
        - cfg.beta_prog * prog_loss
    )


def select_backtrack_target(
    *,
    history: Sequence[SearchNode],
    current_node: SearchNode,
    budget_rem: float,
    cfg: BacktrackConfig,
) -> BacktrackDecision:
    """Select k* = argmax_{k < t} V_retry(s_k | B_rem) and trigger iff > V_post(s_t) + delta_hyst."""
    best_node: SearchNode | None = None
    best_val = -math.inf

    for node in history:
        if node.step_idx >= current_node.step_idx:
            continue
        val = compute_retry_value(
            candidate=node,
            current_prog=current_node.prog_score,
            budget_rem=budget_rem,
            cfg=cfg,
        )
        if val > best_val:
            best_val = val
            best_node = node

    threshold = current_node.v_post + cfg.delta_hyst
    if best_node is not None and best_val > threshold:
        return BacktrackDecision(
            should_backtrack=True,
            target_node_id=best_node.node_id,
            target_step_idx=best_node.step_idx,
            best_retry_value=round(best_val, 5),
            current_v_post=round(current_node.v_post, 5),
            reason=(
                f"Backtracking to step {best_node.step_idx} ({best_node.node_id}): "
                f"V_retry={best_val:.3f} > V_post+hyst={threshold:.3f} "
                f"(n_fail={best_node.n_fail}/{cfg.n_max})."
            ),
        )

    return BacktrackDecision(
        should_backtrack=False,
        target_node_id=None,
        target_step_idx=None,
        best_retry_value=round(best_val, 5) if math.isfinite(best_val) else -math.inf,
        current_v_post=round(current_node.v_post, 5),
        reason="Continuing current branch; no earlier node exceeds hysteresis threshold.",
    )


def format_backtrack_summary(
    *,
    aborted_step: int,
    target_step: int,
    aborted_edit: str,
    failure_trace: str,
    blast_radius: int,
) -> str:
    """Format the structured rollback summary injected into agent context on backtrack."""
    trace_snippet = failure_trace.strip().splitlines()
    short_trace = " | ".join(trace_snippet[-3:]) if trace_snippet else "No stderr captured."
    return (
        f"[Foresight Backtrack Summary]\n"
        f"- Rolled back from step {aborted_step} to verified checkpoint step {target_step}.\n"
        f"- Aborted edit: {aborted_edit or 'unspecified edit'}\n"
        f"- Call-graph blast radius: {blast_radius} caller files\n"
        f"- Failure trace: {short_trace[:320]}\n"
        f"- Instruction: Avoid repeating this edit pattern; propose a narrower, regression-safe fix."
    )


class ForesightTreeController:
    """Stateful tree-search controller tracking nodes, fail counts, and budget."""

    def __init__(
        self,
        gating_cfg: GatingConfig | None = None,
        backtrack_cfg: BacktrackConfig | None = None,
        token_budget: float = 40000.0,
    ) -> None:
        self.gating_cfg = gating_cfg or GatingConfig()
        self.backtrack_cfg = backtrack_cfg or BacktrackConfig()
        self.budget_rem = float(token_budget)
        self.nodes: dict[str, SearchNode] = {}
        self.history: list[SearchNode] = []
        self.active_node_id: str | None = None
        self.total_vetoes: int = 0
        self.total_forks: int = 0
        self.total_backtracks: int = 0

    def add_node(self, node: SearchNode) -> None:
        self.nodes[node.node_id] = node
        if node.parent_id and node.parent_id in self.nodes:
            self.nodes[node.parent_id].children.append(node.node_id)
        self.history.append(node)
        self.active_node_id = node.node_id

    def gate_proposed_action(self, *, v_pre: float, v_post_prev: float, sigma: float) -> GateDecision:
        dec = evaluate_pre_commit_gate(
            v_pre=v_pre,
            v_post_prev=v_post_prev,
            sigma=sigma,
            budget_rem=self.budget_rem,
            cfg=self.gating_cfg,
        )
        if dec.action == "VETO":
            self.total_vetoes += 1
        elif dec.action == "FORK":
            self.total_forks += 1
            self.budget_rem = max(0.0, self.budget_rem - dec.extra_tokens)
        return dec

    def maybe_backtrack(self, current_node: SearchNode) -> BacktrackDecision:
        dec = select_backtrack_target(
            history=self.history,
            current_node=current_node,
            budget_rem=self.budget_rem,
            cfg=self.backtrack_cfg,
        )
        if dec.should_backtrack and dec.target_node_id is not None:
            target = self.nodes[dec.target_node_id]
            target.n_fail += 1
            current_node.status = "backtracked"
            self.active_node_id = target.node_id
            self.total_backtracks += 1
            self.budget_rem = max(0.0, self.budget_rem - self.backtrack_cfg.c_overhead)
        return dec
