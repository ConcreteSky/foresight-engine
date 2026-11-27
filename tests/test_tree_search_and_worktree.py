"""Tests for additive V_retry backtracking, infinite-loop prevention, and worktree isolation."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

from foresight.config import BacktrackConfig, GatingConfig
from foresight.tree_search import (
    ForesightTreeController,
    SearchNode,
    compute_retry_value,
    evaluate_pre_commit_gate,
    select_backtrack_target,
)
from foresight.worktree import ContextRollbackState, WorktreeManager


def _node(node_id: str, step: int, v_post: float, prog: float = 1.0, n_fail: int = 0) -> SearchNode:
    return SearchNode(
        node_id=node_id,
        step_idx=step,
        parent_id=None,
        v_post=v_post,
        v_pre=v_post,
        p_pass=max(0.0, min(1.0, v_post)),
        p_reg=0.1,
        q_hygiene=0.8,
        c_rem=2000.0,
        sigma=0.05,
        prog_score=prog,
        n_fail=n_fail,
    )


def test_additive_v_retry_monotonic_on_negative_values() -> None:
    """Verify additive V_retry decreases monotonically with n_fail even when V(s_k) < 0."""
    cfg = BacktrackConfig(n_max=3, gamma_fail=0.25)
    v0 = compute_retry_value(
        candidate=_node("n0", 0, v_post=-0.40, n_fail=0),
        current_prog=1.0,
        budget_rem=10000.0,
        cfg=cfg,
    )
    v1 = compute_retry_value(
        candidate=_node("n0", 0, v_post=-0.40, n_fail=1),
        current_prog=1.0,
        budget_rem=10000.0,
        cfg=cfg,
    )
    v2 = compute_retry_value(
        candidate=_node("n0", 0, v_post=-0.40, n_fail=2),
        current_prog=1.0,
        budget_rem=10000.0,
        cfg=cfg,
    )
    assert v0 > v1 > v2
    assert math.isclose(v0 - v1, 0.25, rel_tol=1e-6)


def test_no_infinite_backtrack_loops_enforces_n_max() -> None:
    cfg = BacktrackConfig(n_max=2, gamma_fail=0.25, delta_hyst=0.05, c_overhead=1000.0)
    ctrl = ForesightTreeController(backtrack_cfg=cfg, token_budget=50000.0)
    n0 = _node("s0", 0, v_post=0.80, prog=1.0)
    ctrl.add_node(n0)

    backtracks = 0
    for attempt in range(5):
        bad = _node(f"bad_{attempt}", attempt + 1, v_post=-0.50, prog=1.0)
        ctrl.add_node(bad)
        dec = ctrl.maybe_backtrack(bad)
        if dec.should_backtrack and dec.target_node_id == "s0":
            backtracks += 1

    # s0 can be backtracked to at most N_max = 2 times
    assert n0.n_fail == 2
    assert backtracks == 2


def test_pre_commit_three_way_gate_decisions() -> None:
    gcfg = GatingConfig(delta_veto=0.08, sigma_fork=0.12, c_fork=2500.0)
    veto = evaluate_pre_commit_gate(
        v_pre=0.20, v_post_prev=0.50, sigma=0.05, budget_rem=20000.0, cfg=gcfg
    )
    assert veto.action == "VETO"

    fork = evaluate_pre_commit_gate(
        v_pre=0.45, v_post_prev=0.50, sigma=0.20, budget_rem=20000.0, cfg=gcfg
    )
    assert fork.action == "FORK"
    assert fork.extra_tokens == 5000.0

    # Insufficient budget falls back to COMMIT instead of FORK
    commit_low_budget = evaluate_pre_commit_gate(
        v_pre=0.45, v_post_prev=0.50, sigma=0.20, budget_rem=1000.0, cfg=gcfg
    )
    assert commit_low_budget.action == "COMMIT"


def test_progress_score_prevents_do_nothing_s0_bias() -> None:
    cfg = BacktrackConfig(beta_prog=0.20, delta_hyst=0.05)
    s0 = _node("s0", 0, v_post=0.55, prog=0.0)
    s1 = _node("s1", 1, v_post=0.40, prog=2.0)
    dec = select_backtrack_target(history=[s0, s1], current_node=s1, budget_rem=20000.0, cfg=cfg)
    # s0 has prog=0 vs s1 prog=2 -> penalty 0.40 -> V_retry(s0) ~ 0.14 < 0.45 -> do not reset to s0
    assert not dec.should_backtrack


def test_worktree_import_isolation_and_context_rollback(tmp_path: Path) -> None:
    repo = tmp_path / "sample_repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "ci@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "CI"], cwd=repo, check=True)

    (repo / "mymod.py").write_text("VALUE = 'base'\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=repo, check=True, capture_output=True)

    mgr = WorktreeManager(repo_dir=repo, worktree_root=tmp_path / "wts")
    try:
        wt_a = mgr.create_worktree("branch_a", "HEAD")
        wt_b = mgr.create_worktree("branch_b", "HEAD")

        (wt_a.path / "mymod.py").write_text("VALUE = 'branch_a'\n", encoding="utf-8")
        (wt_b.path / "mymod.py").write_text("VALUE = 'branch_b'\n", encoding="utf-8")

        res_a = mgr.run_isolated_python(wt_a, ["-c", "import mymod; print(mymod.VALUE)"])
        res_b = mgr.run_isolated_python(wt_b, ["-c", "import mymod; print(mymod.VALUE)"])

        assert res_a.returncode == 0
        assert res_b.returncode == 0
        assert res_a.stdout.strip() == "branch_a"
        assert res_b.stdout.strip() == "branch_b"
    finally:
        mgr.cleanup_all()

    # Verify ContextRollbackState truncates history and injects structured summary
    ctx = ContextRollbackState()
    ctx.record_step_message(0, "assistant", "Localized bug in mymod.py")
    ctx.record_step_message(1, "assistant", "Applied bad bloated edit")
    summary = ctx.rollback_to_step(
        target_step=0,
        aborted_step=1,
        aborted_edit="mymod.py (+120 lines)",
        failure_trace="AssertionError: expected 2 got 3",
        blast_radius=5,
    )
    assert "[Foresight Backtrack Summary]" in summary
    assert ctx.fail_counts[0] == 1
    assert len(ctx.messages) == 2
    assert ctx.messages[-1]["role"] == "system"
