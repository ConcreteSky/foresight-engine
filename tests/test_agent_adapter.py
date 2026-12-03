"""Deterministic end-to-end integration proof for ForesightAgentWrapper.

Uses a real temporary git repository and a real pytest suite to prove:
1. Bad edit with syntax error -> Pre-Commit VETO (never touches disk).
2. Bad edit introducing regression -> Post-Execution additive BACKTRACK ->
   git working tree + message history rolled back + [Foresight Backtrack Summary] injected.
3. Recovery edit -> COMMIT -> real pytest passes.
4. Uncertainty Blind-Spot FORK -> evaluates 2 candidates in isolated git worktrees
   and selects the passing candidate cleanly.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from foresight.agent_adapter import ExecutionOutcome, ForesightAgentWrapper, ProposedEdit
from foresight.config import BacktrackConfig, GatingConfig
from foresight.features import MAX_STEP_BUDGET, MAX_TOKEN_BUDGET
from foresight.model import ForesightPrediction


class _FixedPreScorer:
    """Deterministic pre-commit scorer returning fixed value and sigma."""

    def __init__(self, value: float = 0.72, sigma: float = 0.35) -> None:
        self._value = value
        self._sigma = sigma

    def predict_one(self, record) -> ForesightPrediction:
        return ForesightPrediction(
            p_pass=0.60,
            p_reg=0.10,
            q_hygiene=0.80,
            c_rem=2000.0,
            value=self._value,
            sigma=self._sigma,
            delta_tests_next=0.0,
            delta_thrash_next=0.0,
            member_values=(0.4, 1.0),
        )


def _run_real_pytest(repo_dir: Path) -> ExecutionOutcome:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    out = proc.stdout + "\n" + proc.stderr
    passed = 1 if "1 passed" in out else (2 if "2 passed" in out else 0)
    failed = 1 if "failed" in out or proc.returncode != 0 else 0
    return ExecutionOutcome(
        exit_code=proc.returncode,
        tests_passed=passed,
        tests_failed=failed,
        stdout=proc.stdout,
        stderr=proc.stderr,
    )


def _init_sample_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "ci@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "CI"], cwd=repo, check=True)

    (repo / "math_ops.py").write_text(
        "def safe_div(a, b):\n    return a / b\n",
        encoding="utf-8",
    )
    (repo / "test_math_ops.py").write_text(
        "from math_ops import safe_div\n\n"
        "def test_basic_div():\n"
        "    assert safe_div(10, 2) == 5\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "initial commit"], cwd=repo, check=True, capture_output=True)


def test_live_agent_wrapper_veto_backtrack_rollback_and_recovery(tmp_path: Path) -> None:
    repo = tmp_path / "live_repo"
    _init_sample_git_repo(repo)

    wrapper = ForesightAgentWrapper(
        repo,
        gating_cfg=GatingConfig(delta_veto=0.08, sigma_fork=0.15),
        backtrack_cfg=BacktrackConfig(n_max=2, delta_hyst=0.05),
        worktree_root=tmp_path / "wts",
    )

    # 1. Syntax-broken edit -> Pre-Commit VETO before touching disk
    syntax_edit = ProposedEdit(
        step_idx=1,
        action_summary="Broken syntax in math_ops.py",
        unified_diff="diff --git a/math_ops.py b/math_ops.py\n+++ b/math_ops.py\n+def safe_div(:\n",
        file_updates={"math_ops.py": "def safe_div(:\n    return ???\n"},
    )
    res_veto = wrapper.step(syntax_edit, _run_real_pytest)
    assert res_veto.decision == "VETO"
    assert not res_veto.applied
    assert "return a / b" in (repo / "math_ops.py").read_text(encoding="utf-8")

    # 2. Regression-inducing edit -> executed, fails pytest -> BACKTRACKED + git tree restored
    reg_edit = ProposedEdit(
        step_idx=2,
        action_summary="Return 0 unconditionally in safe_div",
        unified_diff="diff --git a/math_ops.py b/math_ops.py\n+++ b/math_ops.py\n+    return 0\n",
        file_updates={"math_ops.py": "def safe_div(a, b):\n    return 0\n"},
    )
    res_bt = wrapper.step(reg_edit, _run_real_pytest)
    assert res_bt.decision == "BACKTRACKED"
    assert res_bt.backtracked_to_step == 0
    assert res_bt.feedback_message is not None
    assert "[Foresight Backtrack Summary]" in res_bt.feedback_message
    # Git tree cleanly rolled back to initial checkpoint
    assert "return a / b" in (repo / "math_ops.py").read_text(encoding="utf-8")
    # Context message history rolled back with rollback summary injected
    assert wrapper.context.fail_counts[0] == 1
    assert "[Foresight Backtrack Summary]" in wrapper.context.messages[-1]["content"]

    # 3. Clean recovery edit + repro test -> COMMIT -> real pytest passes
    good_edit = ProposedEdit(
        step_idx=3,
        action_summary="Guard division by zero and add unit test",
        unified_diff=(
            "diff --git a/math_ops.py b/math_ops.py\n+++ b/math_ops.py\n"
            "+    if b == 0: return None\n"
            "diff --git a/test_math_ops.py b/test_math_ops.py\n+++ b/test_math_ops.py\n"
            "+def test_div_zero(): assert safe_div(1, 0) is None\n"
        ),
        file_updates={
            "math_ops.py": "def safe_div(a, b):\n    if b == 0:\n        return None\n    return a / b\n",
            "test_math_ops.py": (
                "from math_ops import safe_div\n\n"
                "def test_basic_div():\n"
                "    assert safe_div(10, 2) == 5\n\n"
                "def test_div_zero():\n"
                "    assert safe_div(1, 0) is None\n"
            ),
        },
    )
    res_ok = wrapper.step(good_edit, _run_real_pytest)
    assert res_ok.decision == "COMMIT"
    assert res_ok.applied
    assert res_ok.execution is not None
    assert res_ok.execution.exit_code == 0
    assert res_ok.execution.tests_passed == 2

    # 4. Blind-spot 2-worktree FORK selects passing candidate cleanly
    cand_bad = ProposedEdit(
        step_idx=4,
        action_summary="Break safe_div",
        unified_diff="",
        file_updates={"math_ops.py": "def safe_div(a, b):\n    return -1\n"},
    )
    cand_good = ProposedEdit(
        step_idx=4,
        action_summary="Keep safe_div intact with float cast",
        unified_diff="",
        file_updates={
            "math_ops.py": "def safe_div(a, b):\n    if b == 0:\n        return None\n    return float(a) / b\n"
        },
    )
    winner, win_out = wrapper.fork_and_select((cand_bad, cand_good), _run_real_pytest)
    assert winner.action_summary == cand_good.action_summary
    assert win_out.exit_code == 0


def test_agent_adapter_real_cosine_traceback_and_fork_gate(tmp_path: Path) -> None:
    """Verify non-hardcoded issue_symbol_cosine, traceback_repeat_sim, and FORK_REQUIRED/FORK_SELECTED."""
    repo = tmp_path / "fork_repo"
    _init_sample_git_repo(repo)

    class _HighSigmaScorer:
        def predict_one(self, record):
            from foresight.model import ForesightPrediction

            return ForesightPrediction(
                p_pass=0.6,
                p_reg=0.1,
                q_hygiene=0.8,
                c_rem=2000.0,
                value=0.72,
                sigma=0.35,  # Exceeds sigma_fork=0.12 -> triggers FORK
                delta_tests_next=0.0,
                delta_thrash_next=0.0,
                member_values=(0.4, 1.0),
            )

    wrapper = ForesightAgentWrapper(
        repo,
        issue_text="Fix safe_div ZeroDivisionError when denominator is zero",
        pre_model=_HighSigmaScorer(),
        gating_cfg=GatingConfig(delta_veto=0.08, sigma_fork=0.12, c_fork=2500.0),
        worktree_root=tmp_path / "wts_fork",
    )

    cand1 = ProposedEdit(
        step_idx=1,
        action_summary="Handle denominator zero in safe_div",
        unified_diff="diff --git a/math_ops.py b/math_ops.py\n+++ b/math_ops.py\n+    if b == 0: return None\n",
        file_updates={
            "math_ops.py": (
                "def safe_div(a, b):\n    if b == 0:\n        return None\n    return a / b\n"
            )
        },
    )
    # Without propose_alternative -> returns FORK_REQUIRED cleanly instead of silently committing
    res_req = wrapper.step(cand1, _run_real_pytest)
    assert res_req.decision == "FORK_REQUIRED"
    assert not res_req.applied
    # Verify real non-hardcoded issue_symbol_cosine (diff mentions safe_div -> > 0, not hardcoded 0.4)
    assert wrapper.last_pre_features["issue_symbol_cosine"] > 0.0
    assert wrapper.last_pre_features["issue_symbol_cosine"] != 0.4

    # With propose_alternative -> runs 2-worktree FORK_SELECTED
    cand2 = ProposedEdit(
        step_idx=1,
        action_summary="Broken alt returning -1",
        unified_diff="",
        file_updates={"math_ops.py": "def safe_div(a, b):\n    return -1\n"},
    )
    res_sel = wrapper.step(cand1, _run_real_pytest, propose_alternative=lambda: cand2)
    assert res_sel.decision == "FORK_SELECTED"
    assert res_sel.applied
    assert res_sel.execution is not None
    assert res_sel.execution.exit_code == 0


def test_agent_adapter_non_polluting_git_history_and_real_prm(tmp_path: Path) -> None:
    """Verify ForesightAgentWrapper NEVER adds commits to user git history and works with real PRM."""
    from foresight.pure_prm import PurePythonPRMEnsemble

    repo = tmp_path / "clean_git_repo"
    _init_sample_git_repo(repo)
    head_before = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    count_before = subprocess.run(
        ["git", "rev-list", "--count", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()

    weights_path = Path(__file__).resolve().parents[1] / "artifacts" / "prm_weights.json"
    bundle = PurePythonPRMEnsemble.load_bundle(weights_path)
    wrapper = ForesightAgentWrapper(
        repo,
        issue_text="Guard ZeroDivisionError in safe_div",
        pre_model=bundle["pre"],
        post_model=bundle["post"],
        gating_cfg=GatingConfig(delta_veto=0.30, sigma_fork=0.40),
        backtrack_cfg=BacktrackConfig(n_max=2, delta_hyst=0.05),
        worktree_root=tmp_path / "wts_real",
    )

    good_edit = ProposedEdit(
        step_idx=1,
        action_summary="Guard division by zero in safe_div",
        unified_diff=(
            "diff --git a/math_ops.py b/math_ops.py\n"
            "--- a/math_ops.py\n"
            "+++ b/math_ops.py\n"
            "@@ -1,2 +1,4 @@\n"
            " def safe_div(a, b):\n"
            "+    if b == 0:\n"
            "+        return None\n"
            "     return a / b\n"
        ),
        file_updates={
            "math_ops.py": "def safe_div(a, b):\n    if b == 0:\n        return None\n    return a / b\n"
        },
    )
    res = wrapper.step(good_edit, _run_real_pytest)
    assert res.decision in {"COMMIT", "VETO", "BACKTRACKED", "FORK_REQUIRED"}

    head_after = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    count_after = subprocess.run(
        ["git", "rev-list", "--count", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    assert head_before == head_after
    assert count_before == count_after


def test_fork_selected_updates_full_state_and_budget(tmp_path: Path) -> None:
    """Regression test (Task 1a): FORK_SELECTED updates budget, tree controller, and prev metrics."""
    repo = tmp_path / "fork_state_repo"
    _init_sample_git_repo(repo)

    class _DistinctPostScorer:
        def predict_one(self, record):
            passed = int(record.get("post_exit_code", 1)) == 0
            val = 0.91 if passed else 0.12
            return ForesightPrediction(
                p_pass=0.90 if passed else 0.10,
                p_reg=0.05 if passed else 0.70,
                q_hygiene=0.90,
                c_rem=1800.0,
                value=val,
                sigma=0.02,
                delta_tests_next=0.0,
                delta_thrash_next=0.0,
                member_values=(val,),
            )

    wrapper = ForesightAgentWrapper(
        repo,
        issue_text="Handle zero denominator in safe_div",
        pre_model=_FixedPreScorer(value=0.72, sigma=0.35),
        post_model=_DistinctPostScorer(),
        gating_cfg=GatingConfig(delta_veto=0.08, sigma_fork=0.12, c_fork=2500.0),
        backtrack_cfg=BacktrackConfig(n_max=2, delta_hyst=0.05),
        token_budget=40000.0,
        worktree_root=tmp_path / "wts_fork_state",
    )

    cand_bad = ProposedEdit(
        step_idx=1,
        action_summary="Break safe_div returning -1",
        unified_diff="",
        file_updates={"math_ops.py": "def safe_div(a, b):\n    return -1\n"},
        tokens_spent=1200.0,
    )
    cand_good = ProposedEdit(
        step_idx=1,
        action_summary="Guard b == 0 in safe_div and add test",
        unified_diff=(
            "diff --git a/math_ops.py b/math_ops.py\n+++ b/math_ops.py\n+    if b == 0: return None\n"
            "diff --git a/test_math_ops.py b/test_math_ops.py\n+++ b/test_math_ops.py\n"
            "+def test_div_zero(): pass\n"
        ),
        file_updates={
            "math_ops.py": "def safe_div(a, b):\n    if b == 0:\n        return None\n    return a / b\n",
            "test_math_ops.py": (
                "from math_ops import safe_div\n\n"
                "def test_basic_div():\n"
                "    assert safe_div(10, 2) == 5\n\n"
                "def test_div_zero():\n"
                "    assert safe_div(1, 0) is None\n"
            ),
        },
        tokens_spent=1600.0,
    )

    res = wrapper.step(cand_bad, _run_real_pytest, propose_alternative=lambda: cand_good)
    assert res.decision == "FORK_SELECTED"
    assert res.applied is True
    assert res.backtracked_to_step is None
    assert res.v_pre == 0.72
    assert res.v_post == 0.91
    assert res.execution is not None
    assert res.execution.exit_code == 0

    # Budget reflects both 2 * c_fork and winner_edit.tokens_spent
    assert wrapper.controller.budget_rem == 40000.0 - 2.0 * 2500.0 - 1600.0

    # Tree controller, context, and step history reflect winning candidate
    assert [n.node_id for n in wrapper.controller.history] == ["s0", "s1"]
    assert wrapper.controller.active_node_id == "s1"
    assert wrapper.controller.nodes["s1"].v_post == 0.91
    assert wrapper.controller.nodes["s1"].action_summary == cand_good.action_summary
    assert wrapper.context.messages[-1] == {"role": "assistant", "content": cand_good.action_summary}
    assert 1 in wrapper._step_trees
    assert wrapper._history_files == [{"math_ops.py", "test_math_ops.py"}]

    # Post-execution running metrics updated cleanly
    assert wrapper._prev_exit_code == 0
    assert wrapper._prev_passed == 2
    assert wrapper._prev_failed == 0
    assert wrapper._prev_pass_rate == 1.0
    assert wrapper._prev_tests_ran == 1
    assert wrapper._best_pass_rate == 1.0


def test_fork_selected_backtracks_when_winner_still_triggers_rollback(tmp_path: Path) -> None:
    """Verify FORK_SELECTED invokes maybe_backtrack consistently when winner fails post-exec check."""
    repo = tmp_path / "fork_bt_repo"
    _init_sample_git_repo(repo)

    class _LowPostScorer:
        def predict_one(self, record):
            return ForesightPrediction(
                p_pass=0.10,
                p_reg=0.70,
                q_hygiene=0.40,
                c_rem=2000.0,
                value=0.10,
                sigma=0.02,
                delta_tests_next=0.0,
                delta_thrash_next=0.0,
                member_values=(0.10,),
            )

    wrapper = ForesightAgentWrapper(
        repo,
        pre_model=_FixedPreScorer(value=0.72, sigma=0.35),
        post_model=_LowPostScorer(),
        gating_cfg=GatingConfig(delta_veto=0.08, sigma_fork=0.12, c_fork=2500.0),
        backtrack_cfg=BacktrackConfig(n_max=2, delta_hyst=0.05, c_overhead=1200.0),
        token_budget=40000.0,
        worktree_root=tmp_path / "wts_fork_bt",
    )

    fail_edit_1 = ProposedEdit(
        step_idx=1,
        action_summary="Broken edit 1",
        unified_diff="",
        file_updates={"math_ops.py": "def safe_div(a, b):\n    return 0\n"},
        tokens_spent=1000.0,
    )
    fail_edit_2 = ProposedEdit(
        step_idx=1,
        action_summary="Broken edit 2",
        unified_diff="",
        file_updates={"math_ops.py": "def safe_div(a, b):\n    return -1\n"},
        tokens_spent=1000.0,
    )

    def _always_fail(_path: Path) -> ExecutionOutcome:
        return ExecutionOutcome(exit_code=1, tests_passed=0, tests_failed=1, stderr="AssertionError")

    res = wrapper.step(fail_edit_1, _always_fail, propose_alternative=lambda: fail_edit_2)
    assert res.decision == "BACKTRACKED"
    assert res.applied is False
    assert res.backtracked_to_step == 0
    assert wrapper.controller.active_node_id == "s0"
    assert "return a / b" in (repo / "math_ops.py").read_text(encoding="utf-8")


def test_build_feature_dict_uses_max_step_and_token_budgets(tmp_path: Path) -> None:
    """Regression test (Task 1d): step_frac and tokens_rem_frac normalize by MAX_STEP_BUDGET / MAX_TOKEN_BUDGET."""
    repo = tmp_path / "frac_repo"
    _init_sample_git_repo(repo)

    wrapper = ForesightAgentWrapper(
        repo,
        token_budget=MAX_TOKEN_BUDGET,
        worktree_root=tmp_path / "wts_frac",
    )
    wrapper.controller.budget_rem = MAX_TOKEN_BUDGET / 2.0

    edit = ProposedEdit(
        step_idx=15,
        action_summary="Halfway step",
        unified_diff="",
        file_updates={"math_ops.py": "def safe_div(a, b):\n    return a / b\n"},
    )
    feats = wrapper._build_feature_dict(
        edit,
        blast_fan_in=0,
        blast_ok=1,
        blast_cyc=0,
        touched_symbols=("safe_div",),
        ruff_errors=0,
    )
    assert MAX_STEP_BUDGET == 30
    assert feats["step_frac"] == round(15 / float(MAX_STEP_BUDGET), 4) == 0.5
    assert feats["tokens_rem_frac"] == round(0.5, 4) == 0.5
