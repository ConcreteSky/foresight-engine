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
