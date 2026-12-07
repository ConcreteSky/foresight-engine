"""Leakage-checked, prefix-invariant schema and Leave-One-Repo-Out (LORO) split tests."""

from __future__ import annotations

import pytest

from foresight.model import TabularPRMEnsemble, extract_feature_matrix
from foresight.schema import (
    POST_ONLY_COLS,
    PRE_COMMIT_COLS,
    PRE_COMMIT_SCALAR_COLS,
    TARGET_COLS,
    assert_no_post_exec_leakage,
    assert_zero_repo_overlap,
    build_loro_folds,
)


def _sample_record(repo: str, resolved: bool, step_idx: int = 0) -> dict:
    return {
        "instance_id": f"{repo.replace('/', '__')}-1",
        "repo": repo,
        "base_commit": "abc1234",
        "rollout_id": f"{repo}_r{int(resolved)}",
        "step_idx": step_idx,
        "total_steps": 3,
        "resolved": resolved,
        "step_frac": 0.33,
        "tokens_rem_frac": 0.67,
        "prev_exit_code": 0 if resolved else 1,
        "prev_test_pass_rate": 0.8 if resolved else 0.1,
        "prev_tests_ran": 1,
        "prog_score": 2.0 if resolved else 0.0,
        "thrash_ratio_prev": 0.0 if resolved else 0.75,
        "source_diff_lines": 12 if resolved else 180,
        "test_diff_lines": 20,
        "ast_parse_ok": 1 if resolved else 0,
        "call_graph_fan_in": 2 if resolved else 14,
        "cyclomatic_delta": 1 if resolved else 9,
        "ruff_new_errors": 0 if resolved else 4,
        "unrelated_file_scatter": 0.0 if resolved else 2.5,
        "issue_symbol_cosine": 0.75 if resolved else 0.05,
        "prev_stderr_emb": [0.0] * 16,
        "diff_emb": [0.1] * 16,
        "post_exit_code": 0 if resolved else 1,
        "delta_tests_passed": 2 if resolved else 0,
        "delta_tests_failed": 0 if resolved else 3,
        "traceback_repeat_sim": 0.0 if resolved else 0.9,
        "post_stderr_emb": [0.0] * 16,
        "y_pass": 1 if resolved else 0,
        "y_reg": 0 if resolved else 1,
        "y_hygiene": 0.95 if resolved else 0.2,
        "y_rem_tokens": 4000.0,
        "y_delta_tests_next": 1.0 if resolved else -1.0,
        "y_delta_thrash_next": 0.0 if resolved else 0.5,
        "y_unverified_failure": 0 if resolved else 1,
    }


def test_pre_commit_excludes_all_post_exec_and_target_cols() -> None:
    assert_no_post_exec_leakage(PRE_COMMIT_COLS)
    assert set(PRE_COMMIT_COLS).isdisjoint(set(POST_ONLY_COLS))
    assert set(PRE_COMMIT_COLS).isdisjoint(set(TARGET_COLS))


@pytest.mark.parametrize("leaked_col", list(POST_ONLY_COLS) + list(TARGET_COLS))
def test_assert_no_post_exec_leakage_raises_on_any_post_or_target_col(leaked_col: str) -> None:
    with pytest.raises(ValueError, match="Leakage-check violation"):
        assert_no_post_exec_leakage(list(PRE_COMMIT_SCALAR_COLS) + [leaked_col])


def test_extract_feature_matrix_pre_never_includes_post_cols() -> None:
    recs = [_sample_record("org/repo_a", True), _sample_record("org/repo_b", False)]
    X_pre, cols_pre = extract_feature_matrix(recs, mode="pre", include_embeddings=False)
    assert X_pre.shape == (2, len(PRE_COMMIT_SCALAR_COLS))
    assert set(cols_pre).isdisjoint(set(POST_ONLY_COLS))
    assert set(cols_pre).isdisjoint(set(TARGET_COLS))

    model = TabularPRMEnsemble(mode="pre").fit(recs * 4)
    assert set(model.feature_names_).isdisjoint(set(POST_ONLY_COLS))


def test_loro_folds_have_strictly_zero_repo_overlap() -> None:
    repos = ["a/r1", "a/r1", "b/r2", "b/r2", "c/r3", "c/r3"]
    folds = build_loro_folds(repos)
    assert len(folds) == 3
    for held_out, train_idx, val_idx in folds:
        train_repos = {repos[i] for i in train_idx}
        val_repos = {repos[i] for i in val_idx}
        assert val_repos == {held_out}
        assert held_out not in train_repos
        assert_zero_repo_overlap(train_repos, val_repos)


def test_assert_zero_repo_overlap_raises_on_leak() -> None:
    with pytest.raises(ValueError, match="LORO split violation"):
        assert_zero_repo_overlap(["a/r1", "b/r2"], ["b/r2", "c/r3"])


def test_prefix_invariance_no_future_length_leakage(tmp_path) -> None:
    """Truncating or appending future steps MUST produce bit-for-bit identical PRE_COMMIT_COLS at step t."""
    import sys
    from pathlib import Path

    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from extract_features import extract_features_from_trajectories

    base_steps = [
        {
            "step_idx": 0,
            "thought": "Open parser/records.py to inspect parse_record.",
            "action": "open parser/records.py",
            "observation": "def parse_record(raw): return raw.strip()",
        },
        {
            "step_idx": 1,
            "thought": "Apply guard for empty strings in parser/records.py.",
            "action": (
                "diff --git a/parser/records.py b/parser/records.py\n"
                "--- a/parser/records.py\n"
                "+++ b/parser/records.py\n"
                "@@ -1,2 +1,4 @@\n"
                " def parse_record(raw):\n"
                "+    if not raw:\n"
                "+        return ''\n"
                "     return raw.strip()\n"
            ),
            "observation": "edit applied",
        },
        {
            "step_idx": 2,
            "thought": "Run pytest on tests/test_records.py",
            "action": "pytest tests/test_records.py",
            "observation": "1 passed in 0.12s",
        },
    ]
    extra_future_steps = [
        {
            "step_idx": 3 + i,
            "thought": f"Extra future exploration step {i}",
            "action": f"pytest tests/test_other_{i}.py",
            "observation": "1 failed",
        }
        for i in range(5)
    ]

    traj_short = {
        "instance_id": "org__repo-1",
        "repo": "org/repo",
        "base_commit": "HEAD",
        "rollout_id": "r_short",
        "resolved": True,
        "problem_statement": "Handle empty input in parse_record",
        "model_patch": "",
        "steps": list(base_steps),
    }
    traj_long = {
        **traj_short,
        "rollout_id": "r_long",
        "resolved": False,
        "steps": list(base_steps) + extra_future_steps,
    }

    recs_short = extract_features_from_trajectories([traj_short], cache_dir=tmp_path / "c1")
    recs_long = extract_features_from_trajectories([traj_long], cache_dir=tmp_path / "c2")

    assert len(recs_short) == 3
    assert len(recs_long) == 8
    for t in range(3):
        for col in PRE_COMMIT_COLS:
            assert recs_short[t][col] == recs_long[t][col], (
                f"Future-length leakage detected at step {t} column '{col}': "
                f"{recs_short[t][col]!r} != {recs_long[t][col]!r}"
            )


def test_same_step_obs_perturbation_zero_leakage(tmp_path) -> None:
    """Perturbing step t's observation (pytest pass, SyntaxError, 50k chars) must leave all PRE_COMMIT_SCALAR_COLS identical at step t."""
    import sys
    from pathlib import Path

    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from extract_features import extract_features_from_trajectories

    base_steps = [
        {
            "step_idx": 0,
            "thought": "Open parser/records.py to inspect parse_record.",
            "action": "open parser/records.py",
            "observation": "def parse_record(raw): return raw.strip()",
        },
        {
            "step_idx": 1,
            "thought": "Run pytest on tests/test_records.py",
            "action": "pytest tests/test_records.py",
            "observation": "exit code: 0",
        },
    ]

    perturbed_steps = [
        dict(base_steps[0]),
        {
            **base_steps[1],
            "observation": (
                "5 passed in 0.10s\n"
                "SyntaxError: invalid syntax\n"
                + ("x" * 50_000)
            ),
        },
    ]

    traj_base = {
        "instance_id": "org__repo-obs-1",
        "repo": "org/repo",
        "base_commit": "HEAD",
        "rollout_id": "r_base",
        "resolved": True,
        "problem_statement": "Handle empty input in parse_record",
        "model_patch": "",
        "steps": base_steps,
    }
    traj_perturbed = {
        **traj_base,
        "rollout_id": "r_perturbed",
        "steps": perturbed_steps,
    }

    recs_base = extract_features_from_trajectories([traj_base], cache_dir=tmp_path / "obs_c1")
    recs_pert = extract_features_from_trajectories([traj_perturbed], cache_dir=tmp_path / "obs_c2")

    assert len(recs_base) == 2
    assert len(recs_pert) == 2
    for col in PRE_COMMIT_SCALAR_COLS:
        assert recs_base[1][col] == recs_pert[1][col], (
            f"Same-step observation leakage detected at step 1 column '{col}': "
            f"{recs_base[1][col]!r} != {recs_pert[1][col]!r}"
        )


def test_last_step_model_patch_zero_leakage(tmp_path) -> None:
    """Setting a non-empty model_patch on the trajectory must leave all PRE_COMMIT_SCALAR_COLS identical on the last step."""
    import sys
    from pathlib import Path

    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from extract_features import extract_features_from_trajectories

    steps = [
        {
            "step_idx": 0,
            "thought": "Inspect parser/records.py",
            "action": "open parser/records.py",
            "observation": "def parse_record(raw): return raw.strip()",
        },
        {
            "step_idx": 1,
            "thought": "Submit solution",
            "action": "submit",
            "observation": "submitted",
        },
    ]

    non_empty_patch = (
        "diff --git a/parser/records.py b/parser/records.py\n"
        "--- a/parser/records.py\n"
        "+++ b/parser/records.py\n"
        "@@ -1 +1,4 @@\n"
        " def parse_record(raw):\n"
        "+    if not raw:\n"
        "+        return ''\n"
        "     return raw.strip()\n"
    )

    traj_empty = {
        "instance_id": "org__repo-patch-1",
        "repo": "org/repo",
        "base_commit": "HEAD",
        "rollout_id": "r_empty_patch",
        "resolved": True,
        "problem_statement": "Handle empty input in parse_record",
        "model_patch": "",
        "steps": steps,
    }
    traj_with_patch = {
        **traj_empty,
        "rollout_id": "r_with_patch",
        "model_patch": non_empty_patch,
    }

    recs_empty = extract_features_from_trajectories([traj_empty], cache_dir=tmp_path / "p_c1")
    recs_patch = extract_features_from_trajectories([traj_with_patch], cache_dir=tmp_path / "p_c2")

    assert len(recs_empty) == 2
    assert len(recs_patch) == 2
    for t in range(2):
        for col in PRE_COMMIT_SCALAR_COLS:
            assert recs_empty[t][col] == recs_patch[t][col], (
                f"model_patch leakage detected at step {t} column '{col}': "
                f"{recs_empty[t][col]!r} != {recs_patch[t][col]!r}"
            )
