"""Zero-leakage schema and Leave-One-Repo-Out (LORO) split tests."""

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
        "y_silent_dogshit": 0 if resolved else 1,
    }


def test_pre_commit_excludes_all_post_exec_and_target_cols() -> None:
    assert_no_post_exec_leakage(PRE_COMMIT_COLS)
    assert set(PRE_COMMIT_COLS).isdisjoint(set(POST_ONLY_COLS))
    assert set(PRE_COMMIT_COLS).isdisjoint(set(TARGET_COLS))


@pytest.mark.parametrize("leaked_col", list(POST_ONLY_COLS) + list(TARGET_COLS))
def test_assert_no_post_exec_leakage_raises_on_any_post_or_target_col(leaked_col: str) -> None:
    with pytest.raises(ValueError, match="Zero-leakage violation"):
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
