"""Leakage-checked, prefix-invariant feature schema and Leave-One-Repo-Out (LORO) split enforcement.

Strictly separates PRE_COMMIT_COLS (available BEFORE executing action a_t) from
POST_EXEC_COLS (available only AFTER executing action a_t). Any attempt to train
or score a Pre-Commit model (M_pre) with post-execution columns raises ValueError.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Sequence

# --- Prior state s_t (available before action a_t executes) ---
PRIOR_STATE_SCALAR_COLS: tuple[str, ...] = (
    "step_frac",
    "tokens_rem_frac",
    "prev_exit_code",
    "prev_test_pass_rate",
    "prev_tests_ran",
    "prog_score",
    "thrash_ratio_prev",
)

PRIOR_STATE_EMB_COLS: tuple[str, ...] = ("prev_stderr_emb",)

# --- Static features of proposed action a_t (available before execution) ---
STATIC_ACTION_SCALAR_COLS: tuple[str, ...] = (
    "source_diff_lines",
    "test_diff_lines",
    "ast_parse_ok",
    "call_graph_fan_in",
    "cyclomatic_delta",
    "ruff_new_errors",
    "unrelated_file_scatter",
    "issue_symbol_cosine",
)

STATIC_ACTION_EMB_COLS: tuple[str, ...] = ("diff_emb",)

# --- PRE-COMMIT feature sets (M_pre) ---
PRE_COMMIT_SCALAR_COLS: tuple[str, ...] = PRIOR_STATE_SCALAR_COLS + STATIC_ACTION_SCALAR_COLS
PRE_COMMIT_EMB_COLS: tuple[str, ...] = PRIOR_STATE_EMB_COLS + STATIC_ACTION_EMB_COLS
PRE_COMMIT_COLS: tuple[str, ...] = PRE_COMMIT_SCALAR_COLS + PRE_COMMIT_EMB_COLS

# --- POST-EXECUTION-ONLY columns (STRICTLY FORBIDDEN in M_pre) ---
POST_ONLY_SCALAR_COLS: tuple[str, ...] = (
    "post_exit_code",
    "delta_tests_passed",
    "delta_tests_failed",
    "traceback_repeat_sim",
)

POST_ONLY_EMB_COLS: tuple[str, ...] = ("post_stderr_emb",)
POST_ONLY_COLS: tuple[str, ...] = POST_ONLY_SCALAR_COLS + POST_ONLY_EMB_COLS

# --- POST-EXECUTION feature sets (M_post) ---
POST_EXEC_SCALAR_COLS: tuple[str, ...] = PRE_COMMIT_SCALAR_COLS + POST_ONLY_SCALAR_COLS
POST_EXEC_EMB_COLS: tuple[str, ...] = PRE_COMMIT_EMB_COLS + POST_ONLY_EMB_COLS
POST_EXEC_COLS: tuple[str, ...] = POST_EXEC_SCALAR_COLS + POST_EXEC_EMB_COLS

# --- Targets & metadata (never inputs to either model) ---
TARGET_COLS: tuple[str, ...] = (
    "y_pass",
    "y_reg",
    "y_hygiene",
    "y_rem_tokens",
    "y_delta_tests_next",
    "y_delta_thrash_next",
    "y_unverified_failure",
)

META_COLS: tuple[str, ...] = (
    "instance_id",
    "repo",
    "base_commit",
    "rollout_id",
    "step_idx",
    "total_steps",
    "resolved",
    "action_summary",
    "diff_excerpt",
    "files_touched",
)

_FORBIDDEN_IN_PRE = frozenset(POST_ONLY_COLS) | frozenset(TARGET_COLS)
_FORBIDDEN_IN_POST = frozenset(TARGET_COLS)


def assert_no_post_exec_leakage(feature_cols: Iterable[str]) -> None:
    """Raise ValueError if any post-execution or target column leaks into M_pre."""
    cols = set(feature_cols)
    leaked = sorted(cols & _FORBIDDEN_IN_PRE)
    if leaked:
        raise ValueError(
            f"Leakage-check violation: post-execution/target columns found in M_pre: {leaked}"
        )


def assert_no_target_leakage(feature_cols: Iterable[str]) -> None:
    """Raise ValueError if any target column leaks into model inputs."""
    cols = set(feature_cols)
    leaked = sorted(cols & _FORBIDDEN_IN_POST)
    if leaked:
        raise ValueError(f"Leakage-check violation: target columns found in features: {leaked}")


def assert_zero_repo_overlap(train_repos: Iterable[str], val_repos: Iterable[str]) -> None:
    """Raise ValueError if train and validation/test sets share any repository."""
    overlap = sorted(set(train_repos) & set(val_repos))
    if overlap:
        raise ValueError(
            f"LORO split violation: repositories overlap between train and val/test: {overlap}"
        )


def build_loro_folds(
    repos: Sequence[str],
    max_folds: int = 10,
) -> list[tuple[str, list[int], list[int]]]:
    """Build strict repo-disjoint Leave-One-Repo-Out / GroupKFold train/val folds.

    When ``len(unique_repos) <= max_folds``, performs exact Leave-One-Repo-Out.
    When ``len(unique_repos) > max_folds``, partitions repositories into ``max_folds``
    balanced repo-disjoint folds (GroupKFold by ``repo``). Guarantees zero same-repo
    overlap between train and validation folds in all cases.
    """
    repo_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, repo in enumerate(repos):
        repo_to_indices[str(repo)].append(idx)

    unique_repos = sorted(repo_to_indices.keys())
    if len(unique_repos) < 2:
        raise ValueError(
            f"LORO cross-validation requires at least 2 distinct repositories; got {unique_repos}"
        )

    folds: list[tuple[str, list[int], list[int]]] = []
    if len(unique_repos) <= max_folds:
        for held_out in unique_repos:
            val_idx = list(repo_to_indices[held_out])
            train_idx = [i for r in unique_repos if r != held_out for i in repo_to_indices[r]]
            assert_zero_repo_overlap([repos[i] for i in train_idx], [repos[i] for i in val_idx])
            folds.append((held_out, train_idx, val_idx))
        return folds

    # Greedy balanced bin-packing of repos into max_folds repo-disjoint groups
    bins: list[list[str]] = [[] for _ in range(max_folds)]
    bin_sizes = [0] * max_folds
    for r in sorted(unique_repos, key=lambda k: len(repo_to_indices[k]), reverse=True):
        target_bin = min(range(max_folds), key=lambda b: bin_sizes[b])
        bins[target_bin].append(r)
        bin_sizes[target_bin] += len(repo_to_indices[r])

    for b_idx, held_out_repos in enumerate(bins):
        held_set = set(held_out_repos)
        val_idx = [i for r in held_out_repos for i in repo_to_indices[r]]
        train_idx = [i for r in unique_repos if r not in held_set for i in repo_to_indices[r]]
        assert_zero_repo_overlap([repos[i] for i in train_idx], [repos[i] for i in val_idx])
        label = (
            held_out_repos[0]
            if len(held_out_repos) == 1
            else f"fold_{b_idx + 1} ({len(held_out_repos)} repos)"
        )
        folds.append((label, train_idx, val_idx))
    return folds
