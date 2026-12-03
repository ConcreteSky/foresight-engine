"""Unit tests for deterministic plain-English explanations in foresight.explain."""

from __future__ import annotations

from foresight.explain import explain_decision


def _clean_features(**overrides: object) -> dict[str, object]:
    """Return baseline feature values that trigger none of the 10 fixed rules."""
    base: dict[str, object] = {
        "ast_parse_ok": 1,
        "ruff_new_errors": 0,
        "call_graph_fan_in": 0,
        "source_diff_lines": 0,
        "test_diff_lines": 0,
        "unrelated_file_scatter": 0,
        "prev_exit_code": 0,
        "step_frac": 0.1,
        "tokens_rem_frac": 0.9,
        "thrash_ratio_prev": 0.0,
    }
    base.update(overrides)
    return base


def test_rule_1_ast_parse_error_without_broken_files() -> None:
    reasons = explain_decision(_clean_features(ast_parse_ok=0), {}, "VETO")
    assert reasons == ["This edit leaves a Python file that no longer parses."]

    reasons_empty = explain_decision(
        _clean_features(ast_parse_ok=0), {}, "VETO", broken_files=[]
    )
    assert reasons_empty == ["This edit leaves a Python file that no longer parses."]


def test_rule_1_ast_parse_error_with_broken_files_and_truncation() -> None:
    reasons = explain_decision(
        _clean_features(ast_parse_ok=0),
        {},
        "VETO",
        broken_files=["src/a.py", "src/b.py"],
    )
    assert reasons == [
        "This edit leaves a Python file that no longer parses (src/a.py, src/b.py)."
    ]

    reasons_many = explain_decision(
        _clean_features(ast_parse_ok=0),
        {},
        "VETO",
        broken_files=["a.py", "b.py", "c.py", "d.py"],
    )
    assert reasons_many == [
        "This edit leaves a Python file that no longer parses (a.py, b.py, c.py)."
    ]


def test_rule_2_ruff_new_errors_singular_and_plural() -> None:
    single = explain_decision(_clean_features(ruff_new_errors=1), {}, "VETO")
    assert single == ["Static checks found 1 new lint or syntax error."]

    plural = explain_decision(_clean_features(ruff_new_errors=4), {}, "VETO")
    assert plural == ["Static checks found 4 new lint or syntax errors."]


def test_rule_3_call_graph_fan_in_threshold() -> None:
    below = explain_decision(_clean_features(call_graph_fan_in=2), {}, "ALLOW")
    assert below == ["No specific risk signal; the decision comes from the overall model score."]

    at_threshold = explain_decision(_clean_features(call_graph_fan_in=3), {}, "VETO")
    assert at_threshold == ["It changes code used by 3 other places in the repository."]


def test_rule_4_source_without_tests() -> None:
    fired = explain_decision(
        _clean_features(source_diff_lines=10, test_diff_lines=0), {}, "VETO"
    )
    assert fired == ["It changes source code without updating any tests."]

    with_tests = explain_decision(
        _clean_features(source_diff_lines=10, test_diff_lines=2), {}, "ALLOW"
    )
    assert with_tests == ["No specific risk signal; the decision comes from the overall model score."]


def test_rule_5_large_source_edit_threshold() -> None:
    below = explain_decision(
        _clean_features(source_diff_lines=79, test_diff_lines=5), {}, "ALLOW"
    )
    assert below == ["No specific risk signal; the decision comes from the overall model score."]

    at_threshold = explain_decision(
        _clean_features(source_diff_lines=80, test_diff_lines=5), {}, "VETO"
    )
    assert at_threshold == ["This is a large source edit (80 changed lines)."]


def test_rule_6_unrelated_file_scatter_threshold() -> None:
    below = explain_decision(_clean_features(unrelated_file_scatter=2), {}, "ALLOW")
    assert below == ["No specific risk signal; the decision comes from the overall model score."]

    at_threshold = explain_decision(_clean_features(unrelated_file_scatter=3), {}, "VETO")
    assert at_threshold == ["It modifies 3 separate source files in one step."]


def test_rule_7_prev_exit_code_nonzero() -> None:
    pos = explain_decision(_clean_features(prev_exit_code=1), {}, "VETO")
    assert pos == ["The previous test or command exited with an error."]

    neg = explain_decision(_clean_features(prev_exit_code=-2), {}, "VETO")
    assert neg == ["The previous test or command exited with an error."]


def test_rule_8_late_step_or_token_budget() -> None:
    neither = explain_decision(
        _clean_features(step_frac=0.59, tokens_rem_frac=0.26), {}, "ALLOW"
    )
    assert neither == ["No specific risk signal; the decision comes from the overall model score."]

    by_step = explain_decision(
        _clean_features(step_frac=0.6, tokens_rem_frac=0.9), {}, "VETO"
    )
    assert by_step == ["The agent is late in its step or token budget."]

    by_tokens = explain_decision(
        _clean_features(step_frac=0.1, tokens_rem_frac=0.25), {}, "VETO"
    )
    assert by_tokens == ["The agent is late in its step or token budget."]


def test_rule_9_thrash_ratio_prev_threshold() -> None:
    below = explain_decision(_clean_features(thrash_ratio_prev=0.39), {}, "ALLOW")
    assert below == ["No specific risk signal; the decision comes from the overall model score."]

    at_threshold = explain_decision(_clean_features(thrash_ratio_prev=0.4), {}, "VETO")
    assert at_threshold == ["The agent has been re-editing the same files repeatedly."]


def test_rule_10_fork_ensemble_disagreement() -> None:
    fired = explain_decision(
        _clean_features(),
        {"sigma": 0.21234},
        "FORK",
        sigma_fork=0.15,
    )
    assert fired == [
        "Ensemble members disagree on this edit (uncertainty 0.2123 exceeds fork cutoff 0.1500)."
    ]

    case_insensitive = explain_decision(
        _clean_features(),
        {"sigma": 0.2},
        "fork",
        sigma_fork=0.1,
    )
    assert case_insensitive == [
        "Ensemble members disagree on this edit (uncertainty 0.2000 exceeds fork cutoff 0.1000)."
    ]

    wrong_decision = explain_decision(
        _clean_features(),
        {"sigma": 0.5},
        "VETO",
        sigma_fork=0.1,
    )
    assert wrong_decision == [
        "No specific risk signal; the decision comes from the overall model score."
    ]

    at_cutoff = explain_decision(
        _clean_features(),
        {"sigma": 0.15},
        "FORK",
        sigma_fork=0.15,
    )
    assert at_cutoff == [
        "No specific risk signal; the decision comes from the overall model score."
    ]

    no_cutoff = explain_decision(
        _clean_features(),
        {"sigma": 0.5},
        "FORK",
        sigma_fork=None,
    )
    assert no_cutoff == [
        "No specific risk signal; the decision comes from the overall model score."
    ]


def test_priority_order_and_max_reasons_cap() -> None:
    all_firing = _clean_features(
        ast_parse_ok=0,
        ruff_new_errors=2,
        call_graph_fan_in=5,
        source_diff_lines=120,
        test_diff_lines=0,
        unrelated_file_scatter=4,
        prev_exit_code=1,
        step_frac=0.8,
        tokens_rem_frac=0.1,
        thrash_ratio_prev=0.5,
    )

    default_capped = explain_decision(
        all_firing,
        {"sigma": 0.3},
        "FORK",
        broken_files=["src/mod.py"],
        delta_veto=0.25,
        sigma_fork=0.1,
    )
    assert default_capped == [
        "This edit leaves a Python file that no longer parses (src/mod.py).",
        "Static checks found 2 new lint or syntax errors.",
        "It changes code used by 5 other places in the repository.",
    ]

    all_ten = explain_decision(
        all_firing,
        {"sigma": 0.3},
        "FORK",
        broken_files=["src/mod.py"],
        sigma_fork=0.1,
        max_reasons=10,
    )
    assert len(all_ten) == 10
    assert all_ten == [
        "This edit leaves a Python file that no longer parses (src/mod.py).",
        "Static checks found 2 new lint or syntax errors.",
        "It changes code used by 5 other places in the repository.",
        "It changes source code without updating any tests.",
        "This is a large source edit (120 changed lines).",
        "It modifies 4 separate source files in one step.",
        "The previous test or command exited with an error.",
        "The agent is late in its step or token budget.",
        "The agent has been re-editing the same files repeatedly.",
        "Ensemble members disagree on this edit (uncertainty 0.3000 exceeds fork cutoff 0.1000).",
    ]

    assert explain_decision(all_firing, {}, "VETO", max_reasons=1) == [
        "This edit leaves a Python file that no longer parses."
    ]
    assert explain_decision(all_firing, {}, "VETO", max_reasons=0) == []


def test_no_rule_fallback_with_clean_or_empty_features() -> None:
    expected = ["No specific risk signal; the decision comes from the overall model score."]
    assert explain_decision(_clean_features(), {"p_veto": 0.12}, "ALLOW") == expected
    assert explain_decision({}, {}, "ALLOW") == expected
