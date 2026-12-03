"""Deterministic plain-English explanations for Foresight risk decisions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

FALLBACK_REASON = "No specific risk signal; the decision comes from the overall model score."


def _get_int(mapping: Mapping[str, Any], key: str, default: int) -> int:
    value = mapping.get(key, default)
    return default if value is None else int(value)


def _get_float(mapping: Mapping[str, Any], key: str, default: float) -> float:
    value = mapping.get(key, default)
    return default if value is None else float(value)


def explain_decision(
    features: Mapping[str, Any],
    outputs: Mapping[str, Any],
    decision: str,
    *,
    broken_files: Sequence[str] | None = None,
    delta_veto: float | None = None,
    sigma_fork: float | None = None,
    max_reasons: int = 3,
) -> list[str]:
    """Return deterministic, priority-ordered plain-English reasons for a gate decision."""
    _ = delta_veto
    if max_reasons <= 0:
        return []

    reasons: list[str] = []

    if _get_int(features, "ast_parse_ok", 1) == 0:
        if broken_files:
            preview = ", ".join(broken_files[:3])
            reasons.append(f"This edit leaves a Python file that no longer parses ({preview}).")
        else:
            reasons.append("This edit leaves a Python file that no longer parses.")

    ruff_new_errors = _get_int(features, "ruff_new_errors", 0)
    if ruff_new_errors >= 1:
        suffix = "s" if ruff_new_errors != 1 else ""
        reasons.append(f"Static checks found {ruff_new_errors} new lint or syntax error{suffix}.")

    fan_in = _get_int(features, "call_graph_fan_in", 0)
    if fan_in >= 3:
        reasons.append(f"It changes code used by {fan_in} other places in the repository.")

    source_diff_lines = _get_int(features, "source_diff_lines", 0)
    test_diff_lines = _get_int(features, "test_diff_lines", 0)
    if source_diff_lines > 0 and test_diff_lines == 0:
        reasons.append("It changes source code without updating any tests.")

    if source_diff_lines >= 80:
        reasons.append(f"This is a large source edit ({source_diff_lines} changed lines).")

    scatter = _get_int(features, "unrelated_file_scatter", 0)
    if scatter >= 3:
        reasons.append(f"It modifies {scatter} separate source files in one step.")

    if _get_int(features, "prev_exit_code", 0) != 0:
        reasons.append("The previous test or command exited with an error.")

    step_frac = _get_float(features, "step_frac", 0.0)
    tokens_rem_frac = _get_float(features, "tokens_rem_frac", 1.0)
    if step_frac >= 0.6 or tokens_rem_frac <= 0.25:
        reasons.append("The agent is late in its step or token budget.")

    if _get_float(features, "thrash_ratio_prev", 0.0) >= 0.4:
        reasons.append("The agent has been re-editing the same files repeatedly.")

    if str(decision).upper() == "FORK" and sigma_fork is not None:
        sigma = _get_float(outputs, "sigma", 0.0)
        cutoff = float(sigma_fork)
        if sigma > cutoff:
            reasons.append(
                f"Ensemble members disagree on this edit "
                f"(uncertainty {sigma:.4f} exceeds fork cutoff {cutoff:.4f})."
            )

    if not reasons:
        return [FALLBACK_REASON]

    return reasons[:max_reasons]
