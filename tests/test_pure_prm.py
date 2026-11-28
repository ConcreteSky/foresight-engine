"""Exact numerical equivalence tests for PurePythonPRMEnsemble vs. TabularPRMEnsemble."""

from __future__ import annotations

from pathlib import Path

from foresight.config import ModelConfig
from foresight.model import TabularPRMEnsemble, export_tabular_ensemble_json
from foresight.pure_prm import PurePythonPRMEnsemble


def _synth_rows() -> list[dict]:
    rows = []
    for i in range(40):
        good = i % 2 == 0
        rows.append(
            {
                "step_frac": (i % 10) / 10.0,
                "tokens_rem_frac": 1.0 - (i % 10) / 12.0,
                "prev_exit_code": 0 if good else 1,
                "prev_test_pass_rate": 0.9 if good else 0.1,
                "prev_tests_ran": 1 if i % 3 != 0 else 0,
                "prog_score": 2.0 if good else 0.0,
                "thrash_ratio_prev": 0.1 if good else 0.7,
                "source_diff_lines": 10 + (i % 5) if good else 140 + i,
                "test_diff_lines": 15 if good else 0,
                "ast_parse_ok": 1 if good else (0 if i % 4 == 1 else 1),
                "call_graph_fan_in": 1 if good else 12,
                "cyclomatic_delta": 1 if good else 8,
                "ruff_new_errors": 0 if good else 3,
                "unrelated_file_scatter": 0.0 if good else 2.0,
                "issue_symbol_cosine": 0.72 if good else 0.08,
                "post_exit_code": 0 if good else 1,
                "delta_tests_passed": 2 if good else 0,
                "delta_tests_failed": 0 if good else 2,
                "traceback_repeat_sim": 0.0 if good else 0.85,
                "y_pass": 1 if good else 0,
                "y_reg": 0 if good else 1,
                "y_hygiene": 0.92 if good else 0.25,
                "y_rem_tokens": 5000.0 if good else 15000.0,
                "y_delta_tests_next": 1.0 if good else -1.0,
                "y_delta_thrash_next": 0.0 if good else 0.4,
            }
        )
    return rows


def test_pure_python_prm_matches_tabular_within_1e4(tmp_path: Path) -> None:
    rows = _synth_rows()
    cfg = ModelConfig(n_ensemble=5, random_seed=7, use_aux_dynamics=True)
    m_pre = TabularPRMEnsemble(mode="pre", config=cfg).fit(rows)
    m_post = TabularPRMEnsemble(mode="post", config=cfg).fit(rows)

    weights_path = tmp_path / "prm_weights.json"
    export_tabular_ensemble_json(pre_model=m_pre, post_model=m_post, out_path=weights_path)
    bundle = PurePythonPRMEnsemble.load_bundle(weights_path)

    for mode, tab_model in (("pre", m_pre), ("post", m_post)):
        pure_model = bundle[mode]
        tab_preds = tab_model.predict_batch(rows[:10])
        for row, tp in zip(rows[:10], tab_preds):
            pp = pure_model.predict_one(row)
            assert abs(pp.p_pass - tp.p_pass) < 1e-4
            assert abs(pp.p_reg - tp.p_reg) < 1e-4
            assert abs(pp.q_hygiene - tp.q_hygiene) < 1e-4
            assert abs(pp.value - tp.value) < 1e-4
            assert abs(pp.sigma - tp.sigma) < 1e-4
            assert abs(pp.c_rem - tp.c_rem) < 1.0
