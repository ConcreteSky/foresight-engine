"""Equivalence tests proving PurePythonPRMEnsemble matches TabularPRMEnsemble within 1e-4 across 25 rows."""

from __future__ import annotations

from pathlib import Path

from foresight.config import ModelConfig
from foresight.model import TabularPRMEnsemble, export_tabular_ensemble_json
from foresight.pure_prm import PurePythonPRMEnsemble


def _load_25_rows() -> list[dict]:
    parquet = Path(__file__).resolve().parents[1] / "data" / "step_features.parquet"
    if parquet.exists():
        from foresight.store import TrajectoryStore

        rows = TrajectoryStore.read_features_parquet(parquet)
        if len(rows) >= 25:
            return rows[:25]

    rows = []
    for i in range(30):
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
            }
        )
    return rows[:25]


def test_pure_prm_equivalence_across_25_real_rows(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    pre_pkl = root / "checkpoints" / "tabular_m_pre.pkl"
    post_pkl = root / "checkpoints" / "tabular_m_post.pkl"
    rows = _load_25_rows()

    if pre_pkl.exists() and post_pkl.exists():
        m_pre = TabularPRMEnsemble.load(pre_pkl)
        m_post = TabularPRMEnsemble.load(post_pkl)
    else:
        cfg = ModelConfig(n_ensemble=5, random_seed=7, use_aux_dynamics=False)
        m_pre = TabularPRMEnsemble(mode="pre", config=cfg).fit(rows)
        m_post = TabularPRMEnsemble(mode="post", config=cfg).fit(rows)

    out_path = tmp_path / "prm_weights.json"
    export_tabular_ensemble_json(pre_model=m_pre, post_model=m_post, out_path=out_path)
    bundle = PurePythonPRMEnsemble.load_bundle(out_path)

    for mode, sk_model in (("pre", m_pre), ("post", m_post)):
        pure = bundle[mode]
        sk_preds = sk_model.predict_batch(rows)
        for row, sp in zip(rows, sk_preds):
            pp = pure.predict_one(row)
            assert abs(pp.p_pass - sp.p_pass) < 1e-4
            assert abs(pp.p_reg - sp.p_reg) < 1e-4
            assert abs(pp.q_hygiene - sp.q_hygiene) < 1e-4
            assert abs(pp.value - sp.value) < 1e-4
            assert abs(pp.sigma - sp.sigma) < 1e-4
