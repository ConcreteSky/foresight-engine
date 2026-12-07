"""Reproducible LORO ablations, trivial baselines, within-issue ranking, and step-local targets.

Computes on ``data/step_features.parquet`` under 10-fold Leave-One-Repo-Out (LORO, ``seed=42``):
- Dataset & feature coverage diagnostics
- Deployed 5-member TabularPRMEnsemble (Full 15 and Content-Only masked ``step_frac=0, tokens_rem_frac=0``)
- Trivial LogisticRegression baselines:
  - 2-feature Step+Budget (``step_frac``, ``tokens_rem_frac``)
  - 2-feature (``step_frac``, ``source_diff_lines``)
  - 2-feature (``step_frac``, ``diff_lines_total``)
  - 3-feature (``step_frac``, ``source_diff_lines``, ``test_diff_ratio``)
- 1-seed direct ``y_unverified_failure`` drop-one-group HGB ablations (``max_iter=150, min_samples_leaf=20``)
- Within-issue step ranking on mixed-outcome issues (mean, median, IQR, >0.50, >0.70)
- Step-local targets (``y_reg``, ``y_hygiene_bad``, ``y_combined_step_bad``) with Full HGB,
  Content-Only Drop-4, Content-Only Drop-2, 3-Feat LogReg, and Step+Budget LogReg.

Exports structured JSON to ``artifacts/exp0a/ablations_and_targets.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from foresight.calibration import run_loro_calibration  # noqa: E402
from foresight.config import GatingConfig, ModelConfig  # noqa: E402
from foresight.model import TabularPRMEnsemble  # noqa: E402
from foresight.schema import PRE_COMMIT_SCALAR_COLS, build_loro_folds  # noqa: E402
from foresight.store import TrajectoryStore  # noqa: E402


def _recall_at_precision(y_true: np.ndarray, scores: np.ndarray, target_prec: float = 0.90) -> float:
    prec, rec, _ = precision_recall_curve(y_true, scores)
    valid = rec[prec >= target_prec]
    return float(np.max(valid)) if len(valid) > 0 else 0.0


def _eval_hgb_loro(x_mat: np.ndarray, y: np.ndarray, folds: list, seed: int = 42) -> np.ndarray:
    oof = np.zeros(len(y), dtype=np.float64)
    for _, tr, va in folds:
        if len(np.unique(y[tr])) < 2:
            oof[va] = float(np.mean(y[tr])) if len(tr) else 0.5
            continue
        clf = HistGradientBoostingClassifier(
            max_depth=5,
            learning_rate=0.06,
            max_iter=150,
            min_samples_leaf=20,
            random_state=seed,
        )
        clf.fit(x_mat[tr], y[tr])
        oof[va] = clf.predict_proba(x_mat[va])[:, 1]
    return oof


def _eval_lr_loro(x_mat: np.ndarray, y: np.ndarray, folds: list, seed: int = 42) -> np.ndarray:
    oof = np.zeros(len(y), dtype=np.float64)
    for _, tr, va in folds:
        if len(np.unique(y[tr])) < 2:
            oof[va] = float(np.mean(y[tr])) if len(tr) else 0.5
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=seed))
        clf.fit(x_mat[tr], y[tr])
        oof[va] = clf.predict_proba(x_mat[va])[:, 1]
    return oof


def _dataset_coverage(df: pd.DataFrame) -> dict[str, Any]:
    n_steps = int(len(df))
    n_issues = int(df["instance_id"].nunique())
    n_trajs = int(df["rollout_id"].nunique())
    n_repos = int(df["repo"].nunique())
    resolved_trajs = int(df.groupby("rollout_id")["resolved"].first().sum())
    y_uf = df["y_unverified_failure"].astype(int).to_numpy()
    y_pass = df["y_pass"].astype(int).to_numpy()
    y_reg = df["y_reg"].astype(int).to_numpy()
    ast_bad = (df["ast_parse_ok"].astype(int) == 0).to_numpy()
    ruff_pos = (df["ruff_new_errors"].astype(int) > 0).to_numpy()
    prev_tests = (df["prev_tests_ran"].astype(int) == 1).to_numpy()
    edit_mask = (
        df["source_diff_lines"].astype(int) + df["test_diff_lines"].astype(int) > 0
    ).to_numpy()
    fan_pos = (df["call_graph_fan_in"].astype(int) > 0).to_numpy()
    ep_only_bad = (y_uf == 1) & (y_reg == 0) & (~ast_bad)

    return {
        "num_step_records": n_steps,
        "num_issues": n_issues,
        "num_trajectories": n_trajs,
        "num_resolved_trajectories": resolved_trajs,
        "trajectory_pass_rate": round(resolved_trajs / max(1, n_trajs), 6),
        "num_repos": n_repos,
        "y_pass_count": int(y_pass.sum()),
        "y_pass_rate": round(float(y_pass.mean()), 6),
        "y_reg_count": int(y_reg.sum()),
        "y_reg_rate": round(float(y_reg.mean()), 6),
        "y_unverified_failure_count": int(y_uf.sum()),
        "y_unverified_failure_rate": round(float(y_uf.mean()), 6),
        "y_uf_equals_1_minus_y_pass_count": int((y_uf == (1 - y_pass)).sum()),
        "y_uf_equals_1_minus_y_pass_rate": round(float((y_uf == (1 - y_pass)).mean()), 6),
        "episode_only_bad_count": int(ep_only_bad.sum()),
        "episode_only_bad_rate_all": round(float(ep_only_bad.mean()), 6),
        "episode_only_bad_rate_positives": round(
            int(ep_only_bad.sum()) / max(1, int(y_uf.sum())), 6
        ),
        "edit_steps": int(edit_mask.sum()),
        "nonzero_call_graph_fan_in_all_steps": int(fan_pos.sum()),
        "nonzero_call_graph_fan_in_edit_steps": int((edit_mask & fan_pos).sum()),
        "edit_steps_with_fan_in_pct": round(
            100.0 * int((edit_mask & fan_pos).sum()) / max(1, int(edit_mask.sum())), 4
        ),
        "ast_parse_ok_zero_steps": int(ast_bad.sum()),
        "nonzero_ruff_new_errors_steps": int(ruff_pos.sum()),
        "ruff_gt_zero_and_ast_ok_steps": int((ruff_pos & (~ast_bad)).sum()),
        "prev_tests_ran_steps": int(prev_tests.sum()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run reproducible 10-fold LORO ablations, trivial baselines, and step-local targets."
    )
    parser.add_argument("--features", default="data/step_features.parquet")
    parser.add_argument("--out", default="artifacts/exp0a/ablations_and_targets.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    features_path = Path(args.features)
    df = pd.read_parquet(features_path)
    records = TrajectoryStore.read_features_parquet(features_path)
    seed = int(args.seed)

    y_uf = df["y_unverified_failure"].astype(np.int32).to_numpy()
    repos = df["repo"].astype(str).tolist()
    folds = build_loro_folds(repos, max_folds=10)
    all_cols = list(PRE_COMMIT_SCALAR_COLS)

    # 1. Dataset & coverage stats
    coverage = _dataset_coverage(df)

    # 2. Deployed 5-member TabularPRMEnsemble (Full 15 and Content-Only masked step_frac=0, tokens_rem_frac=0)
    cfg = ModelConfig(n_ensemble=5, use_aux_dynamics=True, random_seed=seed)
    cal_full, oof_full = run_loro_calibration(
        records,
        model_factory=lambda: TabularPRMEnsemble(mode="pre", config=cfg),
        gating_cfg=GatingConfig(),
    )
    risk_composite_full = np.asarray(
        [1.0 - float(p.p_pass) + 0.5 * float(p.p_reg) for p in oof_full], dtype=np.float64
    )
    risk_1mp_full = np.asarray([1.0 - float(p.p_pass) for p in oof_full], dtype=np.float64)

    masked_records = [
        {**r, "step_frac": 0.0, "tokens_rem_frac": 0.0}
        for r in records
    ]
    cal_masked, oof_masked = run_loro_calibration(
        masked_records,
        model_factory=lambda: TabularPRMEnsemble(mode="pre", config=cfg),
        gating_cfg=GatingConfig(),
    )
    risk_composite_masked = np.asarray(
        [1.0 - float(p.p_pass) + 0.5 * float(p.p_reg) for p in oof_masked], dtype=np.float64
    )
    risk_1mp_masked = np.asarray([1.0 - float(p.p_pass) for p in oof_masked], dtype=np.float64)

    deployed_models = {
        "full_15_deployed_5member": {
            "composite_auroc": round(float(roc_auc_score(y_uf, risk_composite_full)), 6),
            "composite_pr_auc": round(float(average_precision_score(y_uf, risk_composite_full)), 6),
            "one_minus_p_pass_auroc": round(float(roc_auc_score(y_uf, risk_1mp_full)), 6),
            "one_minus_p_pass_pr_auc": round(float(average_precision_score(y_uf, risk_1mp_full)), 6),
            "veto_precision": cal_full.veto_precision,
            "veto_recall_on_fail": cal_full.veto_recall_on_fail,
            "false_veto_rate_on_pass": cal_full.false_veto_rate_on_pass,
            "fork_rate": cal_full.fork_rate,
            "delta_veto": cal_full.delta_veto,
            "sigma_fork": cal_full.sigma_fork,
        },
        "content_only_masked_deployed_5member": {
            "masked_cols": ["step_frac", "tokens_rem_frac"],
            "composite_auroc": round(float(roc_auc_score(y_uf, risk_composite_masked)), 6),
            "composite_auroc_delta": round(
                float(roc_auc_score(y_uf, risk_composite_masked))
                - float(roc_auc_score(y_uf, risk_composite_full)),
                6,
            ),
            "composite_pr_auc": round(float(average_precision_score(y_uf, risk_composite_masked)), 6),
            "one_minus_p_pass_auroc": round(float(roc_auc_score(y_uf, risk_1mp_masked)), 6),
            "one_minus_p_pass_pr_auc": round(float(average_precision_score(y_uf, risk_1mp_masked)), 6),
            "veto_precision": cal_masked.veto_precision,
            "veto_recall_on_fail": cal_masked.veto_recall_on_fail,
            "false_veto_rate_on_pass": cal_masked.false_veto_rate_on_pass,
            "fork_rate": cal_masked.fork_rate,
            "delta_veto": cal_masked.delta_veto,
            "sigma_fork": cal_masked.sigma_fork,
        },
    }

    # 3. Trivial LogisticRegression baselines on y_unverified_failure
    sf = df["step_frac"].to_numpy(dtype=np.float64)
    tr = df["tokens_rem_frac"].to_numpy(dtype=np.float64)
    sl = df["source_diff_lines"].to_numpy(dtype=np.float64)
    tl = df["test_diff_lines"].to_numpy(dtype=np.float64)
    dl_tot = sl + tl
    tdr = tl / np.maximum(1.0, dl_tot)

    trivial_specs = {
        "step_budget_2feat": (["step_frac", "tokens_rem_frac"], np.column_stack([sf, tr])),
        "step_source_2feat": (["step_frac", "source_diff_lines"], np.column_stack([sf, sl])),
        "step_difftotal_2feat": (["step_frac", "diff_lines_total"], np.column_stack([sf, dl_tot])),
        "step_source_testratio_3feat": (
            ["step_frac", "source_diff_lines", "test_diff_ratio"],
            np.column_stack([sf, sl, tdr]),
        ),
    }
    trivial_baselines: dict[str, Any] = {}
    for name, (cols, x_mat) in trivial_specs.items():
        oof = _eval_lr_loro(x_mat, y_uf, folds, seed=seed)
        trivial_baselines[name] = {
            "features": cols,
            "auroc": round(float(roc_auc_score(y_uf, oof)), 6),
            "pr_auc": round(float(average_precision_score(y_uf, oof)), 6),
        }

    # 4. 1-seed direct y_unverified_failure drop-one-group ablations (max_iter=150, min_samples_leaf=20)
    groups = {
        "full_15": [],
        "drop_progress_budget": ["step_frac", "tokens_rem_frac", "prog_score", "thrash_ratio_prev"],
        "drop_static_ast": ["ast_parse_ok", "call_graph_fan_in", "cyclomatic_delta", "ruff_new_errors"],
        "drop_prior_telemetry": ["prev_exit_code", "prev_test_pass_rate", "prev_tests_ran"],
        "drop_diff_hygiene": [
            "source_diff_lines",
            "test_diff_lines",
            "unrelated_file_scatter",
            "issue_symbol_cosine",
        ],
    }
    drop_group_ablations: dict[str, Any] = {}
    oof_full15 = np.zeros(len(y_uf), dtype=np.float64)
    auc_full15 = 0.0
    for name, drop_cols in groups.items():
        cols = [c for c in all_cols if c not in drop_cols]
        oof = _eval_hgb_loro(df[cols].to_numpy(dtype=np.float64), y_uf, folds, seed=seed)
        auc = float(roc_auc_score(y_uf, oof))
        ap = float(average_precision_score(y_uf, oof))
        if name == "full_15":
            oof_full15 = oof
            auc_full15 = auc
        drop_group_ablations[name] = {
            "num_features": len(cols),
            "dropped_features": drop_cols,
            "auroc": round(auc, 6),
            "delta_auroc": round(auc - auc_full15, 6),
            "pr_auc": round(ap, 6),
        }

    # 5. Within-issue ranking (full_15 OOF)
    by_issue: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for iid, yi, pi in zip(df["instance_id"].astype(str).tolist(), y_uf.tolist(), oof_full15.tolist()):
        by_issue[iid].append((yi, pi))
    issue_aurocs = [
        float(roc_auc_score([p[0] for p in pairs], [p[1] for p in pairs]))
        for pairs in by_issue.values()
        if len({p[0] for p in pairs}) == 2
    ]
    arr = np.asarray(issue_aurocs, dtype=np.float64)
    q25, q50, q75 = np.percentile(arr, [25, 50, 75]) if len(arr) else (0.0, 0.0, 0.0)
    within_issue_ranking = {
        "mixed_outcome_issues": int(len(arr)),
        "mean_auroc": round(float(np.mean(arr)), 6) if len(arr) else 0.0,
        "median_auroc": round(float(q50), 6),
        "iqr": [round(float(q25), 6), round(float(q75), 6)],
        "count_gt_050": int(np.sum(arr > 0.50)),
        "pct_gt_050": round(float(np.mean(arr > 0.50)) * 100.0, 4) if len(arr) else 0.0,
        "count_gt_070": int(np.sum(arr > 0.70)),
        "pct_gt_070": round(float(np.mean(arr > 0.70)) * 100.0, 4) if len(arr) else 0.0,
    }

    # 6. Step-local targets (y_reg, y_hygiene_bad, y_combined_step_bad)
    ast_ok = df["ast_parse_ok"].astype(int).to_numpy()
    ruff_err = df["ruff_new_errors"].astype(int).to_numpy()
    y_reg = df["y_reg"].astype(np.int32).to_numpy()
    y_hyg = ((ast_ok == 0) | (ruff_err > 0)).astype(np.int32)
    y_comb = ((y_reg == 1) | (ast_ok == 0) | (ruff_err > 0)).astype(np.int32)

    target_specs = [
        ("y_reg", y_reg, []),
        ("y_hygiene_bad", y_hyg, ["ast_parse_ok", "ruff_new_errors"]),
        ("y_combined_step_bad", y_comb, ["ast_parse_ok", "ruff_new_errors"]),
    ]
    drop4_cols = {"step_frac", "tokens_rem_frac", "prog_score", "thrash_ratio_prev"}
    drop2_cols = {"step_frac", "tokens_rem_frac"}

    step_local_targets: dict[str, Any] = {}
    x_3f = np.column_stack([sf, sl, tdr])
    x_sb = np.column_stack([sf, tr])

    for tname, ty, leaky_cols in target_specs:
        full_cols = [c for c in all_cols if c not in leaky_cols]
        cont4_cols = [c for c in full_cols if c not in drop4_cols]
        cont2_cols = [c for c in full_cols if c not in drop2_cols]

        models_out: dict[str, Any] = {}
        for mname, fn, xm, n_feats in [
            ("full_hgb", _eval_hgb_loro, df[full_cols].to_numpy(dtype=np.float64), len(full_cols)),
            ("content_only_drop4_hgb", _eval_hgb_loro, df[cont4_cols].to_numpy(dtype=np.float64), len(cont4_cols)),
            ("content_only_drop2_hgb", _eval_hgb_loro, df[cont2_cols].to_numpy(dtype=np.float64), len(cont2_cols)),
            ("three_feat_logreg", _eval_lr_loro, x_3f, 3),
            ("step_budget_logreg", _eval_lr_loro, x_sb, 2),
        ]:
            oof = fn(xm, ty, folds, seed=seed)
            models_out[mname] = {
                "num_features": n_feats,
                "auroc": round(float(roc_auc_score(ty, oof)), 6),
                "pr_auc": round(float(average_precision_score(ty, oof)), 6),
                "recall_at_90_precision": round(_recall_at_precision(ty, oof, 0.90), 6),
            }

        step_local_targets[tname] = {
            "n_steps": int(len(ty)),
            "n_positives": int(ty.sum()),
            "positive_rate": round(float(ty.mean()), 6),
            "excluded_leaky_cols": leaky_cols,
            "models": models_out,
        }

    payload = {
        "seed": seed,
        "compute_env": "local_cpu",
        "elapsed_seconds": round(time.time() - t0, 2),
        "dataset_coverage": coverage,
        "deployed_models": deployed_models,
        "trivial_baselines": trivial_baselines,
        "drop_one_group_ablations": drop_group_ablations,
        "within_issue_ranking": within_issue_ranking,
        "step_local_targets": step_local_targets,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
