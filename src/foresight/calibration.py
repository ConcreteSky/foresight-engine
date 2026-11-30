"""Leave-One-Repo-Out (LORO) calibration and selective risk-coverage threshold tuning.

Tunes (delta_veto, sigma_fork) strictly on cross-repo LORO out-of-fold predictions
to maximize veto precision subject to fork_rate <= max_fork_rate (default 15%).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score

from foresight.config import GatingConfig
from foresight.model import ForesightPrediction
from foresight.schema import build_loro_folds


@dataclass(frozen=True)
class CalibrationResult:
    """Calibrated LORO thresholds, cross-repo AUROC, imbalance-aware veto stats, and risk-coverage."""

    overall_auroc: float
    per_repo_auroc: dict[str, float]
    delta_veto: float
    sigma_fork: float
    veto_precision: float
    fork_rate: float
    risk_coverage_curve: list[dict[str, float]]
    base_failure_rate: float = 0.0
    veto_recall_on_fail: float = 0.0
    false_veto_rate_on_pass: float = 0.0


def compute_selective_risk_coverage(
    y_true_bad: np.ndarray,
    risk_scores: np.ndarray,
    sigmas: np.ndarray,
    n_points: int = 10,
) -> list[dict[str, float]]:
    """Compute selective risk (error rate on kept steps) vs. coverage as sigma threshold varies."""
    if len(y_true_bad) == 0:
        return []
    order = np.argsort(sigmas)  # lowest uncertainty first
    y_sorted = y_true_bad[order]
    r_sorted = risk_scores[order]
    n = len(y_sorted)

    curve: list[dict[str, float]] = []
    for k in range(1, n_points + 1):
        cov = k / float(n_points)
        m = max(1, int(round(cov * n)))
        # Selective risk: fraction of bad steps missed among accepted predictions (score < 0.5)
        pred_bad = (r_sorted[:m] >= 0.5).astype(np.int32)
        error_rate = float(np.mean(pred_bad != y_sorted[:m]))
        curve.append(
            {
                "coverage": round(cov, 3),
                "selective_risk": round(error_rate, 4),
                "max_sigma": round(float(sigmas[order[m - 1]]), 5),
            }
        )
    return curve


def tune_gating_thresholds(
    advantages: np.ndarray,
    sigmas: np.ndarray,
    y_bad: np.ndarray,
    max_fork_rate: float = 0.15,
) -> tuple[float, float, float, float]:
    """Tune (delta_veto, sigma_fork) maximizing veto precision subject to fork_rate <= max_fork_rate."""
    if len(y_bad) == 0:
        return 0.08, 0.12, 0.0, 0.0

    # Choose sigma_fork at the (1 - max_fork_rate) quantile so fork_rate <= max_fork_rate
    sigma_fork = float(np.quantile(sigmas, max(0.5, 1.0 - max_fork_rate)))
    if sigma_fork <= 0.0:
        sigma_fork = 0.05
    fork_mask = sigmas > sigma_fork
    fork_rate = float(np.mean(fork_mask))

    # Grid search delta_veto over negative advantages
    neg_adv = -advantages
    candidates = np.unique(np.quantile(neg_adv, np.linspace(0.25, 0.90, 14)))
    best_delta = 0.08
    best_precision = -1.0

    for cand in candidates:
        delta = float(max(0.01, cand))
        veto_mask = (advantages <= -delta) & (sigmas <= sigma_fork)
        n_veto = int(np.sum(veto_mask))
        if n_veto < max(2, int(0.03 * len(y_bad))):
            continue
        precision = float(np.mean(y_bad[veto_mask]))
        if precision > best_precision:
            best_precision = precision
            best_delta = delta

    if best_precision < 0.0:
        best_precision = float(np.mean(y_bad))

    return (
        round(best_delta, 5),
        round(sigma_fork, 5),
        round(best_precision, 4),
        round(fork_rate, 4),
    )


def run_loro_calibration(
    records: Sequence[dict[str, Any]],
    model_factory: Callable[[], Any],
    gating_cfg: GatingConfig | None = None,
) -> tuple[CalibrationResult, list[ForesightPrediction]]:
    """Run strict Leave-One-Repo-Out evaluation and threshold calibration."""
    cfg = gating_cfg or GatingConfig()
    repos = [str(r["repo"]) for r in records]
    folds = build_loro_folds(repos)

    oof_preds: list[ForesightPrediction | None] = [None] * len(records)
    per_repo_auroc: dict[str, float] = {}

    for held_out_repo, train_idx, val_idx in folds:
        train_recs = [records[i] for i in train_idx]
        val_recs = [records[i] for i in val_idx]
        model = model_factory()
        model.fit(train_recs)
        val_preds = model.predict_batch(val_recs)
        for i, p in zip(val_idx, val_preds):
            oof_preds[i] = p

        y_val = np.asarray([int(r["y_unverified_failure"]) for r in val_recs], dtype=np.int32)
        risk_val = np.asarray([1.0 - p.p_pass + 0.5 * p.p_reg for p in val_preds], dtype=np.float64)
        if len(np.unique(y_val)) >= 2:
            per_repo_auroc[held_out_repo] = round(float(roc_auc_score(y_val, risk_val)), 4)

    final_preds = [p for p in oof_preds if p is not None]
    y_all = np.asarray([int(r["y_unverified_failure"]) for r in records], dtype=np.int32)
    risk_all = np.asarray([1.0 - p.p_pass + 0.5 * p.p_reg for p in final_preds], dtype=np.float64)
    sigmas = np.asarray([p.sigma for p in final_preds], dtype=np.float64)

    # Approximate step-relative advantage relative to trajectory baseline value
    values = np.asarray([p.value for p in final_preds], dtype=np.float64)
    baseline_val = float(np.median(values)) if len(values) else 0.0
    advantages = values - baseline_val

    overall_auroc = (
        round(float(roc_auc_score(y_all, risk_all)), 4) if len(np.unique(y_all)) >= 2 else 0.5
    )
    delta_veto, sigma_fork, veto_prec, fork_rate = tune_gating_thresholds(
        advantages=advantages,
        sigmas=sigmas,
        y_bad=y_all,
        max_fork_rate=cfg.max_fork_rate,
    )
    veto_mask = (advantages <= -delta_veto) & (sigmas <= sigma_fork)
    base_failure_rate = round(float(np.mean(y_all)), 4) if len(y_all) else 0.0
    n_bad = int(np.sum(y_all == 1))
    n_good = int(np.sum(y_all == 0))
    veto_recall_on_fail = (
        round(float(np.sum(veto_mask & (y_all == 1)) / n_bad), 4) if n_bad > 0 else 0.0
    )
    false_veto_rate_on_pass = (
        round(float(np.sum(veto_mask & (y_all == 0)) / n_good), 4) if n_good > 0 else 0.0
    )

    rc_curve = compute_selective_risk_coverage(
        y_true_bad=y_all,
        risk_scores=np.clip(risk_all / 1.5, 0.0, 1.0),
        sigmas=sigmas,
    )

    return (
        CalibrationResult(
            overall_auroc=overall_auroc,
            per_repo_auroc=per_repo_auroc,
            delta_veto=delta_veto,
            sigma_fork=sigma_fork,
            veto_precision=veto_prec,
            fork_rate=fork_rate,
            risk_coverage_curve=rc_curve,
            base_failure_rate=base_failure_rate,
            veto_recall_on_fail=veto_recall_on_fail,
            false_veto_rate_on_pass=false_veto_rate_on_pass,
        ),
        final_preds,
    )
