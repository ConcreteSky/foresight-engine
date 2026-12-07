"""Train CPU Tabular PRM Baseline + PyTorch Multi-Head PRM Ensemble with LORO Calibration.

Locally enforces CPU-only execution (CUDA_VISIBLE_DEVICES="").
Full 5-model PyTorch + frozen code-embedding training runs on Colab GPU (T4/L4/A100) via
``notebooks/train_colab.ipynb``; locally use ``--smoke-test`` for fast verification.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from foresight.calibration import run_loro_calibration  # noqa: E402
from foresight.config import GatingConfig, ModelConfig  # noqa: E402
from foresight.model import NeuralPRMEnsemble, TabularPRMEnsemble  # noqa: E402
from foresight.schema import build_loro_folds  # noqa: E402
from foresight.store import TrajectoryStore  # noqa: E402


def evaluate_trivial_logistic_baseline(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate 3-feature and 2-feature LogisticRegression baselines under 10-fold LORO."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    folds = build_loro_folds([str(r["repo"]) for r in records], max_folds=10)
    y = np.asarray([int(r["y_unverified_failure"]) for r in records], dtype=np.int32)

    rows3: list[list[float]] = []
    for r in records:
        step_frac = float(r.get("step_frac", 0.0))
        src_lines = float(r.get("source_diff_lines", 0.0))
        test_lines = float(r.get("test_diff_lines", 0.0))
        test_diff_ratio = test_lines / max(1.0, src_lines + test_lines)
        rows3.append([step_frac, src_lines, test_diff_ratio])

    x_three = np.asarray(rows3, dtype=np.float64)
    x_two = x_three[:, :2]

    def _loro_auroc(x_mat: np.ndarray) -> float:
        oof_probs = np.zeros(len(records), dtype=np.float64)
        for _, train_idx, val_idx in folds:
            y_train = y[train_idx]
            if len(np.unique(y_train)) < 2:
                oof_probs[val_idx] = float(np.mean(y_train)) if len(y_train) else 0.5
                continue
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=500, random_state=42),
            )
            clf.fit(x_mat[train_idx], y_train)
            oof_probs[val_idx] = clf.predict_proba(x_mat[val_idx])[:, 1]
        if len(np.unique(y)) < 2:
            return 0.5
        return round(float(roc_auc_score(y, oof_probs)), 4)

    return {
        "three_feature_auroc": _loro_auroc(x_three),
        "two_feature_auroc": _loro_auroc(x_two),
        "features": ["step_frac", "source_diff_lines", "test_diff_ratio"],
    }


def train_and_calibrate(
    *,
    features_path: Path,
    out_dir: Path,
    smoke_test: bool = False,
    run_neural: bool = True,
) -> dict[str, Any]:
    records = TrajectoryStore.read_features_parquet(features_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_with_aux = ModelConfig(
        n_ensemble=3 if smoke_test else 5,
        epochs=6 if smoke_test else 30,
        use_aux_dynamics=True,
    )
    cfg_no_aux = ModelConfig(
        n_ensemble=3 if smoke_test else 5,
        epochs=6 if smoke_test else 30,
        use_aux_dynamics=False,
    )

    # 1. Fast CPU Tabular Ensemble Baseline (Pre-Commit M_pre) with LORO calibration
    tab_cal, _ = run_loro_calibration(
        records,
        model_factory=lambda: TabularPRMEnsemble(mode="pre", config=cfg_with_aux),
        gating_cfg=GatingConfig(),
    )
    tab_no_aux_cal, _ = run_loro_calibration(
        records,
        model_factory=lambda: TabularPRMEnsemble(mode="pre", config=cfg_no_aux),
        gating_cfg=GatingConfig(),
    )

    # Fit full M_pre and M_post tabular ensembles for local inference & Exp 0B
    tab_pre = TabularPRMEnsemble(mode="pre", config=cfg_with_aux).fit(records)
    tab_post = TabularPRMEnsemble(mode="post", config=cfg_with_aux).fit(records)
    tab_pre.save(out_dir / "tabular_m_pre.pkl")
    tab_post.save(out_dir / "tabular_m_post.pkl")

    neural_metrics: dict[str, Any] = {"status": "skipped"}
    if run_neural:
        try:
            import torch  # noqa: F401

            neural_cal, _ = run_loro_calibration(
                records,
                model_factory=lambda: NeuralPRMEnsemble(
                    mode="pre", config=cfg_with_aux, device="cpu"
                ),
                gating_cfg=GatingConfig(),
            )
            neural_no_aux_cal, _ = run_loro_calibration(
                records,
                model_factory=lambda: NeuralPRMEnsemble(
                    mode="pre", config=cfg_no_aux, device="cpu"
                ),
                gating_cfg=GatingConfig(),
            )
            neural_pre = NeuralPRMEnsemble(mode="pre", config=cfg_with_aux, device="cpu").fit(
                records
            )
            neural_pre.save_checkpoint(out_dir / "neural_m_pre.pt")
            neural_metrics = {
                "status": "trained_smoke_cpu" if smoke_test else "trained",
                "overall_auroc": neural_cal.overall_auroc,
                "overall_auroc_no_aux": neural_no_aux_cal.overall_auroc,
                "per_repo_auroc": neural_cal.per_repo_auroc,
                "delta_veto": neural_cal.delta_veto,
                "sigma_fork": neural_cal.sigma_fork,
                "veto_precision": neural_cal.veto_precision,
                "fork_rate": neural_cal.fork_rate,
                "risk_coverage_curve": neural_cal.risk_coverage_curve,
            }
        except ImportError:
            neural_metrics = {
                "status": "torch_not_installed_run_on_colab",
                "note": "Run notebooks/train_colab.ipynb on Colab GPU (cloud_gpu) for 5-model PyTorch ensemble.",
            }

    trivial_logistic_baseline = evaluate_trivial_logistic_baseline(records)

    report = {
        "data_tier": "local_smoke" if smoke_test else "local_cpu_baseline",
        "compute_env": "local_cpu",
        "num_step_records": len(records),
        "num_repos": len({r["repo"] for r in records}),
        "hard_gate_0a_target_auroc": 0.72,
        "tabular_baseline": {
            "overall_auroc": tab_cal.overall_auroc,
            "overall_auroc_no_aux": tab_no_aux_cal.overall_auroc,
            "per_repo_auroc": tab_cal.per_repo_auroc,
            "delta_veto": tab_cal.delta_veto,
            "sigma_fork": tab_cal.sigma_fork,
            "veto_precision": tab_cal.veto_precision,
            "base_failure_rate": tab_cal.base_failure_rate,
            "veto_recall_on_fail": tab_cal.veto_recall_on_fail,
            "false_veto_rate_on_pass": tab_cal.false_veto_rate_on_pass,
            "fork_rate": tab_cal.fork_rate,
            "risk_coverage_curve": tab_cal.risk_coverage_curve,
        },
        "trivial_logistic_baseline": trivial_logistic_baseline,
        "neural_ensemble": neural_metrics,
    }
    (out_dir / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _compute_ece(y_true: list[int], probs: list[float], n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width bins."""
    import numpy as np

    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    if len(y) == 0:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / len(y)) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return round(float(ece), 4)


def run_data_scaling_curve(
    records: list[dict[str, Any]],
    *,
    scales: list[int],
    out_path: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate 5-model CPU TabularPRMEnsemble under 10-fold LORO across issue scales."""
    import random

    all_issues = sorted({str(r["instance_id"]) for r in records})
    rng = random.Random(seed)
    shuffled = list(all_issues)
    rng.shuffle(shuffled)

    cfg = ModelConfig(n_ensemble=5, use_aux_dynamics=True)
    points: list[dict[str, Any]] = []
    seen_counts: set[int] = set()

    for target_n in scales:
        eff_n = min(target_n, len(all_issues))
        if eff_n <= 0 or eff_n in seen_counts:
            continue
        seen_counts.add(eff_n)
        chosen = set(shuffled[:eff_n]) if eff_n < len(all_issues) else set(all_issues)
        sub_recs = [r for r in records if str(r["instance_id"]) in chosen]

        cal, oof = run_loro_calibration(
            sub_recs,
            model_factory=lambda: TabularPRMEnsemble(mode="pre", config=cfg),
            gating_cfg=GatingConfig(),
        )
        y_bad = [int(r["y_unverified_failure"]) for r in sub_recs]
        p_bad = [1.0 - float(pred.p_pass) for pred in oof]
        ece = _compute_ece(y_bad, p_bad)

        trajs_by_id: dict[str, bool] = {}
        for r in sub_recs:
            trajs_by_id[str(r["rollout_id"])] = bool(r["resolved"])
        points.append(
            {
                "scale_issues": eff_n,
                "num_trajectories": len(trajs_by_id),
                "num_resolved_trajectories": sum(1 for v in trajs_by_id.values() if v),
                "num_steps": len(sub_recs),
                "num_repos": len({str(r["repo"]) for r in sub_recs}),
                "loro_auroc": cal.overall_auroc,
                "veto_precision": cal.veto_precision,
                "ece": ece,
            }
        )

    payload = {"seed": seed, "compute_env": "local_cpu", "points": points}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Train PRM ensemble and run LORO calibration.")
    parser.add_argument("--features", default="data/step_features.parquet")
    parser.add_argument("--out-dir", default="checkpoints")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--skip-neural", action="store_true")
    parser.add_argument("--scaling-curve-out", default="", help="Optional path for scaling_curve.json.")
    args = parser.parse_args()

    report = train_and_calibrate(
        features_path=Path(args.features),
        out_dir=Path(args.out_dir),
        smoke_test=args.smoke_test,
        run_neural=not args.skip_neural,
    )
    if args.scaling_curve_out and not args.smoke_test:
        recs = TrajectoryStore.read_features_parquet(Path(args.features))
        n_issues = len({str(r["instance_id"]) for r in recs})
        scaling = run_data_scaling_curve(
            recs,
            scales=[350, 750, n_issues],
            out_path=Path(args.scaling_curve_out),
        )
        report["scaling_curve"] = scaling
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
