"""Train CPU Tabular PRM Baseline + PyTorch Multi-Head PRM Ensemble with LORO Calibration.

Locally enforces CPU-only execution (CUDA_VISIBLE_DEVICES="").
Full 5-model PyTorch + frozen code-embedding training runs on Colab Pro via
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
from foresight.store import TrajectoryStore  # noqa: E402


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
                "note": "Run notebooks/train_colab.ipynb on Colab Pro (cloud_gpu) for 5-model PyTorch ensemble.",
            }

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
        "neural_ensemble": neural_metrics,
    }
    (out_dir / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train PRM ensemble and run LORO calibration.")
    parser.add_argument("--features", default="data/step_features.parquet")
    parser.add_argument("--out-dir", default="checkpoints")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--skip-neural", action="store_true")
    args = parser.parse_args()

    report = train_and_calibrate(
        features_path=Path(args.features),
        out_dir=Path(args.out_dir),
        smoke_test=args.smoke_test,
        run_neural=not args.skip_neural,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
