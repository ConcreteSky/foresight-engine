"""Run Experiment 0B: Equal Token Cap (40k) 4-way evaluation & ablation runner."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from foresight.baselines import evaluate_four_way_benchmark  # noqa: E402
from foresight.calibration import run_loro_calibration  # noqa: E402
from foresight.config import BacktrackConfig, BenchmarkConfig, GatingConfig, ModelConfig  # noqa: E402
from foresight.model import TabularPRMEnsemble  # noqa: E402
from foresight.store import TrajectoryStore  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Exp 0B 4-way Equal Token Cap (40k) benchmark.")
    parser.add_argument("--features", default="data/step_features.parquet")
    parser.add_argument("--token-budget", type=float, default=40000.0)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--out", default="artifacts/exp0b_benchmark.json")
    args = parser.parse_args()

    records = TrajectoryStore.read_features_parquet(Path(args.features))
    cfg = ModelConfig(n_ensemble=3 if args.smoke_test else 5)

    # Strictly use out-of-fold LORO predictions so every held-out repo is unseen
    cal_pre, pre_oof = run_loro_calibration(
        records,
        model_factory=lambda: TabularPRMEnsemble(mode="pre", config=cfg),
        gating_cfg=GatingConfig(),
    )
    _, post_oof = run_loro_calibration(
        records,
        model_factory=lambda: TabularPRMEnsemble(mode="post", config=cfg),
        gating_cfg=GatingConfig(),
    )

    tuned_gate = GatingConfig(
        delta_veto=cal_pre.delta_veto,
        sigma_fork=cal_pre.sigma_fork,
    )
    bench = evaluate_four_way_benchmark(
        records,
        pre_oof,
        post_oof,
        gating_cfg=tuned_gate,
        backtrack_cfg=BacktrackConfig(),
        bench_cfg=BenchmarkConfig(token_budget=args.token_budget, compute_env="local_cpu"),
    )
    bench["data_tier"] = "local_smoke" if args.smoke_test else "local_cpu_exp0b"
    bench["calibrated_thresholds"] = {
        "delta_veto": cal_pre.delta_veto,
        "sigma_fork": cal_pre.sigma_fork,
        "veto_precision": cal_pre.veto_precision,
        "fork_rate": cal_pre.fork_rate,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(bench, indent=2), encoding="utf-8")
    print(json.dumps(bench["summaries"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
