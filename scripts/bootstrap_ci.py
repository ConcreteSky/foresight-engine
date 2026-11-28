"""Compute 95% bootstrap confidence intervals for Gate 0B per-issue policy outcomes.

Reads existing per-issue outcomes from ``artifacts/exp0b_benchmark.json`` (zero retraining),
runs ``B = 2000`` bootstrap resamples with replacement over ``instance_id`` (``seed = 42``),
and saves 2.5th/97.5th percentile 95% CIs to ``artifacts/bootstrap_ci.json``.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


def compute_bootstrap_cis(
    exp0b_data: dict[str, Any],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    outcomes_by_policy: dict[str, list[dict[str, Any]]] = (
        exp0b_data.get("per_issue") or exp0b_data.get("outcomes") or {}
    )
    if not outcomes_by_policy:
        raise ValueError("Input JSON does not contain per-issue 'outcomes' by policy.")

    rng = random.Random(seed)
    policies = list(outcomes_by_policy.keys())
    # Align all policies on identical sorted instance_id list for paired resampling
    by_pol_inst = {
        pol: {str(o["instance_id"]): o for o in items}
        for pol, items in outcomes_by_policy.items()
    }
    common_ids = sorted(set.intersection(*(set(m.keys()) for m in by_pol_inst.values())))
    n = len(common_ids)
    if n == 0:
        raise ValueError("No common instance_ids found across policies.")

    # Pre-draw paired bootstrap indices so CIs are directly comparable across policies
    draws = [[rng.randrange(n) for _ in range(n)] for _ in range(n_resamples)]

    lo_idx = int(round(0.025 * (n_resamples - 1)))
    hi_idx = int(round(0.975 * (n_resamples - 1)))

    results: dict[str, Any] = {}
    for pol in policies:
        rows = [by_pol_inst[pol][iid] for iid in common_ids]
        clean_flags = [1 if (r["resolved"] and not r["had_regression"]) else 0 for r in rows]
        raw_flags = [1 if r["resolved"] else 0 for r in rows]
        reg_flags = [1 if r["had_regression"] else 0 for r in rows]

        clean_dist = sorted(sum(clean_flags[i] for i in idx) / n for idx in draws)
        raw_dist = sorted(sum(raw_flags[i] for i in idx) / n for idx in draws)
        reg_dist = sorted(sum(reg_flags[i] for i in idx) / n for idx in draws)

        results[pol] = {
            "num_issues": n,
            "clean_pass_rate": round(sum(clean_flags) / n, 4),
            "clean_pass_ci95": [round(clean_dist[lo_idx], 4), round(clean_dist[hi_idx], 4)],
            "raw_pass_rate": round(sum(raw_flags) / n, 4),
            "raw_pass_ci95": [round(raw_dist[lo_idx], 4), round(raw_dist[hi_idx], 4)],
            "regression_rate": round(sum(reg_flags) / n, 4),
            "regression_ci95": [round(reg_dist[lo_idx], 4), round(reg_dist[hi_idx], 4)],
        }

    return {
        "n_resamples": n_resamples,
        "seed": seed,
        "num_issues": n,
        "policies": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute 95% bootstrap CIs for Gate 0B metrics.")
    parser.add_argument("--in-json", default="artifacts/exp0b_benchmark.json")
    parser.add_argument("--out-json", default="artifacts/bootstrap_ci.json")
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    in_path = Path(args.in_json)
    data = json.loads(in_path.read_text(encoding="utf-8"))
    out = compute_bootstrap_cis(data, n_resamples=args.resamples, seed=args.seed)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
