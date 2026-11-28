"""Pure-Python (stdlib-only) exact inference for exported 5-model HistGradientBoosting PRM.

Zero NumPy, scikit-learn, PyTorch, or DuckDB dependencies—safe for Vercel's < 25 MB
Python serverless runtime while reproducing ``TabularPRMEnsemble`` predictions within 1e-4.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from foresight.config import ModelConfig
from foresight.schema import (
    POST_EXEC_SCALAR_COLS,
    PRE_COMMIT_SCALAR_COLS,
    assert_no_post_exec_leakage,
    assert_no_target_leakage,
)


@dataclass(frozen=True)
class PurePRMPrediction:
    """Pure-Python equivalent of ForesightPrediction (no NumPy dependency)."""

    p_pass: float
    p_reg: float
    q_hygiene: float
    c_rem: float
    value: float
    sigma: float
    delta_tests_next: float
    delta_thrash_next: float
    member_values: tuple[float, ...]


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _eval_tree(nodes: list[list[Any]], x: list[float]) -> float:
    """Evaluate a single serialized HistGradientBoosting decision tree."""
    idx = 0
    while True:
        node = nodes[idx]
        # Leaf node stored compactly as [value]
        if len(node) == 1:
            return float(node[0])
        # Internal node: [feature_idx, threshold, left, right, missing_go_to_left]
        f_idx, thresh, left, right, missing_left = node
        val = x[f_idx]
        if math.isnan(val):
            idx = left if missing_left else right
        elif val <= thresh:
            idx = left
        else:
            idx = right


def _eval_hgb_head(head: dict[str, Any], x: list[float], *, is_binary: bool) -> float:
    """Evaluate a serialized HistGradientBoosting head (or constant fallback)."""
    if head.get("type") == "constant":
        return float(head["prob"])
    score = float(head["baseline"])
    for tree_nodes in head["trees"]:
        score += _eval_tree(tree_nodes, x)
    if is_binary:
        return max(0.0, min(1.0, _sigmoid(score)))
    return score


class PurePythonPRMEnsemble:
    """Stdlib-only 5-model PRM ensemble loaded from ``artifacts/prm_weights.json``."""

    def __init__(
        self,
        *,
        mode: str,
        feature_names: list[str],
        w_reg: float,
        w_q: float,
        members: list[dict[str, Any]],
    ) -> None:
        self.mode = mode
        self.feature_names = feature_names
        self.w_reg = float(w_reg)
        self.w_q = float(w_q)
        self.members = members
        if mode == "pre":
            assert_no_post_exec_leakage(feature_names)
        else:
            assert_no_target_leakage(feature_names)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PurePythonPRMEnsemble":
        return cls(
            mode=str(payload["mode"]),
            feature_names=list(payload["feature_names"]),
            w_reg=float(payload.get("w_reg", ModelConfig().w_reg)),
            w_q=float(payload.get("w_q", ModelConfig().w_q)),
            members=list(payload["members"]),
        )

    @classmethod
    def load_bundle(cls, path: Path) -> dict[str, "PurePythonPRMEnsemble"]:
        """Load both ``pre`` and ``post`` ensembles from ``artifacts/prm_weights.json``."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        out: dict[str, PurePythonPRMEnsemble] = {}
        for key in ("pre", "post"):
            if key in raw and isinstance(raw[key], dict):
                out[key] = cls.from_dict(raw[key])
        return out

    def predict_one(self, record: Mapping[str, Any]) -> PurePRMPrediction:
        expected_cols = PRE_COMMIT_SCALAR_COLS if self.mode == "pre" else POST_EXEC_SCALAR_COLS
        cols = self.feature_names or list(expected_cols)
        x = [float(record.get(c, 0.0)) for c in cols]

        p_pass_list: list[float] = []
        p_reg_list: list[float] = []
        q_hyg_list: list[float] = []
        c_rem_list: list[float] = []
        dt_list: list[float] = []
        th_list: list[float] = []
        val_list: list[float] = []

        for m in self.members:
            pp = _eval_hgb_head(m["pass"], x, is_binary=True)
            pr = _eval_hgb_head(m["reg"], x, is_binary=True)
            qh = max(0.0, min(1.0, _eval_hgb_head(m["hygiene"], x, is_binary=False)))
            cr = max(0.0, _eval_hgb_head(m["rem_tokens"], x, is_binary=False))
            dt = _eval_hgb_head(m["delta_tests"], x, is_binary=False) if "delta_tests" in m else 0.0
            th = _eval_hgb_head(m["delta_thrash"], x, is_binary=False) if "delta_thrash" in m else 0.0
            v = pp - self.w_reg * pr + self.w_q * qh

            p_pass_list.append(pp)
            p_reg_list.append(pr)
            q_hyg_list.append(qh)
            c_rem_list.append(cr)
            dt_list.append(dt)
            th_list.append(th)
            val_list.append(v)

        k = max(1, len(val_list))
        mean_v = sum(val_list) / k
        var_v = sum((v - mean_v) ** 2 for v in val_list) / k
        sigma = math.sqrt(max(0.0, var_v))

        return PurePRMPrediction(
            p_pass=round(sum(p_pass_list) / k, 5),
            p_reg=round(sum(p_reg_list) / k, 5),
            q_hygiene=round(sum(q_hyg_list) / k, 5),
            c_rem=round(sum(c_rem_list) / k, 2),
            value=round(mean_v, 5),
            sigma=round(sigma, 5),
            delta_tests_next=round(sum(dt_list) / k, 5),
            delta_thrash_next=round(sum(th_list) / k, 5),
            member_values=tuple(round(v, 5) for v in val_list),
        )
