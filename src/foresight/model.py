"""Multi-Head Process Reward Model (PRM) Ensembles: CPU Tabular + 5-Model PyTorch.

Both tiers share the exact same ``ForesightPrediction`` output interface and
strictly enforce the leakage-checked, prefix-invariant Pre-Commit vs. Post-Execution contract.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)

from foresight.config import ModelConfig
from foresight.schema import (
    POST_EXEC_EMB_COLS,
    POST_EXEC_SCALAR_COLS,
    PRE_COMMIT_EMB_COLS,
    PRE_COMMIT_SCALAR_COLS,
    assert_no_post_exec_leakage,
    assert_no_target_leakage,
)

ModelMode = Literal["pre", "post"]


@dataclass(frozen=True)
class ForesightPrediction:
    """Unified output from either CPU Tabular or Neural PRM Ensemble."""

    p_pass: float
    p_reg: float
    q_hygiene: float
    c_rem: float
    value: float
    sigma: float
    delta_tests_next: float
    delta_thrash_next: float
    member_values: tuple[float, ...]


def scalarize_value(
    p_pass: float | np.ndarray,
    p_reg: float | np.ndarray,
    q_hygiene: float | np.ndarray,
    cfg: ModelConfig,
) -> float | np.ndarray:
    """Compute scalarized value V(s) = p_pass - w_reg * p_reg + w_q * q_hygiene."""
    return p_pass - cfg.w_reg * p_reg + cfg.w_q * q_hygiene


def extract_feature_matrix(
    records: Sequence[dict[str, Any]],
    mode: ModelMode,
    include_embeddings: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Build numeric feature matrix while strictly enforcing leakage-checked schema."""
    scalar_cols = list(PRE_COMMIT_SCALAR_COLS if mode == "pre" else POST_EXEC_SCALAR_COLS)
    emb_cols = list(PRE_COMMIT_EMB_COLS if mode == "pre" else POST_EXEC_EMB_COLS)

    check_cols = scalar_cols + (emb_cols if include_embeddings else [])
    if mode == "pre":
        assert_no_post_exec_leakage(check_cols)
    else:
        assert_no_target_leakage(check_cols)

    rows: list[list[float]] = []
    col_names: list[str] = list(scalar_cols)
    emb_dims: dict[str, int] = {}

    if include_embeddings and records:
        for ecol in emb_cols:
            sample = records[0].get(ecol, [])
            dim = len(sample) if isinstance(sample, (list, tuple)) else 0
            emb_dims[ecol] = dim
            col_names.extend(f"{ecol}_{i}" for i in range(dim))

    for rec in records:
        row = [float(rec.get(c, 0.0)) for c in scalar_cols]
        if include_embeddings:
            for ecol in emb_cols:
                dim = emb_dims.get(ecol, 0)
                vals = rec.get(ecol, [])
                if isinstance(vals, (list, tuple)) and len(vals) == dim:
                    row.extend(float(v) for v in vals)
                else:
                    row.extend([0.0] * dim)
        rows.append(row)

    X = np.asarray(rows, dtype=np.float32)
    return X, col_names


class _ConstantBinaryModel:
    """Fallback predictor when a training fold contains only a single class."""

    def __init__(self, prob: float) -> None:
        self.prob = float(np.clip(prob, 0.0, 1.0))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        p1 = np.full(n, self.prob, dtype=np.float64)
        return np.column_stack([1.0 - p1, p1])


def _fit_binary_hgb(X: np.ndarray, y: np.ndarray, seed: int) -> Any:
    uniq = np.unique(y)
    if len(uniq) < 2:
        return _ConstantBinaryModel(float(uniq[0]))
    clf = HistGradientBoostingClassifier(
        max_iter=80,
        max_depth=5,
        learning_rate=0.06,
        min_samples_leaf=max(2, min(15, len(y) // 10)),
        random_state=seed,
    )
    clf.fit(X, y)
    return clf


def _fit_reg_hgb(X: np.ndarray, y: np.ndarray, seed: int) -> Any:
    reg = HistGradientBoostingRegressor(
        max_iter=80,
        max_depth=5,
        learning_rate=0.06,
        min_samples_leaf=max(2, min(15, len(y) // 10)),
        random_state=seed,
    )
    reg.fit(X, y)
    return reg


class TabularPRMEnsemble:
    """Tier 1: Fast 5-seed CPU HistGradientBoosting Multi-Head PRM Ensemble."""

    def __init__(
        self,
        mode: ModelMode = "pre",
        config: ModelConfig | None = None,
        include_embeddings: bool = False,
    ) -> None:
        self.mode: ModelMode = mode
        self.config = config or ModelConfig()
        self.include_embeddings = include_embeddings
        self.feature_names_: list[str] = []
        self.members_: list[dict[str, Any]] = []

    def fit(self, records: Sequence[dict[str, Any]]) -> "TabularPRMEnsemble":
        X, col_names = extract_feature_matrix(
            records, mode=self.mode, include_embeddings=self.include_embeddings
        )
        self.feature_names_ = col_names

        y_pass = np.asarray([int(r["y_pass"]) for r in records], dtype=np.int32)
        y_reg = np.asarray([int(r["y_reg"]) for r in records], dtype=np.int32)
        y_hyg = np.asarray([float(r["y_hygiene"]) for r in records], dtype=np.float32)
        y_rem = np.asarray([float(r["y_rem_tokens"]) for r in records], dtype=np.float32)
        y_dt = np.asarray([float(r.get("y_delta_tests_next", 0.0)) for r in records], dtype=np.float32)
        y_th = np.asarray([float(r.get("y_delta_thrash_next", 0.0)) for r in records], dtype=np.float32)

        rng = np.random.default_rng(self.config.random_seed)
        n = len(records)
        self.members_ = []

        for m in range(self.config.n_ensemble):
            seed = self.config.random_seed + 101 * m
            # Bootstrap subsample for genuine epistemic ensemble diversity
            idx = rng.choice(n, size=n, replace=True)
            Xm = X[idx]
            member: dict[str, Any] = {
                "pass": _fit_binary_hgb(Xm, y_pass[idx], seed),
                "reg": _fit_binary_hgb(Xm, y_reg[idx], seed + 1),
                "hygiene": _fit_reg_hgb(Xm, y_hyg[idx], seed + 2),
                "rem_tokens": _fit_reg_hgb(Xm, y_rem[idx], seed + 3),
            }
            if self.config.use_aux_dynamics:
                member["delta_tests"] = _fit_reg_hgb(Xm, y_dt[idx], seed + 4)
                member["delta_thrash"] = _fit_reg_hgb(Xm, y_th[idx], seed + 5)
            self.members_.append(member)
        return self

    def predict_batch(self, records: Sequence[dict[str, Any]]) -> list[ForesightPrediction]:
        if not self.members_:
            raise RuntimeError("TabularPRMEnsemble must be fit before calling predict_batch.")
        X, _ = extract_feature_matrix(
            records, mode=self.mode, include_embeddings=self.include_embeddings
        )
        n = X.shape[0]
        k = len(self.members_)
        p_pass_m = np.zeros((k, n), dtype=np.float64)
        p_reg_m = np.zeros((k, n), dtype=np.float64)
        q_hyg_m = np.zeros((k, n), dtype=np.float64)
        c_rem_m = np.zeros((k, n), dtype=np.float64)
        dt_m = np.zeros((k, n), dtype=np.float64)
        th_m = np.zeros((k, n), dtype=np.float64)

        for i, m in enumerate(self.members_):
            p_pass_m[i] = np.clip(m["pass"].predict_proba(X)[:, 1], 0.0, 1.0)
            p_reg_m[i] = np.clip(m["reg"].predict_proba(X)[:, 1], 0.0, 1.0)
            q_hyg_m[i] = np.clip(m["hygiene"].predict(X), 0.0, 1.0)
            c_rem_m[i] = np.maximum(0.0, m["rem_tokens"].predict(X))
            if "delta_tests" in m:
                dt_m[i] = m["delta_tests"].predict(X)
                th_m[i] = m["delta_thrash"].predict(X)

        val_m = scalarize_value(p_pass_m, p_reg_m, q_hyg_m, self.config)
        preds: list[ForesightPrediction] = []
        for j in range(n):
            mv = tuple(round(float(val_m[i, j]), 5) for i in range(k))
            preds.append(
                ForesightPrediction(
                    p_pass=round(float(np.mean(p_pass_m[:, j])), 5),
                    p_reg=round(float(np.mean(p_reg_m[:, j])), 5),
                    q_hygiene=round(float(np.mean(q_hyg_m[:, j])), 5),
                    c_rem=round(float(np.mean(c_rem_m[:, j])), 2),
                    value=round(float(np.mean(val_m[:, j])), 5),
                    sigma=round(float(np.std(val_m[:, j])), 5),
                    delta_tests_next=round(float(np.mean(dt_m[:, j])), 5),
                    delta_thrash_next=round(float(np.mean(th_m[:, j])), 5),
                    member_values=mv,
                )
            )
        return preds

    def predict_one(self, record: dict[str, Any]) -> ForesightPrediction:
        return self.predict_batch([record])[0]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(self, fh)

    @classmethod
    def load(cls, path: Path) -> "TabularPRMEnsemble":
        with path.open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected TabularPRMEnsemble in {path}, got {type(obj)}")
        return obj


def _serialize_hgb_estimator(est: Any) -> dict[str, Any]:
    """Serialize a fitted HistGradientBoosting estimator (or constant fallback) to compact JSON."""
    if isinstance(est, _ConstantBinaryModel):
        return {"type": "constant", "prob": round(float(est.prob), 6)}

    baseline = float(np.asarray(est._baseline_prediction).reshape(-1)[0])
    trees: list[list[list[Any]]] = []
    for iter_predictors in est._predictors:
        predictor = iter_predictors[0]
        serialized_nodes: list[list[Any]] = []
        for node in predictor.nodes:
            if bool(node["is_leaf"]):
                serialized_nodes.append([round(float(node["value"]), 5)])
            else:
                serialized_nodes.append(
                    [
                        int(node["feature_idx"]),
                        round(float(node["num_threshold"]), 5),
                        int(node["left"]),
                        int(node["right"]),
                        1 if bool(node["missing_go_to_left"]) else 0,
                    ]
                )
        trees.append(serialized_nodes)
    return {"type": "hgb", "baseline": round(baseline, 5), "trees": trees}


def export_tabular_ensemble_json(
    *,
    pre_model: TabularPRMEnsemble,
    post_model: TabularPRMEnsemble | None = None,
    out_path: Path,
    include_aux: bool = False,
) -> Path:
    """Export trained 5-model HistGradientBoosting PRM(s) to compact pure-Python JSON."""

    def _pack_ensemble(model: TabularPRMEnsemble) -> dict[str, Any]:
        if not model.members_:
            raise RuntimeError("Cannot export unfitted TabularPRMEnsemble.")
        members_out: list[dict[str, Any]] = []
        for m in model.members_:
            packed: dict[str, Any] = {
                "pass": _serialize_hgb_estimator(m["pass"]),
                "reg": _serialize_hgb_estimator(m["reg"]),
                "hygiene": _serialize_hgb_estimator(m["hygiene"]),
                "rem_tokens": _serialize_hgb_estimator(m["rem_tokens"]),
            }
            if include_aux and "delta_tests" in m:
                packed["delta_tests"] = _serialize_hgb_estimator(m["delta_tests"])
                packed["delta_thrash"] = _serialize_hgb_estimator(m["delta_thrash"])
            members_out.append(packed)
        return {
            "mode": model.mode,
            "feature_names": list(model.feature_names_),
            "w_reg": model.config.w_reg,
            "w_q": model.config.w_q,
            "n_ensemble": len(members_out),
            "members": members_out,
        }

    payload: dict[str, Any] = {"format_version": 1, "pre": _pack_ensemble(pre_model)}
    if post_model is not None:
        payload["post"] = _pack_ensemble(post_model)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return out_path


class NeuralPRMEnsemble:
    """Tier 2: 5-Model PyTorch Multi-Head PRM Ensemble with Auxiliary Dynamics head.

    Full training runs on Colab GPU (T4/L4/A100) via ``notebooks/train_colab.ipynb``;
    local CPU execution supports fast ``--smoke-test`` verification.
    """

    def __init__(
        self,
        mode: ModelMode = "pre",
        config: ModelConfig | None = None,
        device: str = "cpu",
    ) -> None:
        self.mode: ModelMode = mode
        self.config = config or ModelConfig()
        self.device = device
        self.feature_names_: list[str] = []
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.models_: list[Any] = []

    @staticmethod
    def _build_mlp(in_dim: int, hidden_dim: int, dropout: float, use_aux: bool) -> Any:
        import torch
        import torch.nn as nn

        class _MultiHeadPRM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.trunk = nn.Sequential(
                    nn.Linear(in_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, hidden_dim // 2),
                    nn.LayerNorm(hidden_dim // 2),
                    nn.GELU(),
                )
                h2 = hidden_dim // 2
                self.head_pass = nn.Linear(h2, 1)
                self.head_reg = nn.Linear(h2, 1)
                self.head_hygiene = nn.Linear(h2, 1)
                self.head_rem = nn.Linear(h2, 1)
                self.use_aux = use_aux
                if use_aux:
                    self.head_aux = nn.Linear(h2, 2)  # (delta_tests_next, delta_thrash_next)

            def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
                h = self.trunk(x)
                out = {
                    "pass_logit": self.head_pass(h).squeeze(-1),
                    "reg_logit": self.head_reg(h).squeeze(-1),
                    "hygiene": torch.sigmoid(self.head_hygiene(h).squeeze(-1)),
                    "rem_tokens": torch.nn.functional.softplus(self.head_rem(h).squeeze(-1)),
                }
                if self.use_aux:
                    out["aux"] = self.head_aux(h)
                return out

        return _MultiHeadPRM()

    def fit(self, records: Sequence[dict[str, Any]], epochs: int | None = None) -> "NeuralPRMEnsemble":
        import torch
        import torch.nn.functional as F

        X, col_names = extract_feature_matrix(records, mode=self.mode, include_embeddings=True)
        self.feature_names_ = col_names
        self.mean_ = X.mean(axis=0, keepdims=True)
        self.std_ = X.std(axis=0, keepdims=True) + 1e-6
        Xn = (X - self.mean_) / self.std_

        y_pass = np.asarray([float(r["y_pass"]) for r in records], dtype=np.float32)
        y_reg = np.asarray([float(r["y_reg"]) for r in records], dtype=np.float32)
        y_hyg = np.asarray([float(r["y_hygiene"]) for r in records], dtype=np.float32)
        # Scale remaining tokens in units of 10k for stable gradients
        y_rem = np.asarray([float(r["y_rem_tokens"]) / 10000.0 for r in records], dtype=np.float32)
        y_aux = np.asarray(
            [
                [float(r.get("y_delta_tests_next", 0.0)), float(r.get("y_delta_thrash_next", 0.0))]
                for r in records
            ],
            dtype=np.float32,
        )

        n_epochs = epochs if epochs is not None else self.config.epochs
        dev = torch.device(self.device)
        n = Xn.shape[0]
        self.models_ = []

        for m in range(self.config.n_ensemble):
            seed = self.config.random_seed + 1009 * m
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            idx = rng.choice(n, size=n, replace=True)

            model = self._build_mlp(
                Xn.shape[1], self.config.hidden_dim, self.config.dropout, self.config.use_aux_dynamics
            ).to(dev)
            opt = torch.optim.AdamW(
                model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
            )

            Xt = torch.from_numpy(Xn[idx]).to(dev)
            yp = torch.from_numpy(y_pass[idx]).to(dev)
            yr = torch.from_numpy(y_reg[idx]).to(dev)
            yh = torch.from_numpy(y_hyg[idx]).to(dev)
            yc = torch.from_numpy(y_rem[idx]).to(dev)
            ya = torch.from_numpy(y_aux[idx]).to(dev)

            model.train()
            bs = min(self.config.batch_size, n)
            for _ in range(n_epochs):
                perm = torch.randperm(n, device=dev)
                for start in range(0, n, bs):
                    b = perm[start : start + bs]
                    opt.zero_grad()
                    out = model(Xt[b])
                    loss = (
                        F.binary_cross_entropy_with_logits(out["pass_logit"], yp[b])
                        + F.binary_cross_entropy_with_logits(out["reg_logit"], yr[b])
                        + F.mse_loss(out["hygiene"], yh[b])
                        + 0.25 * F.smooth_l1_loss(out["rem_tokens"], yc[b])
                    )
                    if self.config.use_aux_dynamics and "aux" in out:
                        loss = loss + self.config.aux_dynamics_weight * F.smooth_l1_loss(
                            out["aux"], ya[b]
                        )
                    loss.backward()
                    opt.step()

            model.eval()
            self.models_.append(model)
        return self

    def predict_batch(self, records: Sequence[dict[str, Any]]) -> list[ForesightPrediction]:
        import torch

        if not self.models_ or self.mean_ is None or self.std_ is None:
            raise RuntimeError("NeuralPRMEnsemble must be fit before calling predict_batch.")
        X, _ = extract_feature_matrix(records, mode=self.mode, include_embeddings=True)
        Xn = (X - self.mean_) / self.std_
        dev = torch.device(self.device)
        Xt = torch.from_numpy(Xn).to(dev)

        k = len(self.models_)
        n = Xn.shape[0]
        p_pass_m = np.zeros((k, n), dtype=np.float64)
        p_reg_m = np.zeros((k, n), dtype=np.float64)
        q_hyg_m = np.zeros((k, n), dtype=np.float64)
        c_rem_m = np.zeros((k, n), dtype=np.float64)
        dt_m = np.zeros((k, n), dtype=np.float64)
        th_m = np.zeros((k, n), dtype=np.float64)

        with torch.no_grad():
            for i, model in enumerate(self.models_):
                out = model(Xt)
                p_pass_m[i] = torch.sigmoid(out["pass_logit"]).cpu().numpy()
                p_reg_m[i] = torch.sigmoid(out["reg_logit"]).cpu().numpy()
                q_hyg_m[i] = out["hygiene"].cpu().numpy()
                c_rem_m[i] = out["rem_tokens"].cpu().numpy() * 10000.0
                if "aux" in out:
                    aux_np = out["aux"].cpu().numpy()
                    dt_m[i] = aux_np[:, 0]
                    th_m[i] = aux_np[:, 1]

        val_m = scalarize_value(p_pass_m, p_reg_m, q_hyg_m, self.config)
        preds: list[ForesightPrediction] = []
        for j in range(n):
            mv = tuple(round(float(val_m[i, j]), 5) for i in range(k))
            preds.append(
                ForesightPrediction(
                    p_pass=round(float(np.mean(p_pass_m[:, j])), 5),
                    p_reg=round(float(np.mean(p_reg_m[:, j])), 5),
                    q_hygiene=round(float(np.mean(q_hyg_m[:, j])), 5),
                    c_rem=round(float(np.mean(c_rem_m[:, j])), 2),
                    value=round(float(np.mean(val_m[:, j])), 5),
                    sigma=round(float(np.std(val_m[:, j])), 5),
                    delta_tests_next=round(float(np.mean(dt_m[:, j])), 5),
                    delta_thrash_next=round(float(np.mean(th_m[:, j])), 5),
                    member_values=mv,
                )
            )
        return preds

    def save_checkpoint(self, path: Path) -> None:
        import torch

        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "mode": self.mode,
            "config": self.config.__dict__,
            "feature_names": self.feature_names_,
            "in_dim": len(self.feature_names_),
            "mean": self.mean_.tolist() if self.mean_ is not None else None,
            "std": self.std_.tolist() if self.std_ is not None else None,
            "state_dicts": [m.state_dict() for m in self.models_],
        }
        torch.save(payload, path)
        meta_path = path.with_suffix(".meta.json")
        meta_path.write_text(
            json.dumps(
                {
                    "mode": self.mode,
                    "n_ensemble": len(self.models_),
                    "in_dim": len(self.feature_names_),
                    "use_aux_dynamics": self.config.use_aux_dynamics,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
