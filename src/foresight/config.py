"""Typed configuration dataclasses for the Execution-Grounded Foresight Engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for tabular and neural Multi-Head PRM ensembles."""

    n_ensemble: int = 5
    hidden_dim: int = 128
    dropout: float = 0.15
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 30
    batch_size: int = 128
    use_aux_dynamics: bool = True
    aux_dynamics_weight: float = 0.25
    embedding_dim: int = 16
    random_seed: int = 42
    # Scalarized value weights: V(s) = p_pass - w_reg * p_reg + w_q * q_hygiene
    w_reg: float = 0.65
    w_q: float = 0.25


@dataclass(frozen=True)
class GatingConfig:
    """Pre-commit 3-way gate thresholds (single source of truth from v3.0 LORO calibration)."""

    delta_veto: float = 0.05621
    sigma_fork: float = 0.01115
    max_fork_rate: float = 0.15
    max_forks_per_issue: int = 2
    c_fork: float = 2500.0  # Expected token cost per forked worktree probe


@dataclass(frozen=True)
class BacktrackConfig:
    """Post-execution additive retry value & hysteresis parameters."""

    n_max: int = 2
    gamma_fail: float = 0.25
    lambda_bt: float = 1e-5  # Per-token overhead penalty for backtracking
    beta_prog: float = 0.12  # Penalty for discarding forward progress
    delta_hyst: float = 0.06  # Hysteresis margin to prevent oscillation
    c_overhead: float = 1200.0  # Token overhead to roll back and inject summary


@dataclass(frozen=True)
class BenchmarkConfig:
    """Equal Token Cap (40k) 4-way benchmark settings."""

    token_budget: float = 40000.0
    max_steps: int = 30
    target_issues: int = 50  # Smoke/CLI default; full v3.0 benchmark uses 1,500 issues
    max_worktrees: int = 2
    compute_env: str = "local_cpu"


@dataclass
class ForesightConfig:
    """Top-level configuration container."""

    model: ModelConfig = field(default_factory=ModelConfig)
    gating: GatingConfig = field(default_factory=GatingConfig)
    backtrack: BacktrackConfig = field(default_factory=BacktrackConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    data_dir: Path = field(default_factory=lambda: Path("data"))
    artifacts_dir: Path = field(default_factory=lambda: Path("artifacts"))
    cache_dir: Path = field(default_factory=lambda: Path("data/ast_cache"))
