# Execution-Grounded Foresight Engine

An end-to-end AI systems & research project implementing a **Multi-Horizon Implicit World Model**, **Budget-Aware Additive Backtracking**, and **Uncertainty-Gated Git Worktree Tree Search** for AI coding agents trained on real multi-rollout SWE-agent trajectories.

- **Repository:** [https://github.com/ConcreteSky/foresight-engine](https://github.com/ConcreteSky/foresight-engine)
- **Live Web Lab:** [https://foresight-engine.vercel.app](https://foresight-engine.vercel.app)

---

## Project Overview
Autonomous coding agents frequently drift into bloated, syntax-broken, or regression-inducing patches ("silent dogshit") before running expensive test suites. The **Execution-Grounded Foresight Engine** evaluates every proposed edit **before execution** using cached Python AST call-graph blast radius, separated source/test diff metrics, and execution telemetry—vetoing confident drops, backtracking cleanly via an additive budget-aware retry value ($V_{\text{retry}}$) when post-execution viability collapses, and selectively forking 2 isolated `git worktree` branches only on calibrated epistemic uncertainty blind spots.

### Key Features
- **Zero-Leakage Pre/Post Schema (`src/foresight/schema.py`):** Strictly separates `PRE_COMMIT_COLS` ($M_{\text{pre}}$) from `POST_EXEC_COLS` ($M_{\text{post}}$) with automated leakage assertions and repo-disjoint Leave-One-Repo-Out (LORO) cross-validation.
- **Cached Base-Commit AST Call-Graph (`src/foresight/ast_graph.py`):** Builds `symbol -> callers` once per `base_commit` and incrementally re-parses only the 1–3 modified files (`0.83 ms`/step), with graceful broken-syntax resilience (`ast_parse_ok = 0`).
- **Multi-Head PRM Ensemble & LORO Calibration (`model.py`, `calibration.py`):** 5-model CPU `HistGradientBoosting` baseline + 5-model PyTorch Multi-Head PRM (`p_pass`, `p_reg`, `q_hygiene`, `c_rem`, and toggleable Auxiliary Next-Step Dynamics head) with LORO selective risk-coverage threshold tuning.
- **Additive Backtracking & Worktree Isolation (`tree_search.py`, `worktree.py`):** Fixes negative-value division bugs and infinite loops ($N_{\max}=2$, progress score $\text{prog}(s_k) \in [0, 3]$, hysteresis), executes parallel worktrees via `python -I` + explicit `PYTHONPATH` or Docker `/testbed`, and injects `[Foresight Backtrack Summary]` on rollback.
- **Drop-In CLI Middleware (`cli.py`) & 2D Foresight Horizon Web Lab (`frontend/`):** Interactive 3-tab scientific UI serving real exported multi-rollout trees, side-by-side replays, and LORO benchmark charts via a pure FastAPI + Pydantic Vercel API (`< 25 MB` bundle).

---

## System Architecture
```text
Proposed Edit (unified diff)
       │
       ▼
┌────────────────────────────────────────┐
│ Cached AST Call-Graph & Diff Splitter  │  symbol -> callers (0.83 ms incremental)
│ (Source vs. Test Diff + Ruff + Thrash) │  strict PRE_COMMIT_COLS (zero leakage)
└───────────────────┬────────────────────┘
                    │
                    ▼
┌────────────────────────────────────────┐
│ 5-Model Multi-Head PRM Ensemble (M_pre)│  p_pass, p_reg, q_hygiene, c_rem, sigma
└───────────────────┬────────────────────┘
                    │
        ┌───────────┼───────────┐
        ▼           ▼           ▼
    [ VETO ]    [ FORK 2 ]  [ COMMIT ]
  (re-propose) (blind spot)  (0 extra)
                    │
                    ▼
┌────────────────────────────────────────┐
│ Isolated Git Worktrees + Post-Exec     │  M_post + Additive V_retry Backtrack
│ Telemetry & Context Rollback           │  (n_fail <= 2, hysteresis, summary)
└───────────────────┬────────────────────┘
                    │
                    ▼
┌────────────────────────────────────────┐
│ Compact JSON Artifacts -> FastAPI API  │  2D Foresight Horizon React + TS UI
└────────────────────────────────────────┘
```

---

## Verified Real Benchmarks (`nebius/SWE-agent-trajectories`, `local_cpu`)

Evaluated on **684 real multi-rollout trajectories** (**120 issues**, **94 distinct Python repos**, **15,357 step records**) under strict repo-disjoint 10-fold LORO cross-validation at an identical **40,000-token budget**:

### Gate 0A — Cross-Repo LORO Calibration (CPU Tabular Baseline)
| Metric | Verified Value |
| :--- | :---: |
| Overall Cross-Repo AUROC (94 repos, zero overlap) | **`0.6853`** *(5/10 folds $\ge 0.72$, peak `0.8097`)* |
| Calibrated Veto Precision ($\delta_{\text{veto}}=0.1062, \sigma_{\text{fork}}=0.0391$) | **`98.9%`** |
| Worktree Fork Rate | **`15.0%`** (meets $\le 15\%$ cap) |
| Selective Risk (10% → 100% coverage) | **`2.08%` → `6.69%`** |

### Gate 0B — 4-Way Matched-Token-Budget Comparison (120 Held-Out Issues)
| Policy | Clean-Pass Rate | Raw Pass Rate | Regression Rate | Mean Tokens | Mean Steps |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Strong Heuristic Baseline | `5.00%` | `13.33%` | `47.50%` | `23,272` | `15.12` |
| Matched-Token Best-of-N | `5.83%` | `13.33%` | `57.50%` | `36,540` | `26.10` |
| Depth-1 PRM ($M_{\text{pre}}$ only) | `5.00%` | `11.67%` | `49.17%` | `36,930` | `25.64` |
| **Foresight Tree Search (Full)** | **`5.83%`** | `11.67%` | **`44.17%`** | `37,667` | **`13.97`** |

Full per-fold breakdowns and ablation analysis are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## API Reference (`api/index.py`)
| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/api/health` | `GET` | Service liveness & artifact readiness (zero hardware/OS metadata). |
| `/api/trajectories` | `GET` | List of real held-out multi-rollout Foresight trees. |
| `/api/trajectories/{instance_id}` | `GET` | Detailed node-by-node tree for a specific SWE-agent issue. |
| `/api/replays` | `GET` | Side-by-side Unsteered vs. Foresight-Steered timelines & tokens saved. |
| `/api/benchmarks` | `GET` | Real LORO AUROC, selective risk-coverage curve, 4-way metrics & dataset stats. |

---

## Tech Stack
- **Core & ML:** Python 3.12, `scikit-learn` (`HistGradientBoosting`), PyTorch (`notebooks/train_colab.ipynb`), DuckDB, PyArrow/Parquet, Python `ast`, `ruff`
- **API & Deployment:** FastAPI, Pydantic, Vercel Serverless Python + Static SPA
- **Frontend:** React 19, TypeScript, Vite, Vitest, Testing Library, SVG 2D Canvas

---

## Quickstart: Wrapping Your Coding Agent
Drop `ForesightAgentWrapper` directly into any OpenAI-compatible, SWE-agent, or OpenHands edit-test loop:

```python
from pathlib import Path
from foresight.agent_adapter import ExecutionOutcome, ForesightAgentWrapper, ProposedEdit

wrapper = ForesightAgentWrapper(repo_dir=Path("/path/to/repo"))

edit = ProposedEdit(
    step_idx=1,
    action_summary="Guard division by zero in math_ops.py",
    unified_diff="diff --git a/math_ops.py b/math_ops.py\n+++ b/math_ops.py\n+    if b == 0: return None\n",
    file_updates={"math_ops.py": "def safe_div(a, b):\n    if b == 0:\n        return None\n    return a / b\n"},
)

def run_tests(repo_path: Path) -> ExecutionOutcome:
    # Run pytest in repo_path (or isolated worktree) and return ExecutionOutcome(...)
    ...

result = wrapper.step(edit, run_tests)
if result.decision in {"VETO", "BACKTRACKED"}:
    # Inject result.feedback_message ([Foresight Backtrack Summary] or Pre-Commit Veto) into agent history
    print(result.feedback_message)
```

---

## Reproducibility
```bash
python -m venv .venv
# Activate .venv, then:
pip install -e ".[dev]"
pytest

# Full local CPU pipeline (684 real trajectories across 94 repos)
python scripts/download_trajectories.py --max-issues 120 --max-trajectories 720 --max-rollouts-per-issue 6 --max-scan 8000
python scripts/extract_features.py --db-path data/foresight.duckdb --out-parquet data/step_features.parquet
python scripts/train_ensemble.py --features data/step_features.parquet --out-dir checkpoints
python scripts/run_exp0b_benchmark.py --features data/step_features.parquet --out checkpoints/exp0b_benchmark.json
python scripts/export_web_artifacts.py --data-tier production --max-issues 15

# Frontend tests & build
cd frontend && npm ci && npm test && npm run build
```

For full `cloud_gpu` training with frozen `BAAI/bge-small-en-v1.5` dense code embeddings and the 5-model PyTorch Multi-Head PRM Ensemble, run [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) on Google Colab Pro.

---

## Honest Known Limitations
1. **CPU Tabular AUROC Below `0.72` Target (`0.6853`):** Without dense code embeddings (`bge-small` / `Qwen-Coder` on `cloud_gpu`), static AST/diff features alone generalize unevenly to domain-shifted repositories such as `iterative/dvc` (`0.4860`), even though 5/10 repo-disjoint folds exceed `0.72` (up to `0.8097`).
2. **Independent Tree Heads for Auxiliary Dynamics:** In the CPU `HistGradientBoosting` baseline, each target head is fit independently, so the Auxiliary Next-Step Dynamics head provides no shared-trunk regularization gain (`0.6853` vs. `0.6853`). Shared-trunk gains require the PyTorch ensemble in `notebooks/train_colab.ipynb`.
3. **Offline Multi-Rollout Replay for Exp 0B:** The 120-issue 4-way benchmark evaluates policies over real logged SWE-agent sibling rollouts under matched token budgets rather than live LLM re-generation inside Docker containers.

## Documentation & License
- [Technical Report (Workshop Paper + 4 Figures)](docs/TECHNICAL_REPORT.md)
- [Deep Error Analysis & Failure-Mode Taxonomy](docs/ERROR_ANALYSIS.md)
- [Architecture & Math](docs/ARCHITECTURE_AND_MATH.md)
- [Benchmarks & Ablations](docs/BENCHMARKS.md)
- [Data Sources & Provenance](docs/DATA_SOURCES.md)
- Licensed under the **MIT License** — see [LICENSE](LICENSE).
