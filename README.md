# Execution-Grounded Foresight Engine

Pre-commit risk scoring, AST call-graph analysis, and budget-aware backtracking for coding agents.

- **Repository:** [https://github.com/ConcreteSky/foresight-engine](https://github.com/ConcreteSky/foresight-engine)
- **Live Web Lab:** [https://foresight-engine-two.vercel.app](https://foresight-engine-two.vercel.app)

---

## Project Overview
Before a coding agent runs tests on a proposed Python patch, Foresight parses the modified files with an import-qualified AST call-graph and scores the edit with a 5-model `HistGradientBoosting` ensemble trained on 2,027 real SWE-agent trajectories. Based on the predicted risk and ensemble disagreement, it either commits the edit, vetoes it before execution, forks two isolated git worktrees on uncertain steps, or rolls back to an earlier snapshot when tests regress.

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

## Verified Real Benchmarks (`nebius/SWE-agent-trajectories`, `local_cpu`, v2.0 Leak-Free)

Evaluated on **2,027 real multi-rollout trajectories** (**350 issues**, **250 distinct Python repos**, **43,943 step records**) under strict repo-disjoint 10-fold LORO cross-validation with **prefix-invariant** budget features (`MAX_STEP_BUDGET = 30`, `MAX_TOKEN_BUDGET = 40,000`), non-circular `y_hygiene`, import-qualified AST call-graph across 20 blobless-mirrored repos (`2,147` non-zero fan-in steps, `7,299` non-zero `ruff` steps, `14,586` parsed edit steps), and real per-step token accounting:

### Gate 0A — Cross-Repo LORO Calibration (v1.1 → v2.0 Leak-Free)
| Metric | v1.1 (had length confound) | **v2.0 (Strictly Leak-Free)** |
| :--- | :---: | :---: |
| **CPU Tabular 5-Model LORO AUROC (15 engineered scalars)** | `0.7378` | **`0.6939`** *(peak fold `0.7759`, `tobymao/sqlglot` `0.9094`)* |
| **Colab T4 GPU 5-Model PyTorch + 384-d `bge-small` (No Aux / With Aux)** | _Pending_ | **`0.6197`** / **`0.6084`** *(Aux $\Delta = -0.0113$; proves tabular scalars generalize better cross-repo)* |
| Calibrated Veto Precision / Base Failure Rate | `100.0%` / `94.14%` | **`98.69%`** / `94.18%` |
| Veto Recall on Failing Steps / False-Veto Rate | `9.59%` / `0.00%` | **`19.91%`** / **`4.26%`** |
| Worktree Fork Rate / Thresholds | `14.99%` ($\delta=0.1032, \sigma=0.0253$) | **`14.99%`** ($\delta=0.0455, \sigma=0.0222$) |
| Selective Risk (10% → 100%) / ECE (Platt) | `1.75% → 6.76%` / `0.0095` | **`1.80% → 6.98%`** / **`0.0064`** |

### Gate 0B — Equal Token Cap (40k) — Offline Rollout Replay (350 Held-Out Issues, Real Step Tokens)
| Policy | Clean-Pass Rate (95% CI) | Raw Pass Rate | Regression Rate (95% CI) | Mean Tokens | Mean Steps |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Strong Heuristic Baseline | `11.43%` `[8.29%, 14.57%]` | `12.29%` | `4.29%` `[2.29%, 6.57%]` | `14,674` | `43.13` |
| Matched-Token Best-of-N | `11.43%` `[8.29%, 14.57%]` | `12.00%` | `7.14%` `[4.57%, 10.00%]` | `30,674` | `88.82` |
| Depth-1 PRM ($M_{\text{pre}}$ only) | **`14.57%`** `[10.86%, 18.29%]` | `14.86%` | `4.29%` `[2.29%, 6.29%]` | `22,444` | `65.16` |
| **Foresight Tree Search (Full)** | **`14.00%`** `[10.57%, 17.43%]` | `14.00%` | **`3.71%`** `[1.71%, 5.71%]` | `22,777` | **`32.87`** |

Note: Gate 0B evaluates policies by replaying pre-recorded multi-rollout trajectories offline; it is an offline proxy and does not capture how a live agent's subsequent steps would change after a veto or backtrack. The step reduction (`32.87` vs. `88.82` steps) is measured under offline replay, and 95% CIs are computed with `B = 2000` paired bootstrap resamples (`scripts/bootstrap_ci.py`, `seed = 42`). Full breakdowns are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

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
pip install -e ".[local,dev]"
pytest

# Full local CPU pipeline (350 issues / 2,027 real trajectories across 250 repos)
python scripts/download_trajectories.py --max-issues 350 --max-trajectories 2100 --max-rollouts-per-issue 6 --max-scan 25000
python scripts/extract_features.py --db-path data/foresight.duckdb --out-parquet data/step_features.parquet --mirrors-dir data/repo_mirrors
python scripts/train_ensemble.py --features data/step_features.parquet --out-dir checkpoints --skip-neural
python scripts/run_exp0b_benchmark.py --features data/step_features.parquet --out checkpoints/exp0b_benchmark.json
python scripts/analyze_errors.py --features data/step_features.parquet --out-md docs/ERROR_ANALYSIS.md
python scripts/export_web_artifacts.py --data-tier production --max-issues 15
python scripts/generate_figures.py --artifacts-dir artifacts --out-dir docs/figures

# Frontend tests & build
cd frontend && npm ci && npm test && npm run build
```

For full `cloud_gpu` training with frozen `BAAI/bge-small-en-v1.5` dense code embeddings and the 5-model PyTorch Multi-Head PRM Ensemble, run [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) on Google Colab Pro.

---

## Honest Known Limitations
1. **Sample-Size Uncertainty:** On 350 issues, small percentage differences between policies can fall within sampling noise; 95% bootstrap confidence intervals are reported alongside all Gate 0B rates.
2. **Neural vs. Tabular Ablation:** On Colab T4 GPU (`43,943` steps, `250` repos), the 5-model PyTorch MLP on frozen 384-dim `BAAI/bge-small-en-v1.5` embeddings scored `0.6197` LORO AUROC without Auxiliary Next-Step Dynamics and `0.6084` with it, below the 15-feature `HistGradientBoosting` ensemble (`0.6939`), so we deploy the compact `< 2 MB` tabular model.
3. **Offline Replay vs. Live Docker Evaluation:** Gate 0B replays logged multi-rollout trajectories offline. [scripts/run_closed_loop_eval.py](scripts/run_closed_loop_eval.py) implements the 10–15 issue `SWE-bench_Lite` Docker comparison (`Unsteered` vs. `ForesightAgentWrapper`) and requires a host with Docker Desktop or GitHub Codespaces plus an LLM API key.
4. **Top-20 Repo Mirroring & `gold_patch` Coverage:** The local v2.0 dataset mirrors the top 20 repositories (`2,147` non-zero `call_graph_fan_in` steps, `7,299` non-zero `ruff` steps). Because the 350 streamed `nebius/SWE-agent-trajectories` issues are disjoint from `SWE-bench_Lite`/`Verified`, `y_hygiene` uses the non-circular `post_exec_outcome` quality target documented in [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md).

## Documentation & License
- [Technical Report (Workshop Paper + 4 Figures)](docs/TECHNICAL_REPORT.md)
- [Deep Error Analysis & Failure-Mode Taxonomy](docs/ERROR_ANALYSIS.md)
- [Architecture & Math](docs/ARCHITECTURE_AND_MATH.md)
- [Benchmarks & Ablations](docs/BENCHMARKS.md)
- [Data Sources & Provenance](docs/DATA_SOURCES.md)
- Licensed under the **MIT License** — see [LICENSE](LICENSE).
