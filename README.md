# Execution-Grounded Foresight Engine

An end-to-end AI systems & research project implementing a **Multi-Horizon Implicit World Model**, **Budget-Aware Additive Backtracking**, and **Uncertainty-Gated Git Worktree Tree Search** for AI coding agents trained on real multi-rollout SWE-agent trajectories.

- **Repository:** [https://github.com/ConcreteSky/foresight-engine](https://github.com/ConcreteSky/foresight-engine)
- **Live Web Lab:** [https://foresight-engine-two.vercel.app](https://foresight-engine-two.vercel.app)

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

### Gate 0B — 4-Way Matched-Token-Budget Comparison (350 Held-Out Issues, Real Step Tokens)
| Policy | Clean-Pass Rate | Raw Pass Rate | Regression Rate | Mean Tokens | Mean Steps |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Strong Heuristic Baseline | `11.43%` | `12.29%` | `4.29%` | `14,674` | `43.13` |
| Matched-Token Best-of-N | `11.43%` | `12.00%` | `7.14%` | `30,674` | `88.82` |
| Depth-1 PRM ($M_{\text{pre}}$ only) | **`14.57%`** | `14.86%` | `4.29%` | `22,444` | `65.16` |
| **Foresight Tree Search (Full)** | **`14.00%`** | `14.00%` | **`3.71%`** | `22,777` | **`32.87`** |

> Removing the future-length confound lowered raw scalar AUROC from `0.7378` to `0.6939` (honest causal signal) while **improving** downstream PRM Clean-Pass Rate from `12.86%` to **`14.00%`–`14.57%`** (**+2.57 to +3.14 pp** over Strong Heuristic and Best-of-N) and cutting executed steps by **2.7×** (`32.87` vs. `88.82`). Full breakdowns are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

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
1. **CPU Scalar Baseline vs. Cloud GPU Neural PRM:** In the local CPU `HistGradientBoosting` baseline (`0.6939` leak-free AUROC), each target head is fit independently (`with_aux == no_aux == 0.6939`). Reaching $\ge 0.72$ leak-free AUROC and measuring shared-trunk Auxiliary Next-Step Dynamics gains with full 384-dim `BAAI/bge-small-en-v1.5` embeddings requires running [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) on Google Colab Pro (`cloud_gpu`).
2. **Closed-Loop Docker Evaluation Requires Docker + LLM API Key:** [scripts/run_closed_loop_eval.py](scripts/run_closed_loop_eval.py) implements the full 10–15 issue `SWE-bench_Lite` Docker comparison (`Unsteered` vs. `ForesightAgentWrapper`), ready to run on any host with Docker Desktop or GitHub Codespaces and an LLM API key; the 350-issue Exp 0B table above is offline multi-rollout replay with real per-step token accounting.
3. **Top-20 Repo Mirroring & `gold_patch` Coverage:** The local v2.0 dataset mirrors the top 20 repositories (`2,147` non-zero `call_graph_fan_in` steps, `7,299` non-zero `ruff` steps). Because `nebius/SWE-agent-trajectories` covers open-source repos disjoint from `SWE-bench_Lite`/`Verified`, `y_hygiene` uses the non-circular post-execution episode quality score (`post_exec_outcome`) documented in [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md).

## Documentation & License
- [Technical Report (Workshop Paper + 4 Figures)](docs/TECHNICAL_REPORT.md)
- [Deep Error Analysis & Failure-Mode Taxonomy](docs/ERROR_ANALYSIS.md)
- [Architecture & Math](docs/ARCHITECTURE_AND_MATH.md)
- [Benchmarks & Ablations](docs/BENCHMARKS.md)
- [Data Sources & Provenance](docs/DATA_SOURCES.md)
- Licensed under the **MIT License** — see [LICENSE](LICENSE).
