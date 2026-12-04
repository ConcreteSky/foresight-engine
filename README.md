# Execution-Grounded Foresight Engine

An empirical study and interactive benchmark of pre-commit Process Reward Models (PRMs), AST call-graph analysis, and budget-aware tree search for Python coding agents.

- **Repository:** [https://github.com/ConcreteSky/foresight-engine](https://github.com/ConcreteSky/foresight-engine)
- **Live Web Lab:** [https://foresight-engine-two.vercel.app](https://foresight-engine-two.vercel.app)
- **Write-up & Analysis:** [Technical write-up](docs/TECHNICAL_REPORT.md) · [Benchmarks & Ablations](docs/BENCHMARKS.md) · [Error Analysis](docs/ERROR_ANALYSIS.md)

---

## Project Overview
This project investigates whether a lightweight, execution-grounded Process Reward Model can score proposed Python patches *before* running tests, guide budget-aware backtracking and worktree forking, and generalize across unseen repositories without data leakage. It combines an import-qualified Python AST call-graph, `ruff` static diagnostics, a `< 25 MB` pure-Python inference runtime, isolated `git worktree` rollback, and a React + FastAPI interactive Web Lab.

### Key Findings
- **Dataset scale & leakage-checked validation:** Evaluated across **1,500 held-out SWE-agent issues** (**8,570 trajectories**, **725 distinct Python repositories**, **188,917 step records**) using 10-fold repo-disjoint Leave-One-Repo-Out (LORO) cross-validation and paired bootstrap tests (`B = 2,000`).
- **Token efficiency & regression reduction under equal budgets:** In offline rollout replay under a `40,000`-token cap, Foresight Tree Search reduces token spend by **`-13.6%`** (`-4,191` mean tokens, `p < 0.001`), raises Clean-Pass rate by **`+2.07 pp`** (`10.33%` vs. `8.27%`, `p < 0.001`), and cuts test regressions by **`-2.53 pp`** (`4.27%` vs. `6.80%`, `p < 0.001`) relative to `Best-of-N (40k cap)`.
- **Shortcut learning & credit assignment in episode-level labels:** `77.14%` of all steps (`145,734 / 188,917`; `81.18%` of failure labels) are labeled bad solely by inheriting final episode outcomes rather than step-level errors. Masking trajectory progress and remaining budget (`step_frac`, `tokens_rem_frac`) drops deployed AUROC from **`0.6970`** to **`0.5598`** (and a 3-feature logistic baseline reaches **`0.6791`**), while tabular `HistGradientBoosting` (`0.6941` / `0.6990` with `bge-small` cosine scalars) consistently outperforms a 5-model PyTorch Neural PRM (`0.6808` / `0.6815`) on Colab T4 GPU.

---

## System Architecture
```text
Proposed Edit (unified diff)
       │
       ▼
┌────────────────────────────────────────┐
│ Import-Qualified AST Call-Graph & Diff │  symbol -> callers (incremental re-parse)
│ (Source vs. Test Diff + Ruff + Thrash) │  strict PRE_COMMIT_COLS (prefix-invariant)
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
│ Non-Polluting Tree Rollback + Summary  │  (n_fail <= 2, hysteresis, summary)
└───────────────────┬────────────────────┘
                    │
                    ▼
┌────────────────────────────────────────┐
│ Compact JSON Artifacts -> FastAPI API  │  React + TS Web Lab (<25 MB)
└────────────────────────────────────────┘
```

Both the Web Lab **Try It Live** tab and `foresight eval-step` emit deterministic plain-English explanations (`explain_decision`) above a collapsed-by-default **Details** panel for raw scores, thresholds, and AST/diff metrics.

---

## Benchmarks (`nebius/SWE-agent-trajectories`, v3.0 Leakage-Checked)

Evaluated on **1,500 issues / 725 repos / 188,917 steps** under 10-fold repo-disjoint LORO with prefix-invariant budget constants (`MAX_STEP_BUDGET = 30`, `MAX_TOKEN_BUDGET = 40,000`), import-qualified AST call-graphs across **45 mirrored repos**, and per-step token accounting. Full protocol details are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### Gate 0A — Cross-Repo LORO Calibration & Model Comparison (v2.0 → v3.0)
| Metric / Model | v2.0 (350 issues · 250 repos) | **v3.0 (1,500 issues · 725 repos)** |
| :--- | :---: | :---: |
| **3-Feature Logistic Regression (`step_frac`, `source_diff_lines`, `test_diff_ratio`)** | — | `0.6791` (2-feat: `0.6761`) |
| **CPU Tabular 5-Model LORO AUROC (15 scalars)** | `0.6939` | **`0.6970`** (`+0.0179` vs. 3-feat LR) |
| **Content-Only Deployed Model (`step_frac`, `tokens_rem_frac` masked)** | — | **`0.5598`** (`-0.1373` vs. full) |
| Calibrated Veto Precision / Base Failure Rate | `98.69%` / `94.18%` | **`98.95%`** / `95.03%` (`+3.92 pp` lift) |
| Veto Recall on Failing Steps / False-Veto Rate on Wins | `19.91%` / `4.26%` | **`8.81%`** / **`1.79%`** |
| Worktree Fork Rate / Thresholds | `14.99%` ($\delta=0.0455, \sigma=0.0222$) | **`14.99%`** ($\delta=0.0505, \sigma=0.0115$) |
| Expected Calibration Error (Before → After Platt Scaling) | `0.0131 → 0.0064` | **`0.0102 → 0.0040`** |
| **Colab T4 GPU Tabular (15 feat → +3 `bge-small` Cosine Scalars)\*** | `0.6936` (15 feat) | **`0.6941` → `0.6990`** (`+0.0049`; Veto Prec `98.76% → 99.04%`) |
| **Colab T4 GPU 5-Model PyTorch Neural PRM (No Aux / With Aux)** | `0.6197` / `0.6084` | **`0.6808` / `0.6815`** (`+0.0007`) |

\*Colab extracted features without the 45 local bare repo mirrors, yielding a `0.6941` matched 15-feature baseline; adding 3 Pre-Commit `BAAI/bge-small-en-v1.5` cosine scalars on that exact table lifted AUROC to `0.6990` (`+0.0049`). See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the full scaling curve and alternative per-step target audit.

### Data-Scaling Curve (10-Fold LORO, CPU Tabular PRM, `seed = 42`)
| Scale (Issues) | Trajectories | Resolved Trajs | Step Records | Repos | LORO AUROC | Veto Precision | Raw ECE |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `350` | `1,994` | `205` | `43,581` | `236` | `0.6619` | `97.61%` | `0.0106` |
| `750` | `4,293` | `449` | `93,303` | `443` | `0.6760` | `98.34%` | `0.0107` |
| **`1,500`** | **`8,570`** | **`828`** | **`188,917`** | **`725`** | **`0.6970`** | **`98.95%`** | **`0.0102`** |

### Gate 0B — Equal Token Cap (40k) — Offline Rollout Replay (1,500 Held-Out Issues, Real Step Tokens)
![4-Way Equal Token Cap Offline Replay](docs/figures/fig2_matched_token_benchmark.png)

| Policy | Clean-Pass Rate (95% CI) | Raw Pass Rate | Regression Rate (95% CI) | Mean Tokens | Mean Steps\* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Strong Heuristic Baseline | `7.53%` `[6.27%, 8.87%]` | `8.00%` | `3.07%` `[2.20%, 4.00%]` | `14,263` | `41.52` |
| Best-of-N (40k cap) | `8.27%` `[7.00%, 9.67%]` | `8.80%` | `6.80%` `[5.53%, 8.07%]` | `30,902` | `87.63` |
| Depth-1 PRM ($M_{\text{pre}}$ only) | `10.13%` `[8.67%, 11.67%]` | `10.60%` | `4.20%` `[3.27%, 5.20%]` | `29,457` | `83.37` |
| **Foresight Tree Search (Full)** | **`10.33%`** `[8.87%, 11.80%]` | `10.80%` | **`4.27%`** `[3.27%, 5.33%]` | **`26,711`** | `42.56` |

#### Paired Bootstrap Δ Significance Tests (`B = 2000`, `seed = 42`, `N = 1,500` issues)
| Comparison | Clean-Pass Δ (95% CI, `p`) | Regression Δ (95% CI, `p`) | Mean Tokens Δ (95% CI, `p`) |
| :--- | :---: | :---: | :---: |
| **Foresight − Strong Heuristic** | **`+2.80 pp`** `[+1.60, +4.00]` (`p < 0.001`) | `+1.20 pp` `[+0.13, +2.33]` (`p = 0.029`) | `+12,448` `[+11,985, +12,903]` (`p < 0.001`) |
| **Foresight − Best-of-N (40k cap)** | **`+2.07 pp`** `[+0.93, +3.27]` (`p < 0.001`) | **`-2.53 pp`** `[-3.87, -1.27]` (`p < 0.001`) | **`-4,191`** `[-4,587, -3,804]` (`p < 0.001`, `-13.6%`) |
| **Depth-1 PRM − Best-of-N (40k cap)** | **`+1.87 pp`** `[+0.73, +3.07]` (`p = 0.001`) | **`-2.60 pp`** `[-3.80, -1.33]` (`p < 0.001`) | **`-1,445`** `[-1,904, -970]` (`p < 0.001`, `-4.7%`) |
| **Foresight − Depth-1 PRM** | `+0.20 pp` `[-0.67, +1.00]` (`p = 0.684`) | `+0.07 pp` `[-0.87, +0.93]` (`p = 0.976`) | **`-2,746`** `[-3,160, -2,334]` (`p < 0.001`, `-9.3%`) |

Foresight Tree Search uses **`-13.6%` (`-4,191` mean tokens**, `26,711` vs. `30,902`) fewer tokens than `Best-of-N (40k cap)` and **`-9.3%` (`-2,746` mean tokens**, `26,711` vs. `29,457`) fewer tokens than `Depth-1 PRM`. \*`Mean Steps` sums executed steps across probed/aborted rollouts per issue and excludes unexecuted vetoed/forked steps, while `Mean Tokens` includes fork, veto, and backtrack token costs. Gate 0B evaluates policies by replaying pre-recorded multi-rollout trajectories offline.

### Feature-Group Ablation & Within-Issue Ranking
- **1-seed direct `y_unverified_failure` 10-fold LORO ablation:** `0.7502` (full 15 features) vs. `0.5809` (`-0.1694`) without progress/budget, `0.7223` (`-0.0280`) without AST/`ruff`, `0.7495` without prior telemetry, and `0.7525` without diff hygiene.
- **Within-issue ranking (`267` mixed-outcome issues):** `0.7574` mean AUROC (`0.7495` median, `95.88% > 0.50`).
- **Details:** Full ablation setup, alternative per-step target evaluation (`y_reg`, `y_hygiene_bad`, `y_combined_step_bad`, `y_step_pass_delta`), and figures are in [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## API Reference (`api/index.py` — Pure FastAPI + Pydantic, `< 25 MB` Bundle)
| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/api/health` | `GET` | Service liveness & artifact/PRM readiness (zero hardware/OS metadata). |
| `/api/trajectories` | `GET` | List of 15 exported held-out recorded multi-rollout trajectories. |
| `/api/trajectories/{instance_id}` | `GET` | Detailed step-by-step rollout records for a specific SWE-agent issue. |
| `/api/replays` | `GET` | Side-by-side Unsteered vs. Foresight-Steered offline replay timelines. |
| `/api/benchmarks` | `GET` | LORO AUROC, risk-coverage curve, 4-way replay metrics, paired CIs, and scaling curve. |
| `/api/index-repo` | `POST` | Instant Blast-Radius X-Ray: indexes local `.py` files and ranks top 5 riskiest symbols. |
| `/api/evaluate` | `POST` | Live single-step Pre-Commit `M_pre` evaluation via `PurePythonPRMEnsemble` + AST graph. |
| `/api/branch-foresight` | `POST` | Mode A: real candidate-diff comparison & deterministic hunk/file ablation. |
| `/api/load-github-project` | `POST` | Parallel public GitHub repo/PR loader returning indexed `.py` files, diff, and X-Ray symbols. |
| `/api/generate-branches` | `POST` | Mode B (BYOK): generates 3 competing LLM unified diffs (`openai`/`gemini`/`groq`/`openrouter`) and prunes them live with Foresight. |
| `/api/simulate-step` | `POST` | Multi-step controller trace simulator over user-supplied steps & observed test deltas. |
| `/api/fetch-pr-diff` | `POST` | Public GitHub PR `.diff` fetcher with source/test split metrics. |

---

## Tech Stack
- **Core & ML:** Python 3.12, `scikit-learn` (`HistGradientBoosting`), PyTorch (`notebooks/train_colab.ipynb`), DuckDB, PyArrow/Parquet, Python `ast`, `ruff`
- **API & Deployment:** FastAPI, Pydantic, Vercel Serverless Python + Static SPA
- **Frontend:** React 19, TypeScript, Vite, Vitest, Testing Library, SVG 2D Canvas

---

## Agent Adapter Interface (Reference Implementation)
`ForesightAgentWrapper` wires the pure-Python PRM, incremental AST call-graph, and non-polluting `git write-tree` / `git worktree` rollback into a standard edit-test loop:

```python
from pathlib import Path
from foresight.agent_adapter import ExecutionOutcome, ForesightAgentWrapper, ProposedEdit
from foresight.pure_prm import PurePythonPRMEnsemble

bundle = PurePythonPRMEnsemble.load_bundle(Path("artifacts/prm_weights.json"))
wrapper = ForesightAgentWrapper(
    repo_dir=Path("/path/to/repo"),
    pre_model=bundle["pre"],
    post_model=bundle["post"],
)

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
    print(result.feedback_message)
```

---

## Reproducibility
```bash
python -m venv .venv
# Activate .venv, then:
pip install -e ".[local,dev]"
pytest

# Full v3.0 local CPU pipeline (1,500 issues / 8,570 trajectories / 725 repos / 188,917 steps)
python scripts/download_trajectories.py --max-issues 1500 --max-trajectories 9000 --max-rollouts-per-issue 6 --max-scan 120000
python scripts/extract_features.py --db-path data/foresight.duckdb --out-parquet data/step_features.parquet --mirrors-dir data/repo_mirrors --use-ruff --workers 4
python scripts/train_ensemble.py --features data/step_features.parquet --out-dir checkpoints --skip-neural --scaling-curve-out artifacts/exp0a/scaling_curve.json
python scripts/run_exp0b_benchmark.py --features data/step_features.parquet --out artifacts/exp0b_benchmark.json
python scripts/bootstrap_ci.py --in-json artifacts/exp0b_benchmark.json --out-json artifacts/bootstrap_ci.json --resamples 2000 --seed 42
python scripts/analyze_errors.py --features data/step_features.parquet --out-md docs/ERROR_ANALYSIS.md --out-json artifacts/error_analysis.json
python scripts/export_web_artifacts.py --data-tier production --max-issues 15
python scripts/generate_figures.py --artifacts-dir artifacts --out-dir docs/figures

# Frontend tests & build
cd frontend && npm ci && npm test && npm run build
```

For `cloud_gpu` training with frozen `BAAI/bge-small-en-v1.5` semantic cosine scalars and the 5-model PyTorch PRM ensemble, run [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) on Google Colab.

---

## Open Research Problems & Limitations
1. **Credit Assignment in Episode-Level Supervision:** Because `77.14%` of all steps (`81.18%` of failure labels) inherit the parent episode's final failure (`95.03%` base rate), trajectory progress and budget account for most of the tabular AUROC (`0.6970` full vs. `0.5598` content-only; `0.6791` for a 3-feature logistic baseline). Alternative per-step targets (`y_reg`, static hygiene, and test-run pass deltas) did not meet the replacement bar (full audit in [docs/BENCHMARKS.md](docs/BENCHMARKS.md)), pointing to counterfactual per-step execution labels as the primary open research direction.
2. **Offline Replay vs. Live Closed-Loop Adaptation:** Gate 0B evaluates policies by replaying pre-recorded trajectories under a 40k-token cap, which measures pruning and selection over fixed rollouts but does not capture how a live coding agent adapts its subsequent edits after a veto or backtrack. The closed-loop Docker harness and runbook are documented in [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
3. **Conservative Pre-Commit Recall:** At the calibrated `15%` fork cap, the veto gate achieves `98.95%` precision (`+3.92 pp` over base rate) and `1.79%` false-veto rate on wins, but triggers on only `8.81%` of failing steps—a deliberate precision-first operating point that leaves most step-level errors to post-execution verification.
4. **Static Analysis & Representation Boundaries:** Import-qualified Python AST call-graphs cannot resolve dynamic dispatch or reflection, and frozen `bge-small` cosine scalars add modest tabular lift (`+0.0049` AUROC on Colab T4) while a 5-model MLP (`0.6815`) still trails `HistGradientBoosting` (`0.6941` / `0.6990`), motivating fine-tuned diff-aware code encoders in future work.

---

## Documentation & License
- [Technical write-up (v3.0 + 5 Figures)](docs/TECHNICAL_REPORT.md)
- [Deep Error Analysis & Failure-Mode Taxonomy](docs/ERROR_ANALYSIS.md)
- [Architecture & Math](docs/ARCHITECTURE_AND_MATH.md)
- [Benchmarks & Ablations](docs/BENCHMARKS.md)
- [Data Sources & Provenance](docs/DATA_SOURCES.md)
