# Execution-Grounded Foresight Engine

Pre-commit risk scoring, AST call-graph analysis, and budget-aware backtracking for coding agents.

- **Repository:** [https://github.com/ConcreteSky/foresight-engine](https://github.com/ConcreteSky/foresight-engine)
- **Live Web Lab:** [https://foresight-engine-two.vercel.app](https://foresight-engine-two.vercel.app)
- **Try It Live & CLI Output:** Both the Web Lab **Try It Live** tab and `foresight eval-step` emit deterministic plain-English explanation reasons (`explain_decision`); the Web Lab renders a plain-English verdict box above a collapsed-by-default **Details** panel for raw scores, thresholds, and AST/diff metrics.

---

## Project Overview
Before a coding agent runs tests on a proposed Python patch, Foresight parses the modified files with an import-qualified AST call-graph and scores the edit with a 5-model `HistGradientBoosting` ensemble trained on **8,570 real SWE-agent trajectories** across **725 Python repositories**. Based on the predicted risk and ensemble disagreement, it either commits the edit, vetoes it before execution, forks two isolated git worktrees on uncertain steps, or rolls back to a non-polluting git snapshot when tests regress.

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

---

## Benchmarks (`nebius/SWE-agent-trajectories`, v3.0 Leakage-Checked)

Evaluated on **8,570 multi-rollout trajectories** (**1,500 issues**, **725 distinct Python repos**, **188,917 step records**) under repo-disjoint 10-fold LORO cross-validation with prefix-invariant budget features (`MAX_STEP_BUDGET = 30`, `MAX_TOKEN_BUDGET = 40,000`), non-circular `y_hygiene`, import-qualified AST call-graphs across **45 blobless-mirrored repos** (`12,688` non-zero fan-in steps, `32,868` non-zero `ruff` steps, `65,863` parsed edit steps), and per-step token accounting:

### Gate 0A — Cross-Repo LORO Calibration & Model Comparison (v2.0 → v3.0)
| Metric / Model | v2.0 (350 issues · 250 repos) | **v3.0 (1,500 issues · 725 repos)** |
| :--- | :---: | :---: |
| **3-Feature Logistic Regression (`step_frac`, `source_diff_lines`, `test_diff_ratio`)** | — | `0.6791` (2-feat `step_frac`, `source_diff_lines`: `0.6761`) |
| **CPU Tabular 5-Model LORO AUROC (15 engineered scalars)** | `0.6939` | **`0.6970`** (`+0.0179` vs. 3-feat LR) |
| Calibrated Veto Precision / Base Failure Rate | `98.69%` / `94.18%` | **`98.95%`** / `95.03%` (`+3.92 pp` lift) |
| Veto Recall on Failing Steps / False-Veto Rate on Wins | `19.91%` / `4.26%` | **`8.81%`** / **`1.79%`** |
| Worktree Fork Rate / Thresholds | `14.99%` ($\delta=0.0455, \sigma=0.0222$) | **`14.99%`** ($\delta=0.0505, \sigma=0.0115$) |
| Expected Calibration Error (Before → After Platt Scaling) | `0.0131 → 0.0064` | **`0.0102 → 0.0040`** |
| **Colab T4 GPU Tabular (15 feat → +3 `bge-small` Cosine Scalars)\*** | `0.6936` (15 feat) | **`0.6941` → `0.6990`** (`+0.0049`; Veto Prec `98.76% → 99.04%`) |
| **Colab T4 GPU 5-Model PyTorch Neural PRM (No Aux / With Aux)** | `0.6197` / `0.6084` | **`0.6808` / `0.6815`** (`+0.0007`) |

\*Colab ran `extract_features.py` without the 45 local bare repo mirrors (`3.08%` edit steps with non-zero fan-in vs. `11.41%` locally), which is why Colab's matched 15-feature tabular baseline is `0.6941` (vs. `0.6970` locally with 45 mirrors). On that exact Colab feature table, adding the 3 Pre-Commit `BAAI/bge-small-en-v1.5` cosine scalars lifted AUROC by `+0.0049` (`0.6941` → `0.6990`) and veto precision by `+0.28 pp` (`98.76%` → `99.04%`).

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

Foresight Tree Search uses **`-13.6%` (`-4,191` mean tokens**, `26,711` vs. `30,902`) fewer tokens than `Best-of-N (40k cap)` and **`-9.3%` (`-2,746` mean tokens**, `26,711` vs. `29,457`) fewer tokens than `Depth-1 PRM`. \*`Mean Steps` sums executed steps across probed/aborted rollouts per issue and excludes unexecuted vetoed/forked steps, while `Mean Tokens` includes fork, veto, and backtrack token costs. Gate 0B evaluates policies by replaying pre-recorded multi-rollout trajectories offline; it is an offline proxy and does not capture how a live agent's subsequent steps would change after a veto or backtrack. Full breakdowns are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### Feature-Group Ablation & Within-Issue Ranking
- **1-seed direct `y_unverified_failure` 10-fold LORO ablation:** `0.7502` (full 15 features) vs. `0.5809` (`-0.1694`) without progress/budget, `0.7223` (`-0.0280`) without AST/`ruff`, `0.7495` without prior telemetry, and `0.7525` without diff hygiene.
- **Within-issue ranking (`267` mixed-outcome issues):** `0.7574` mean AUROC (`0.7495` median, `95.88% > 0.50`).
- **Details:** Full ablation setup, figures, and limitations are in [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md).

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

## Quickstart: Wrapping Your Coding Agent
Drop `ForesightAgentWrapper` directly into any OpenAI-compatible, SWE-agent, or OpenHands edit-test loop:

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

## Known Limitations
1. **Conservative Veto Gate:** Veto precision is `98.95%` against a `95.03%` base step failure rate (`~+3.9 pp` lift), with `8.81%` recall on failing steps (`1.79%` false-veto rate on passing steps). In practice, it behaves as a conservative gate—rarely wrong when it fires, but it fires on fewer than 9% of failing steps.
2. **Episode-Inherited Step Labels & Small Gain Over a 3-Feature Baseline:** Step targets (`y_pass`, `y_unverified_failure`) inherit their parent episode's final `resolved` outcome (with `y_unverified_failure` additionally flagging syntax-broken or regression steps), which is why early steps in failing episodes carry a ~95% failure base rate. Under identical 10-fold LORO splits, a 3-feature `LogisticRegression` (`step_frac`, `source_diff_lines`, `test_diff_ratio`) already reaches `0.6791` AUROC (and 2-feature `step_frac`, `source_diff_lines` reaches `0.6761`), so the 15-feature `HistGradientBoosting` ensemble (`0.6970` AUROC) adds only `+0.0179` AUROC on top of trajectory progress and diff size.
   - `77.14%` (`145,734 / 188,917`) of steps are labeled bad solely by inheriting their episode's final failure (with no step-level regression or syntax error), so good early steps in failed runs are labeled bad.
3. **Offline Proxy & Token-vs-Step Accounting:** On 1,500 issues under offline replay, Foresight uses `13.6%` fewer tokens (`26.7k` vs. `30.9k`, `-4,191` mean tokens, `p < 0.001`) than Best-of-N (40k cap) while improving Clean-Pass by `+2.07 pp` (`p < 0.001`) and reducing regressions by `-2.53 pp` (`p < 0.001`). Against Strong Heuristic, Foresight improves Clean-Pass by `+2.80 pp` (`p < 0.001`) while spending `+12,448` more tokens (`p < 0.001`) and `+1.20 pp` regressions (`p = 0.029`). Against Depth-1 PRM, Clean-Pass is statistically tied (`+0.20 pp`, `p = 0.684`) while total token spend drops by `9.3%` (`26.7k` vs. `29.5k`, `p < 0.001`). Offline replay does not capture how a live agent's subsequent generations would adapt after a veto or backtrack.
4. **Neural vs. Tabular & Semantic Scalar Ablations (Colab T4 GPU, 1,500 Issues):** On the full 1,500-issue / 725-repo / 188,917-step dataset (Cell 6 of [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb)), the 5-model PyTorch Neural PRM (on the 15 tabular scalars + compact 16-dim hashed embeddings, avoiding 384-dim RAM OOM on Colab) jumped from `0.6197` / `0.6084` (384-dim `bge-small` at 350 issues) to **`0.6808`** (No Aux) / **`0.6815`** (With Aux, `+0.0007`), still trailing Tabular `HistGradientBoosting` (`0.6941` / `0.6990`). Because Colab ran `extract_features.py` without the 45 local bare repo mirrors (`3.08%` vs. `11.41%` edit steps with fan-in locally), Colab's matched 15-feature baseline is `0.6941` (vs. `0.6970` locally); adding the 3 Pre-Commit `bge-small` cosine scalars on that exact Colab feature table lifted AUROC from `0.6941` to **`0.6990`** (`+0.0049`) and veto precision from `98.76%` to **`99.04%`** (`+0.28 pp`).
5. **Live Closed-Loop Docker Pilot:** [scripts/run_closed_loop_eval.py](scripts/run_closed_loop_eval.py) is implemented for BM25/TF-IDF file retrieval and isolated per-repo Docker `pytest` environments (or `--use-swebench-images`) across 10–15 `SWE-bench_Lite` issues, but has not yet been executed on a host with Docker Desktop / GitHub Codespaces and an LLM API key.
6. **Top-45 Repo Mirroring & `gold_patch` Coverage:** The local v3.0 dataset mirrors the top 45 repositories (`12,688` non-zero `call_graph_fan_in` steps, `32,868` non-zero `ruff` steps). Because the streamed `nebius/SWE-agent-trajectories` issues are disjoint from `SWE-bench_Lite`/`Verified`, `y_hygiene` uses the non-circular `post_exec_outcome` quality target documented in [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md).
7. **Content-Only Ablation & Alternative Per-Step Target Audit:** Removing trajectory progress/budget features (`step_frac` and `tokens_rem_frac`) drops the deployed 5-model `HistGradientBoosting` ensemble from `0.6970` to **`0.5598`** AUROC (`98.96%` of step labels match the episode outcome; `77.14%` inherit failure with no step-level regression or syntax error). Testing four cleaner per-step targets under the same 10-fold LORO split showed `y_reg` reaches `0.9328` AUROC / `0.1294` PR-AUC / `0.0%` recall@90% precision; `y_hygiene_bad` and `y_combined_step_bad` reach `0.9604` / `0.9552` AUROC and `0.8368` / `0.8283` PR-AUC after dropping leaky `ast_parse_ok` and `ruff_new_errors`, though 97%+ of positives are static syntax/`ruff` checks already computed deterministically pre-commit; and `y_step_pass_delta` reaches `0.8237` AUROC / `0.7237` PR-AUC on `3,587` test-run steps, dropping to `0.0%` content-only recall@90%. None met the pre-stated replacement rule, so the deployed `0.6970` model was kept unchanged (full table in [docs/BENCHMARKS.md](docs/BENCHMARKS.md)).

## Documentation & License
- [Technical write-up (v3.0 + 5 Figures)](docs/TECHNICAL_REPORT.md)
- [Deep Error Analysis & Failure-Mode Taxonomy](docs/ERROR_ANALYSIS.md)
- [Architecture & Math](docs/ARCHITECTURE_AND_MATH.md)
- [Benchmarks & Ablations](docs/BENCHMARKS.md)
- [Data Sources & Provenance](docs/DATA_SOURCES.md)
