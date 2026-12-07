# Execution-Grounded Foresight Engine

An empirical study and interactive benchmark of pre-commit Process Reward Models (PRMs), AST call-graph analysis, and budget-aware tree search for Python coding agents.

- **Repository:** [https://github.com/ConcreteSky/foresight-engine](https://github.com/ConcreteSky/foresight-engine)
- **Live Web Lab:** [https://foresight-engine-two.vercel.app](https://foresight-engine-two.vercel.app)
- **Write-up & Analysis:** [Technical write-up](docs/TECHNICAL_REPORT.md) · [Benchmarks & Ablations](docs/BENCHMARKS.md) · [Error Analysis](docs/ERROR_ANALYSIS.md)

---

## Project Overview
This project investigates whether a lightweight, execution-grounded Process Reward Model can score proposed Python patches *before* running tests, guide budget-aware backtracking and worktree forking, and generalize across unseen repositories under leakage-checked, prefix-invariant feature schemas. It combines an import-qualified Python AST call-graph, syntax/`ruff` static checks, a `< 25 MB` pure-Python inference runtime, isolated `git worktree` rollback, and a React + FastAPI interactive Web Lab.

### Key Findings
- **Dataset scale & LORO validation (post-fix clean):** Evaluated across **1,500 held-out SWE-agent issues** (**8,570 trajectories**, **828 resolved / 9.66%**, **725 distinct Python repositories**, **188,917 step records** after a 40-step cap from **244,011** raw DuckDB steps) using 10-fold repo-disjoint Leave-One-Repo-Out (LORO) cross-validation and paired bootstrap tests (`B = 2,000`, `seed = 42`), after fixing same-step extractor leaks L1–L4 in `scripts/extract_features.py` (see [paper/evidence/leak_impact.md](paper/evidence/leak_impact.md) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md)).
- **Pre-commit discrimination vs. target & baselines:** The deployed 5-member tabular `HistGradientBoosting` ensemble reaches **`0.7022`** LORO composite AUROC (`0.9738` PR-AUC; `0.7092` AUROC for `1 - p_pass` alone), falling **`-0.0178`** short of the pre-registered `0.72` Gate 0A target and beating 2- and 3-feature logistic baselines (`0.6566`–`0.6667`) by `+0.0355` over the 3-feature baseline.
- **Shortcut learning & episode-level label inheritance:** `94.61%` (`178,736 / 188,917`) of steps have `y_unverified_failure == 1`, and **`79.76%`** (`150,679 / 188,917`; `84.30%` of failure labels) are labeled bad solely by inheriting the parent episode's final failure rather than step-level regressions or syntax errors. Masking `step_frac = 0` and `tokens_rem_frac = 0` at inference drops deployed composite AUROC from **`0.7022`** to **`0.5735`** (`-0.1288`).
- **Offline replay under an equal `40,000`-token cap:** In 1,500-issue offline trajectory replay, Foresight Tree Search raises Clean-Pass rate by **`+1.87 pp`** (`10.13%` vs. `8.27%`, `p = 0.003`), cuts regressions by **`-3.67 pp`** (`5.20%` vs. `8.87%`, `p < 0.0005`), and reduces token spend by **`-9.2%`** (`-2,838.2` tokens; `28,063.6` vs. `30,901.8`) relative to `Best-of-N (40k cap)`. `Depth-1 PRM` reaches `10.33%` Clean-Pass (`+2.07 pp`, `p = 0.001`) and `5.07%` regressions (`-3.80 pp`, `p < 0.0005`) while spending `32,168.3` tokens (`+4.1%` vs. `Best-of-N`). Relative to `Depth-1 PRM`, Foresight Tree Search is statistically tied on Clean-Pass (`-0.20 pp`, `p = 0.703`) and regressions (`+0.13 pp`, `p = 0.895`) while cutting token spend by **`-12.8%`** (`-4,104.7` tokens, `p < 0.0005`). Relative to `Strong Heuristic` (`8.13%` Clean-Pass, `2.93%` regressions, `10,259.4` tokens), Foresight Clean-Pass is `+2.00 pp` higher (`p = 0.002`), regressions are `+2.27 pp` higher (`p < 0.0005`), and token spend is `+17,804.2` higher (`p < 0.0005`). Live closed-loop Docker evaluation (`scripts/run_closed_loop_eval.py`) has not been executed (`not measured`).

---

## System Architecture
```text
Proposed Edit (unified diff)
       │
       ▼
┌────────────────────────────────────────┐
│ Import-Qualified AST Call-Graph & Diff │  symbol -> callers (incremental re-parse)
│ (15 PRE_COMMIT_SCALAR_COLS)            │  prefix-invariant schema + extractor caveats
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
│ Isolated Git Worktrees + Post-Exec     │  M_post (19 scalars) + V_retry Backtrack
│ Non-Polluting Tree Rollback + Summary  │  (n_fail <= 2, hysteresis, summary)
└───────────────────┬────────────────────┘
                    │
                    ▼
┌────────────────────────────────────────┐
│ Compact JSON Artifacts -> FastAPI API  │  React + TS Web Lab (<25 MB pure-Python)
└────────────────────────────────────────┘
```

Both the Web Lab **Try It Live** tab and `foresight eval-step` emit deterministic plain-English explanations (`explain_decision`) above a collapsed-by-default **Details** panel for raw scores, thresholds, and AST/diff metrics.

---

## Dataset, Features & Leakage Separation

- **Dataset (`nebius/SWE-agent-trajectories`, v3.0):** `1,500` issues, `8,570` trajectories (`828` resolved, `9.66%` trajectory pass rate), `725` distinct Python repositories, `244,011` raw DuckDB steps truncated at 40 steps (`1,688` trajectories truncated) to **`188,917`** step records (`data/step_features.parquet`, 42 columns).
- **Pre-Commit (`15` scalars) & Post-Execution (`4` post-only scalars):** `M_pre` consumes `15` pre-commit scalars (`7` prior-state scalars: `step_frac`, `tokens_rem_frac`, `prev_exit_code`, `prev_test_pass_rate`, `prev_tests_ran`, `prog_score`, `thrash_ratio_prev`; `8` static-action scalars: `source_diff_lines`, `test_diff_lines`, `ast_parse_ok`, `call_graph_fan_in`, `cyclomatic_delta`, `ruff_new_errors`, `unrelated_file_scatter`, `issue_symbol_cosine`). `M_post` adds `4` post-execution-only scalars (`post_exit_code`, `delta_tests_passed`, `delta_tests_failed`, `traceback_repeat_sim`) for `19` total scalars.
- **Static analysis & local mirrors:** On disk, `data/repo_mirrors/` holds **`47`** bare `.git` mirrors (all 47 in the 725-repo dataset) and `data/ast_cache/` holds **`50`** cached base-commit AST call graphs. With these caches in the post-fix clean Parquet, **`6,406 / 59,638` (`10.74%`)** edit steps have `call_graph_fan_in > 0` (`11,653 / 188,917 = 6.17%` across all steps, including `5,247` non-edit steps).
- **`ruff_new_errors` in v3.0:** Across all `188,917` post-fix clean rows in `data/step_features.parquet`, `ruff_new_errors > 0` (`26,489` rows) coincides `100%` with `ast_parse_ok == 0` (`0` lint-only hits on syntactically valid Python). On Vercel serverless, `/api/evaluate` proxies `ruff_new_errors` with `syntax_error_count` to avoid bundling the `ruff` binary (`foresight eval-step` runs local `ruff` when installed).
- **Leakage-checked & prefix-invariant guarantees (L1–L4 fixed):** `src/foresight/schema.py` enforces column-level separation (`assert_no_post_exec_leakage`, `assert_no_target_leakage`, `assert_zero_repo_overlap`), and `19` test items in `tests/test_zero_leakage.py` verify schema boundaries, future-step prefix invariance, same-step observation perturbation invariance, and `model_patch` invariance. The four earlier same-step extractor leaks in `scripts/extract_features.py` (L1 `prog_score`, L2 non-edit `SyntaxError`, L3 `tokens_rem_frac`, L4 last-step `model_patch`) are fixed and verified in [paper/evidence/leak_impact.md](paper/evidence/leak_impact.md) and `tests/test_zero_leakage.py`.

---

## Benchmarks (`nebius/SWE-agent-trajectories`, v3.0 Post-Fix Clean · Leakage-Checked)

Evaluated on **1,500 issues / 725 repos / 188,917 steps** under 10-fold repo-disjoint LORO with fixed budget constants (`MAX_STEP_BUDGET = 30`, `MAX_TOKEN_BUDGET = 40,000`). `PurePythonPRMEnsemble` (`artifacts/prm_weights.json`) exports only the **4 primary heads** (`pass`, `reg`, `hygiene`, `rem_tokens`, `include_aux=False`) and returns `0.0` for the optional auxiliary dynamics heads (`delta_tests_next`, `delta_thrash_next`). Full protocol details are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### Gate 0A — Cross-Repo LORO Calibration & Model Comparison (v2.0 → v3.0 Post-Fix Clean)
| Metric / Model | v2.0 (350 issues · 250 repos) | **v3.0 Post-Fix Clean (1,500 issues · 725 repos)** |
| :--- | :---: | :---: |
| **2-Feature LogReg (`step_frac`, `tokens_rem_frac` / `diff_lines_total` / `source_diff_lines`)** | — | `0.6566` / `0.6601` / `0.6639` |
| **3-Feature LogReg (`step_frac`, `source_diff_lines`, `test_diff_ratio`)** | — | `0.6667` (`0.9709` PR-AUC) |
| **CPU Tabular 5-Model LORO AUROC (15 scalars, `1 - p_pass + 0.5*p_reg`)** | `0.6939` | **`0.7022`** (`0.9738` PR-AUC; `-0.0178` vs. `0.72` target; `1 - p_pass` alone: `0.7092`) |
| **Content-Only Masked Deployed Model (`step_frac = 0`, `tokens_rem_frac = 0`)** | — | **`0.5735`** (`-0.1288` vs. `0.7022`; `1 - p_pass` alone: `0.5795`) |
| Calibrated Veto Precision / Base Failure Rate | `98.69%` / `94.18%` | **`98.59%`** / `94.61%` (`+3.98 pp` lift) |
| Veto Recall on Failing Steps / False-Veto Rate on Passing Steps | `19.91%` / `4.26%` | **`8.66%`** / **`2.17%`** |
| Worktree Fork Rate / Calibrated Thresholds | `14.99%` ($\delta=0.0455, \sigma=0.0222$) | **`14.98%`** ($\delta_{\mathrm{veto}}=0.05621, \sigma_{\mathrm{fork}}=0.01115$) |
| Expected Calibration Error (Before → In-Sample Platt Scaling)\* | `0.0131 → 0.0064` | **`0.0061 → 0.0031`** (Brier `0.0496 → 0.0499`) |
| **Pre-Fix Colab T4 GPU Tabular (15 feat → +3 `bge-small` Cosine Scalars)\*\*** | `0.6936` (15 feat) | `0.6941 → 0.6990` *(pre-fix snapshot; **not reproducible from repo**)* |
| **Pre-Fix Colab T4 GPU 5-Model PyTorch Neural PRM (No Aux / With Aux)\*\*\*** | `0.6197` / `0.6084` | `0.6808 / 0.6815` *(pre-fix snapshot; **not reproducible from repo**)* |

Notes:
- **Gating threshold calibration (`src/foresight/calibration.py`):** `sigma_fork = 0.01115` is tuned at the `0.85` quantile (`max_fork_rate = 0.15`), and `delta_veto = 0.05621` is tuned on `values - median(values)` over OOF `M_pre` predictions (whereas replay/inference applies `delta_veto` to step-relative `v_pre - v_post_prev`).
- \* **Platt scaling caveat:** `ece_after = 0.0031` is computed in `scripts/analyze_errors.py` by fitting and evaluating `LogisticRegression` **in-sample** on all `188,917` OOF `1 - p_pass` scores (not nested OOF and not exported to `artifacts/prm_weights.json`).
- \*\* **Pre-fix Colab Tabular snapshot:** Colab extracted features without the `47` bare `.git` mirrors and without `--use-ruff` (`3.08%` vs. `11.41%` pre-fix / `10.74%` post-fix edit steps with fan-in), giving `0.6941` (`0.6990` / `99.04%` veto precision with 3 `BAAI/bge-small-en-v1.5` cosine scalars). These Colab numbers are from a pre-fix T4 snapshot and are **not reproducible from this repository** (raw OOF predictions and dense embeddings are not checked in).
- \*\*\* **Colab Neural PRM provenance mismatch (not reproducible from repo):** `artifacts/exp0a/neural_ensemble.json` records `384-dim BAAI/bge-small-en-v1.5`, `epochs=20`, `batch_size=512`, whereas `notebooks/train_colab.ipynb` Cell 5 computes only 3 scalar cosines and leaves `16-dim` hashed vectors in `diff_emb`/`prev_stderr_emb`, and Cell 6 trains with `epochs=15, batch_size=1024`.

### Data-Scaling Curve (10-Fold LORO, CPU Tabular PRM, `seed = 42`)
| Scale (Issues) | Trajectories | Resolved Trajs | Step Records | Repos | LORO AUROC | Veto Precision | Raw ECE |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `350` | `1,994` | `205` | `43,581` | `236` | `0.6697` | `97.24%` | `0.0060` |
| `750` | `4,293` | `449` | `93,303` | `443` | `0.6836` | `98.13%` | `0.0061` |
| **`1,500`** | **`8,570`** | **`828`** | **`188,917`** | **`725`** | **`0.7022`** | **`98.59%`** | **`0.0061`** |

### Gate 0B — Equal Token Cap (40,000 Tokens) Offline Rollout Replay (1,500 Held-Out Issues)
Policies share an **equal `40,000`-token upper cap** per issue rather than equal spent tokens (mean tokens vary from `10,259.4` to `32,168.3`).

![4-Way Equal Token Cap Offline Replay](docs/figures/fig2_matched_token_benchmark.png)

| Policy | Clean-Pass Rate (95% CI) | Raw Pass Rate | Regression Rate (95% CI) | Mean Tokens | Mean Steps | V / F / BT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Strong Heuristic | `8.13%` `[6.80%, 9.53%]` | `8.47%` | `2.93%` `[2.13%, 3.80%]` | `10,259.4` | `30.10` | `3,235 / 0 / 186` |
| Best-of-N (40k cap) | `8.27%` `[6.93%, 9.67%]` | `9.13%` | `8.87%` `[7.47%, 10.27%]` | `30,901.8` | `87.63` | `0 / 0 / 0` |
| Depth-1 PRM ($M_{\text{pre}}$ only) | **`10.33%`** `[8.80%, 11.93%]` | `10.40%` | `5.07%` `[4.00%, 6.13%]` | `32,168.3` | `91.26` | `1,371 / 0 / 0` |
| **Foresight Tree Search (Full)** | **`10.13%`** `[8.67%, 11.73%]` | `10.53%` | **`5.20%`** `[4.13%, 6.40%]` | **`28,063.6`** | `45.56` | `1,684* / 2,859 / 4,269` |

#### Paired Bootstrap $\Delta$ Significance Tests (`B = 2,000`, `seed = 42`, `N = 1,500` issues; `p = 0.0` reported as `p < 0.0005`)
| Comparison | Clean-Pass $\Delta$ (95% CI, `p`) | Regression $\Delta$ (95% CI, `p`) | Mean Tokens $\Delta$ (95% CI, `p`) | Mean Steps $\Delta$ (95% CI, `p`) |
| :--- | :---: | :---: | :---: | :---: |
| **Foresight − Strong Heuristic** | **`+2.00 pp`** `[+0.87, +3.20]` (`p = 0.002`) | `+2.27 pp` `[+1.20, +3.40]` (`p < 0.0005`) | `+17,804.2` `[+17,394.8, +18,203.5]` (`p < 0.0005`) | `+15.45` `[+14.38, +16.52]` (`p < 0.0005`) |
| **Foresight − Best-of-N (40k cap)** | **`+1.87 pp`** `[+0.67, +3.07]` (`p = 0.003`) | **`-3.67 pp`** `[-5.13, -2.20]` (`p < 0.0005`) | **`-2,838.2`** `[-3,218.8, -2,465.4]` (`p < 0.0005`, `-9.2%`) | **`-42.08`** `[-43.19, -41.02]` (`p < 0.0005`) |
| **Depth-1 PRM − Best-of-N (40k cap)** | **`+2.07 pp`** `[+0.87, +3.33]` (`p = 0.001`) | **`-3.80 pp`** `[-5.13, -2.40]` (`p < 0.0005`) | `+1,266.5` `[+916.9, +1,621.3]` (`p < 0.0005`, `+4.1%`) | `+3.63` `[+2.65, +4.60]` (`p < 0.0005`) |
| **Foresight − Depth-1 PRM** | `-0.20 pp` `[-1.20, +0.73]` (`p = 0.703`) | `+0.13 pp` `[-1.07, +1.33]` (`p = 0.895`) | **`-4,104.7`** `[-4,460.1, -3,745.1]` (`p < 0.0005`, `-12.8%`) | **`-45.71`** `[-46.74, -44.62]` (`p < 0.0005`) |

\*`total_vetoes = 1,684` for Foresight Tree Search includes unacted `s_idx == 0` gate signals because `ctrl.gate_proposed_action` increments `ctrl.total_vetoes` before `src/foresight/baselines.py` skips step-0 vetoes. `Mean Steps` counts executed steps across probed rollouts (excluding unexecuted vetoes/forks), while `Mean Tokens` includes veto, fork, and backtrack token costs. Gate 0B is an offline replay proxy over pre-recorded rollouts; live closed-loop Docker evaluation has not been executed.

### Feature-Group Ablation & Within-Issue Ranking
- **1-seed direct `y_unverified_failure` 10-fold LORO ablation (`scripts/run_ablations_and_targets.py` → `artifacts/exp0a/ablations_and_targets.json`, `max_iter=150`, `min_samples_leaf=20`):** `0.7375` (full 15 features) vs. `0.5622` (`-0.1753`) without Progress & Budget, `0.7162` (`-0.0213`) without Static Analysis & AST, `0.7372` (`-0.0003`) without Prior Execution Telemetry, and `0.7410` (`+0.0034`) without Diff Size & Hygiene. (Colab Cell 8's 5-seed ablation `artifacts/exp0a/feature_ablation.json` was not run and is not reproducible from this repo.)
- **Within-issue ranking (`262` mixed-outcome issues under `y_unverified_failure`):** `0.7168` mean AUROC (`0.7178` median, IQR `[0.6251, 0.8075]`, `92.75% > 0.50`, `55.34% > 0.70`).
- **Details:** Alternative step-local target evaluation (`y_reg`: `0.9496` Full 15-col HGB / `0.8643` Drop-4 Content-Only; `y_hygiene_bad`: `0.9706` Full 13-col / `0.9612` Drop-4 9-col with `ast_parse_ok` and `ruff_new_errors` dropped; `y_combined_step_bad`: `0.9624` / `0.9485`; `y_step_pass_delta`: not reproducible from this repository) and full plots are in [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## API Reference (`api/index.py` → `src/foresight/api.py`, `< 25 MB` Bundle)
| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/api/health` | `GET` | Service liveness & artifact/PRM readiness (returns `version: "0.1.0"`, matching `foresight.__version__`). |
| `/api/trajectories` | `GET` | List of 15 exported held-out recorded multi-rollout trajectories. |
| `/api/trajectories/{instance_id}` | `GET` | Detailed step-by-step rollout records for a specific SWE-agent issue. |
| `/api/replays` | `GET` | Side-by-side Unsteered vs. Foresight-Steered offline replay timelines (15 curated issues). |
| `/api/benchmarks` | `GET` | LORO AUROC, risk-coverage curve, 4-way replay metrics, paired CIs, and scaling curve. |
| `/api/index-repo` | `POST` | Blast-Radius X-Ray: indexes local `.py` files and ranks top 5 riskiest symbols. |
| `/api/evaluate` | `POST` | Live single-step Pre-Commit `M_pre` evaluation via `PurePythonPRMEnsemble` + AST graph (proxies `ruff_new_errors` with `syntax_error_count` and uses `MAX_STEP_BUDGET = 30`, ignoring `PriorStateInput.total_steps`). |
| `/api/branch-foresight` | `POST` | Mode A: candidate-diff comparison & deterministic hunk/file ablation. |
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

## Reproducibility & Tests
Verified test counts in the current workspace:
- **Backend `pytest`:** **`76 passed`** across 9 test files (including **`19`** leakage and prefix-invariance tests in `tests/test_zero_leakage.py`).
- **Frontend Vitest:** **`23 passed`** in `frontend/src/__tests__/App.test.tsx`.

```bash
python -m venv .venv
# Activate .venv, then:
pip install -e ".[local,dev]"
pytest

# Full v3.0 local CPU pipeline (1,500 issues / 8,570 trajectories / 725 repos / 188,917 steps)
# Note: Explicit flags override smaller v1/v2 script defaults; add --clone-missing on a fresh clone
# where data/repo_mirrors/ (47 bare .git mirrors) and data/ast_cache/ (50 caches) are absent.
python scripts/download_trajectories.py --max-issues 1500 --max-trajectories 9000 --max-rollouts-per-issue 6 --max-scan 120000
python scripts/extract_features.py --db-path data/foresight.duckdb --out-parquet data/step_features.parquet --mirrors-dir data/repo_mirrors --clone-missing --use-ruff --workers 4
python scripts/train_ensemble.py --features data/step_features.parquet --out-dir checkpoints --skip-neural --scaling-curve-out artifacts/exp0a/scaling_curve.json
python scripts/run_exp0b_benchmark.py --features data/step_features.parquet --out artifacts/exp0b_benchmark.json
python scripts/bootstrap_ci.py --in-json artifacts/exp0b_benchmark.json --out-json artifacts/bootstrap_ci.json --resamples 2000 --seed 42
python scripts/analyze_errors.py --features data/step_features.parquet --out-md artifacts/error_analysis_generated.md --out-json artifacts/error_analysis.json
python scripts/export_web_artifacts.py --data-tier production --max-issues 15
python scripts/generate_figures.py --artifacts-dir artifacts --out-dir docs/figures

# Recompute 1-seed direct y_unverified_failure ablations, within-issue ranking, and step-local targets:
python scripts/run_ablations_and_targets.py

# Frontend tests & build
cd frontend && npm ci && npm test -- --run && npm run build
```

Operational notes for the commands above:
- **Superseded checkpoint snapshots:** Older pre-fix v1/v2 JSONs in `checkpoints/exp0b_benchmark.json` and `checkpoints/error_analysis.json` are superseded by `artifacts/exp0b_benchmark.json` and `artifacts/error_analysis.json` (which are also the new defaults in `scripts/run_exp0b_benchmark.py` and `scripts/analyze_errors.py`).
- **`analyze_errors.py --out-md`:** Passing `--out-md docs/ERROR_ANALYSIS.md` overwrites the file with auto-generated Sections 1–5 only; write to a separate path such as `artifacts/error_analysis_generated.md` if preserving manual annotations.
- **Generated figures:** `scripts/generate_figures.py` writes 5 PNG/SVG figures (`fig1`–`fig5`) to `docs/figures/`, all 5 of which are embedded in `docs/TECHNICAL_REPORT.md`.
- **CLI `foresight benchmark`:** The `foresight benchmark` CLI subcommand (`src/foresight/cli.py`) fits and predicts in-sample on the same records; use `scripts/run_exp0b_benchmark.py` for out-of-fold LORO replay evaluation.
- **Colab GPU training:** For `cloud_gpu` experiments, see [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) (note that the pre-fix Colab T4 results in `artifacts/exp0a/neural_ensemble.json` and `artifacts/exp0a/semantic_scalars_ablation.json` are not reproducible from this repository).

---

## Open Research Problems & Limitations
1. **Credit Assignment in Episode-Level Supervision:** Because `79.76%` of all steps (`84.30%` of failure labels) inherit the parent episode's final failure (`94.61%` base rate), trajectory progress and budget account for most of the tabular AUROC (`0.7022` full vs. `0.5735` content-only; `0.6667` for a 3-feature logistic baseline). Alternative per-step targets (`y_reg`, `y_hygiene_bad`, `y_combined_step_bad`) did not meet the replacement bar (full audit in [docs/BENCHMARKS.md](docs/BENCHMARKS.md)), pointing to counterfactual per-step execution labels as the primary open research direction.
2. **Offline Replay vs. Live Closed-Loop Adaptation:** Gate 0B evaluates policies by replaying pre-recorded trajectories under an equal `40,000`-token cap, which measures pruning and selection over fixed rollouts but does not capture how a live coding agent adapts its subsequent edits after a veto or backtrack. A closed-loop Docker harness exists in `scripts/run_closed_loop_eval.py` (`--dry-run` supported), but live closed-loop evaluation has not been run (`not measured`).
3. **Conservative Pre-Commit Recall:** At the calibrated `15%` fork cap, the veto gate achieves `98.59%` precision (`+3.98 pp` over base rate) and `2.17%` false-veto rate on passing steps, but triggers on only `8.66%` of failing steps—a deliberate precision-first operating point that leaves most step-level errors to post-execution verification.
4. **Static Analysis & Representation Boundaries:** Import-qualified Python AST call-graphs cannot resolve dynamic dispatch or reflection, `ruff` produced zero lint-only hits on parseable Python in v3.0 (`ruff_new_errors > 0` matches `ast_parse_ok == 0` 100%), and pre-fix Colab `bge-small` cosine scalars (`+0.0049` AUROC) / 5-model MLP (`0.6815`, not reproducible from repo) trail `HistGradientBoosting`, motivating fine-tuned diff-aware code encoders in future work.

---

## Documentation & License
- [Technical write-up (v3.0 + 5 Embedded Figures)](docs/TECHNICAL_REPORT.md)
- [Deep Error Analysis & Failure-Mode Taxonomy](docs/ERROR_ANALYSIS.md)
- [Architecture & Math](docs/ARCHITECTURE_AND_MATH.md)
- [Benchmarks & Ablations](docs/BENCHMARKS.md)
- [Data Sources & Provenance](docs/DATA_SOURCES.md)
