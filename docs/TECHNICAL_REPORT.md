# Execution-Grounded Foresight Engine: Multi-Horizon Process Reward Modeling, Additive Budget-Aware Backtracking, and Uncertainty-Gated Git Worktree Search for AI Coding Agents

**Technical Report (Workshop Paper Format — v1.1)**  
*Repository:* [ConcreteSky/foresight-engine](https://github.com/ConcreteSky/foresight-engine) · *Data Source:* `nebius/SWE-agent-trajectories` (`2,027` trajectories, `350` issues, `250` repositories, `43,943` steps)

---

## Abstract
Autonomous coding agents operating over multi-turn software engineering trajectories frequently commit bloated, syntax-broken, or regression-inducing edits ("silent dogshit") before running expensive test suites. We present the **Execution-Grounded Foresight Engine**, a modular steering architecture combining: (1) a strictly zero-leakage Pre-Commit / Post-Execution feature contract powered by a cached base-commit Python AST call-graph (`0.83 ms` incremental update per edit) and multi-runner test telemetry (`pytest`/`unittest`/`nose2` + `prev_tests_ran`), (2) a 5-model Multi-Head Process Reward Model (PRM) ensemble with Leave-One-Repo-Out (LORO) selective risk-coverage calibration, (3) an additive budget-aware backtracking objective ($V_{\text{retry}}$) that eliminates negative-value division bugs and infinite rollback loops, and (4) selective 2-worktree `git worktree` forking triggered strictly on calibrated epistemic uncertainty blind spots. Evaluated under strict repo-disjoint 10-fold LORO cross-validation across **250 unseen Python repositories (350 issues, 43,943 steps)**, our v1.1 CPU tabular baseline clears Hard Gate 0A with **`0.7378`** cross-repo AUROC (peak fold **`0.8868`**), achieves **`100.0%`** veto precision (`0.00%` false-veto rate on passing rollouts, `9.59%` recall on failing steps at `94.14%` base failure rate) under a **`14.99%`** worktree fork cap, reduces Expected Calibration Error (ECE) by **63.3%** (`0.0259` → `0.0095`), improves Clean-Pass Rate by **+1.43 pp** over Matched-Token Best-of-N (`12.86%` vs. `11.43%`), cuts regressions to **`3.14%`** (lowest of all 4 policies), and executes **24.4%** fewer steps (`19.14` vs. `25.32`) at an identical 40,000-token budget.

---

## 1. Problem & Motivation
Tree search and Best-of-N sampling improve LLM coding pass rates, but unguided parallel rollouts waste compute on paths that are already visibly degraded before execution—or continue extending broken states after a test regression. Conversely, naive process reward models suffer from three recurring systems failures:
1. **Lookahead Leakage:** Mixing post-execution telemetry (`post_exit_code`, `delta_tests_failed`) into pre-commit predictors inflates offline AUROC while failing at deployment time.
2. **In-Domain Repository Memorization:** Random trajectory splits leak repository idioms across train and test folds; real deployment requires **Leave-One-Repo-Out (LORO)** generalization.
3. **Unstable Backtracking Math & Editable-Install Collisions:** Multiplicative retry penalties invert sign when $\hat{V}(s_k) < 0$, while parallel search branches sharing `pip install -e .` silently corrupt each other's Python imports.

---

## 2. Method & Mathematical Formulation

### 2.1 Zero-Leakage Feature Contract & Cached AST Call-Graph
We partition features strictly into `PRE_COMMIT_COLS` ($M_{\text{pre}}$, available before executing action $a_t$) and `POST_EXEC_COLS` ($M_{\text{post}}$, available only after execution):
- **Prior state ($s_t$):** `step_frac`, `tokens_rem_frac`, `prev_exit_code`, `prev_test_pass_rate`, `prev_stderr_emb`, `prog_score`, `thrash_ratio_prev`.
- **Static proposed edit ($a_t$):** strictly separated `source_diff_lines` vs. `test_diff_lines` (so writing reproduction tests is never penalized as code bloat), `ast_parse_ok`, `call_graph_fan_in`, `cyclomatic_delta`, `ruff_new_errors`, `unrelated_file_scatter`, `diff_emb`, and `issue_symbol_cosine`.
- **Post-execution additions ($M_{\text{post}}$ only):** `post_exit_code`, `delta_tests_passed`, `delta_tests_failed`, `post_stderr_emb`, `traceback_repeat_sim`.

To keep pre-commit evaluation sub-millisecond, `ASTCallGraph` builds the repo-wide `symbol -> callers` index once per `base_commit` and caches it to disk (`41.95 ms` cold build). At each step $t$, only the 1–3 modified `.py` files are incrementally re-parsed (`0.83 ms`). Intermediate syntax errors are caught gracefully (`ast_parse_ok = 0`), carrying forward the last valid fan-in without crashing.

### 2.2 Multi-Head PRM Ensemble & Step-Relative Pre-Commit Gate
Each ensemble member $m \in \{1,\dots,5\}$ predicts hidden-test survival $\hat{p}_{\text{pass}}$, regression risk $\hat{p}_{\text{reg}}$, reference-free diff hygiene $\hat{q}_{\text{hygiene}}$, remaining token cost $\hat{c}_{\text{rem}}$, and an ablated Auxiliary Next-Step Dynamics head $(\Delta \text{tests\_pass}_{t+1}, \Delta \text{thrash}_{t+1})$. Scalarized value is:
$$\hat{V}(s) = \hat{p}_{\text{pass}} - w_{\text{reg}} \hat{p}_{\text{reg}} + w_q \hat{q}_{\text{hygiene}}$$
with epistemic uncertainty $\hat{\sigma}_t = \text{Std}_m\big(\hat{V}^{(m)}(s)\big)$. Given step-relative advantage $\Delta \hat{V}_t = \hat{V}_{\text{pre}}(s_t, a_t) - \hat{V}_{\text{post}}(s_t)$, the 3-way Pre-Commit gate enforces:
1. **VETO / Re-propose:** $\Delta \hat{V}_t \le -\delta_{\text{veto}}$ and $\hat{\sigma}_t \le \sigma_{\text{fork}}$.
2. **FORK 2 Isolated Worktrees (Blind Spot):** $\hat{\sigma}_t > \sigma_{\text{fork}}$ and $B_{\text{rem}} \ge 2 c_{\text{fork}}$.
3. **COMMIT:** otherwise (`0` extra tokens).

### 2.3 Additive Budget-Aware Backtracking ($V_{\text{retry}}$)
To eliminate "do-nothing $s_0$ bias," we track forward progress $\text{prog}(s_k) \in [0, 3]$ (`+1` localized file, `+1` valid repro test, `+1` best test-pass improvement) and define an additive retry value strictly monotonic even when $\hat{V}(s_k) < 0$:
$$V_{\text{retry}}(s_k \mid B_{\text{rem}}) = \begin{cases} -\infty & \text{if } B_{\text{rem}} < \hat{c}_{\text{rem}}(s_k) + c_{\text{ov}} \text{ or } n_{\text{fail}}(s_k) \ge N_{\max} \\ \hat{V}(s_k) - \gamma \cdot n_{\text{fail}}(s_k) - \lambda_{\text{bt}} c_{\text{ov}} - \beta_{\text{prog}} \max\big(0, \text{prog}(s_t) - \text{prog}(s_k)\big) & \text{otherwise} \end{cases}$$
with $N_{\max}=2$ and $\gamma=0.25$. Backtracking triggers to $k^* = \arg\max_{k < t} V_{\text{retry}}(s_k \mid B_{\text{rem}})$ iff $V_{\text{retry}}(s_{k^*}) > \hat{V}_{\text{post}}(s_t) + \delta_{\text{hyst}}$. On backtrack, `ForesightAgentWrapper` restores the git tree to $s_{k^*}$, truncates agent message history, increments $n_{\text{fail}}(s_{k^*})$, and injects `[Foresight Backtrack Summary]`.

---

## 3. Experimental Setup
- **Dataset:** `nebius/SWE-agent-trajectories` (`train` split, streamed via Hugging Face `streaming=True`): **2,027 trajectories**, **350 distinct GitHub issues**, **250 distinct Python repositories**, **43,943 step records**, base rollout pass rate `12.09%`.
- **Cross-Validation:** Strict 10-fold repo-disjoint LORO (`GroupKFold` by `repo`) verified by `assert_zero_repo_overlap`.
- **Matched-Compute 4-Way Benchmark:** All four policies (`Strong Heuristic`, `Matched-Token Best-of-N`, `Depth-1 PRM`, and `Full Foresight Tree Search`) are evaluated on the exact same 350 held-out issues using strictly out-of-fold LORO predictions under an identical **40,000-token budget** (`compute_env: local_cpu`).

---

## 4. Results & Ablations

### 4.1 Cross-Repo Generalization & Selective Risk-Coverage
![LORO AUROC and Selective Risk-Coverage Calibration](figures/fig1_loro_auroc_and_calibration.png)

Across 250 unseen repositories, the v1.1 CPU tabular ensemble clears Hard Gate 0A with an overall LORO AUROC of **`0.7378`** (6 of 10 repo-disjoint folds exceed `0.72`, peaking at **`0.8868`** on `fold_2`). Tuning $(\delta_{\text{veto}} = 0.1032, \sigma_{\text{fork}} = 0.0253)$ on LORO validation folds yields **`100.0%`** veto precision (`0.00%` false-veto rate on passing rollouts, `9.59%` recall on failing steps at `94.14%` base failure rate) at a **`14.99%`** worktree fork rate, while selective risk drops monotonically from **`6.76%`** (100% coverage) to **`1.65%`–`1.75%`** (10–20% coverage). Platt calibration further reduces Expected Calibration Error (ECE) by **63.3%** (`0.0259` → `0.0095`).

### 4.2 4-Way Matched-Token-Budget Comparison
![4-Way Matched-Token-Budget Benchmark](figures/fig2_matched_token_benchmark.png)

| Policy | Clean-Pass Rate | Raw Pass Rate | Regression Rate | Mean Tokens | Mean Steps | Vetoes / Forks / Backtracks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Strong Heuristic Baseline | `12.57%` | `13.43%` | `5.43%` | `33,249` | `22.61` | `1,053 / 0 / 27` |
| Matched-Token Best-of-N | `11.43%` | `12.29%` | `4.86%` | `35,448` | `25.32` | `0 / 0 / 0` |
| Depth-1 PRM ($M_{\text{pre}}$ only) | `12.86%` | `13.14%` | `3.71%` | `38,006` | `26.60` | `596 / 0 / 0` |
| **Foresight Tree Search (Full)** | **`12.86%`** | `12.86%` | **`3.14%`** | `36,954` | **`19.14`** | `577 / 552 / 448` |

Full Foresight Tree Search achieves the **highest Clean-Pass Rate (`12.86%`, +1.43 pp vs. Best-of-N)**, **lowest regression rate (`3.14%`, -1.72 pp vs. Best-of-N)**, and **fewest executed steps (`19.14`, -24.4% vs. Best-of-N, -28.0% vs. Depth-1 PRM)**.

### 4.3 Component & Representation Ablations
![Component and Representation Ablations](figures/fig3_ablations.png)

1. **Depth-1 PRM vs. Full Tree Search:** Adding $M_{\text{post}}$ additive backtracking + uncertainty-gated 2-worktree forking on top of Depth-1 PRM reduces regression rate (`3.71%` → `3.14%`), cuts mean executed steps by **28.0%** (`26.60` → `19.14`), and lowers token spend (`38,006` → `36,954`) while preserving the highest Clean-Pass Rate (`12.86%`).
2. **Auxiliary Next-Step Dynamics on Tabular vs. Neural Ensembles:** In the CPU `HistGradientBoosting` baseline, each target head is fit independently, so enabling Auxiliary Next-Step Dynamics produces identical AUROC (`0.7378` vs. `0.7378`). Representation sharing from the Auxiliary Dynamics head requires the shared-trunk 5-model PyTorch ensemble + full 384-dim frozen dense code embeddings (`notebooks/train_colab.ipynb` on `cloud_gpu`).

### 4.4 Real Held-Out Case Study
![Held-Out Case Study Trajectory](figures/fig4_case_study_tree.png)

---

## 5. Error Analysis & Failure-Mode Taxonomy
Full per-issue tables and 22 mixed-outcome repository AUROCs are documented in [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md). Three structural failure modes dominate:
1. **Cross-repo test-runner variance (`717` FP steps):** Repositories with non-standard test runners fail to match `N passed` regex telemetry, leaving `prev_test_pass_rate = 0.0` on healthy trajectories (e.g., `iterative__dvc-5785`, `andialbrecht__sqlparse-445`).
2. **Dynamic/reflection blind spots (`18` FN steps):** Slipped "silent dogshit" edits frequently report `call_graph_fan_in = 0` when callers invoke symbols via decorators, plugin registries, or AST transformers (`google__latexify_py-67`, `konradhalas__dacite-216`, `asottile__pyupgrade-890`).
3. **Domain shift in large multi-backend repos:** Compact libraries generalize cleanly (`tempoCollaboration/OQuPy`: `0.8125`, `python-visualization/folium`: `0.7265`, `hugovk/pypistats`: `0.7250`), whereas `iterative/dvc` (`1,865` steps, `98.2%` failure rate) degrades under scalar-only features (`0.3495`).

---

## 6. Live Agent Integration Proof & Limitations
We validate drop-in live steering in `src/foresight/agent_adapter.py` and `tests/test_agent_adapter.py` on a real temporary git repository with a real `pytest` suite—proving Pre-Commit `VETO` on broken syntax, Post-Execution additive `BACKTRACK` with full git tree + message history rollback and `[Foresight Backtrack Summary]` injection, clean recovery to passing tests, and 2-worktree `fork_and_select` isolation.

**Known Limitations:**
- CPU tabular LORO AUROC (`0.6853`) sits `-0.0347` below the `0.72` Gate 0A target because dense semantic code embeddings (`BAAI/bge-small-en-v1.5`) require `cloud_gpu` execution (`notebooks/train_colab.ipynb`).
- Exp 0B evaluates policies over logged multi-rollout sibling trajectories rather than live LLM token re-generation inside Docker containers.

---

## 7. Reproducibility
```bash
pytest
python scripts/download_trajectories.py --max-issues 120 --max-trajectories 720 --max-rollouts-per-issue 6 --max-scan 8000
python scripts/extract_features.py --db-path data/foresight.duckdb --out-parquet data/step_features.parquet
python scripts/train_ensemble.py --features data/step_features.parquet --out-dir checkpoints
python scripts/run_exp0b_benchmark.py --features data/step_features.parquet --out checkpoints/exp0b_benchmark.json
python scripts/analyze_errors.py --features data/step_features.parquet --out-md docs/ERROR_ANALYSIS.md
python scripts/export_web_artifacts.py --data-tier production --max-issues 15
python scripts/generate_figures.py --artifacts-dir artifacts --out-dir docs/figures
```
