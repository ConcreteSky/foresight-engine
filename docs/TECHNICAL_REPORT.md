# Execution-Grounded Foresight Engine: Pre-Commit Risk Scoring, AST Call-Graph Analysis, and Budget-Aware Backtracking for Coding Agents

**Technical Report (v3.0 — 1,500 Issues · Leak-Free)**  
*Repository:* [ConcreteSky/foresight-engine](https://github.com/ConcreteSky/foresight-engine) · *Data Source:* `nebius/SWE-agent-trajectories` (`8,570` trajectories, `1,500` issues, `725` repositories, `188,917` steps)

---

## Abstract
Coding agents working across multi-turn repositories often propose bloated, syntax-broken, or regression-inducing patches before running expensive test suites. We build the **Execution-Grounded Foresight Engine**, combining: (1) a prefix-invariant Pre-Commit / Post-Execution feature contract backed by an import-qualified Python AST call-graph and real `ruff` diagnostics, (2) a 5-model Process Reward Model (PRM) ensemble calibrated with repo-disjoint Leave-One-Repo-Out (LORO) cross-validation, (3) an additive budget-aware backtracking objective ($V_{\text{retry}}$) with non-polluting git tree snapshots, and (4) uncertainty-gated 2-worktree `git worktree` forking. Across **725 unseen Python repositories (1,500 issues, 188,917 steps)**, our leak-free v3.0 CPU `HistGradientBoosting` ensemble reaches **`0.6970`** cross-repo AUROC (`0.0040` ECE after Platt scaling, `98.95%` veto precision, `1.79%` false-veto rate at `14.99%` fork rate), scaling monotonically from `0.6619` (350 issues) → `0.6760` (750 issues) → `0.6970` (1,500 issues). Under an equal 40,000-token cap in offline rollout replay, Foresight Tree Search achieves `10.33%` `[8.87%, 11.80%]` Clean-Pass Rate (**`+2.07 pp`**, `p < 0.001` vs. Best-of-N), cuts regressions to `4.27%` (**`-2.53 pp`**, `p < 0.001` vs. Best-of-N), and executes `42.56` mean steps (**`-45.07`** steps vs. Best-of-N, **`-40.81`** vs. Depth-1 PRM, `p < 0.001`, measured under offline replay).

---

## 1. Problem & Motivation
Unguided sampling wastes compute on patches that already look broken before tests run, or keeps extending a branch after a test regression. Naive process reward models also run into three common bugs:
1. **Lookahead & Length Leakage:** Mixing post-execution outputs (`post_exit_code`, `delta_tests_failed`) or dividing `step_frac` by the rollout's future `total_steps` inflates offline AUROC while failing at inference time.
2. **Repository Memorization:** Random trajectory splits leak repo idioms across train and test sets; real deployment requires **Leave-One-Repo-Out (LORO)** generalization.
3. **Unstable Backtracking & Git History Pollution:** Multiplicative retry penalties flip sign when $\hat{V}(s_k) < 0$, and running `git commit` on every step pollutes the user's branch history.

---

## 2. Method & Mathematical Formulation

### 2.1 Prefix-Invariant Feature Contract & Import-Qualified AST Call-Graph
Features are partitioned into `PRE_COMMIT_COLS` ($M_{\text{pre}}$) and `POST_EXEC_COLS` ($M_{\text{post}}$). `step_frac = min(1.0, step_idx / 30)` and `tokens_rem_frac = max(0.0, 1.0 - cum_tokens / 40000)` use fixed inference-known budgets so truncating or extending future steps produces bit-for-bit identical `PRE_COMMIT_COLS` at step $t$ (verified in `tests/test_zero_leakage.py`).

`ASTCallGraph` builds an import/module-qualified `symbol -> callers` index so common method names (`parse`, `get`, `run`, `validate`, `close`) in unrelated classes do not collide unless the caller imports the target module or symbol.

### 2.2 Multi-Head PRM Ensemble & Pre-Commit Gate
Each ensemble member $m \in \{1,\dots,5\}$ predicts hidden-test survival $\hat{p}_{\text{pass}}$, regression risk $\hat{p}_{\text{reg}}$, non-circular episode hygiene $\hat{q}_{\text{hygiene}}$, and remaining token cost $\hat{c}_{\text{rem}}$, with an ablated Auxiliary Next-Step Dynamics head $(\Delta \text{tests\_pass}_{t+1}, \Delta \text{thrash}_{t+1})$. Scalarized value is:
$$\hat{V}(s) = \hat{p}_{\text{pass}} - w_{\text{reg}} \hat{p}_{\text{reg}} + w_q \hat{q}_{\text{hygiene}}$$
with ensemble spread $\hat{\sigma}_t = \text{Std}_m(\hat{V}^{(m)}(s))$ and step-relative advantage $\Delta \hat{V}_t = \hat{V}_{\text{pre}}(s_t, a_t) - \hat{V}_{\text{post}}(s_t)$:
1. **VETO:** $\Delta \hat{V}_t \le -\delta_{\text{veto}}$ and $\hat{\sigma}_t \le \sigma_{\text{fork}}$.
2. **FORK (2 Worktrees):** $\hat{\sigma}_t > \sigma_{\text{fork}}$ and $B_{\text{rem}} \ge 2 c_{\text{fork}}$.
3. **COMMIT:** otherwise.

### 2.3 Additive Budget-Aware Backtracking ($V_{\text{retry}}$)
We track progress $\text{prog}(s_k) \in [0, 3]$ and score earlier checkpoints with an additive formula that stays monotonic when $\hat{V}(s_k) < 0$:
$$V_{\text{retry}}(s_k \mid B_{\text{rem}}) = \begin{cases} -\infty & \text{if } B_{\text{rem}} < \hat{c}_{\text{rem}}(s_k) + c_{\text{ov}} \text{ or } n_{\text{fail}}(s_k) \ge N_{\max} \\ \hat{V}(s_k) - \gamma \cdot n_{\text{fail}}(s_k) - \lambda_{\text{bt}} c_{\text{ov}} - \beta_{\text{prog}} \max\big(0, \text{prog}(s_t) - \text{prog}(s_k)\big) & \text{otherwise} \end{cases}$$
On rollback, `ForesightAgentWrapper` restores the working tree via non-polluting `git read-tree --reset -u <tree_sha>` (zero extra commits on the user's branch) and injects `[Foresight Backtrack Summary]`.

---

## 3. Experimental Setup & Results

### 3.1 Cross-Repo Generalization, Data-Scaling Curve & Neural Ablation
![LORO AUROC and Selective Risk-Coverage Calibration](figures/fig1_loro_auroc_and_calibration.png)
![Data-Scaling Curve Across 350, 750, and 1,500 Issues](figures/fig5_data_scaling.png)

Across 725 unseen repositories (`188,917` steps, `45` blobless-mirrored repos, `65,863` parsed edit steps, `12,688` non-zero `call_graph_fan_in` steps, `32,868` non-zero `ruff` steps):
- **CPU 5-Model `HistGradientBoosting` (15 engineered scalars):** **`0.6970`** LORO AUROC (`0.0040` post-Platt ECE, `98.95%` veto precision, `8.81%` recall on failing steps, `1.79%` false-veto rate on wins at `14.99%` fork rate, $\delta_{\text{veto}}=0.0505, \sigma_{\text{fork}}=0.0115$).
- **Data-Scaling Curve (`seed = 42`):** `350` issues → `0.6619` AUROC; `750` issues → `0.6760` AUROC; `1,500` issues → `0.6970` AUROC (`+0.0351` gain from 4.3× scale).
- **Colab T4 GPU Neural Ablation (350-issue leak-free slice):** 5-model PyTorch MLP on raw 384-dim `BAAI/bge-small-en-v1.5` embeddings scored `0.6197` without Auxiliary Next-Step Dynamics and `0.6084` with it ($\Delta = -0.0113$), underperforming the 15-feature tabular ensemble. `notebooks/train_colab.ipynb` is updated to evaluate 3 compact Pre-Commit `bge-small` semantic cosine scalars at the 1,500-issue scale.

### 3.2 Equal Token Cap (40k) — Offline Rollout Replay (1,500 Held-Out Issues)
![4-Way Equal Token Cap Offline Replay](figures/fig2_matched_token_benchmark.png)

| Policy | Clean-Pass Rate (95% CI) | Raw Pass Rate | Regression Rate (95% CI) | Mean Tokens | Mean Steps | Vetoes / Forks / Backtracks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Strong Heuristic Baseline | `7.53%` `[6.27%, 8.87%]` | `8.00%` | `3.07%` `[2.20%, 4.00%]` | `14,263` | `41.52` | `5,517 / 0 / 161` |
| Matched-Token Best-of-N | `8.27%` `[7.00%, 9.67%]` | `8.80%` | `6.80%` `[5.53%, 8.07%]` | `30,902` | `87.63` | `0 / 0 / 0` |
| Depth-1 PRM ($M_{\text{pre}}$ only) | `10.13%` `[8.67%, 11.67%]` | `10.60%` | `4.20%` `[3.27%, 5.20%]` | `29,457` | `83.37` | `2,641 / 0 / 0` |
| **Foresight Tree Search (Full)** | **`10.33%`** `[8.87%, 11.80%]` | `10.80%` | **`4.27%`** `[3.27%, 5.33%]` | `26,711` | **`42.56`** | `2,563 / 2,873 / 3,731` |

Paired bootstrap difference tests (`B = 2000`, `seed = 42`, `N = 1,500`):
- **Foresight Tree − Best-of-N:** Clean-Pass **`+2.07 pp`** `[+0.93, +3.27]` (`p < 0.001`), Regression **`-2.53 pp`** `[-3.87, -1.27]` (`p < 0.001`), Mean Steps **`-45.07`** `[-46.22, -43.95]` (`p < 0.001`).
- **Depth-1 PRM − Best-of-N:** Clean-Pass **`+1.87 pp`** `[+0.73, +3.07]` (`p = 0.001`), Regression **`-2.60 pp`** `[-3.80, -1.33]` (`p < 0.001`), Mean Steps **`-4.26`** `[-5.54, -2.98]` (`p < 0.001`).
- **Foresight Tree − Depth-1 PRM:** Clean-Pass `+0.20 pp` `[-0.67, +1.00]` (`p = 0.684`), Regression `+0.07 pp` `[-0.87, +0.93]` (`p = 0.976`), Mean Steps **`-40.81`** `[-42.02, -39.70]` (`p < 0.001`).

Note: Gate 0B evaluates policies by replaying pre-recorded multi-rollout trajectories offline; it is an offline proxy and does not capture how a live agent's subsequent steps would change after a veto or backtrack.

![Component and Representation Ablations](figures/fig3_ablations.png)
![Held-Out Case Study Trajectory](figures/fig4_case_study_tree.png)

---

## 4. Error Analysis & Known Limitations
Full per-issue tables and 202 mixed-outcome repository AUROCs are in [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md).
1. **Cross-repo test-runner variance:** Repos with non-standard test runners do not match standard `N passed` regexes, leaving `prev_test_pass_rate = 0.0`.
2. **Dynamic/reflection calls:** Silent regressions or unverified failures can report `call_graph_fan_in = 0` when callers dispatch dynamically.
3. **Offline replay proxy:** Live 10–15 issue `SWE-bench_Lite` Docker evaluation is implemented in `scripts/run_closed_loop_eval.py` (with BM25/TF-IDF file retrieval and isolated per-repo Docker `pytest` setup) for hosts with Docker + an LLM API key.
