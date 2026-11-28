# Execution-Grounded Foresight Engine: Pre-Commit Risk Scoring, AST Call-Graph Analysis, and Budget-Aware Backtracking for Coding Agents

**Technical Report (v2.0 Leak-Free)**  
*Repository:* [ConcreteSky/foresight-engine](https://github.com/ConcreteSky/foresight-engine) · *Data Source:* `nebius/SWE-agent-trajectories` (`2,027` trajectories, `350` issues, `250` repositories, `43,943` steps)

---

## Abstract
Coding agents working across multi-turn repositories often propose bloated, syntax-broken, or regression-inducing patches before running expensive test suites. We build the **Execution-Grounded Foresight Engine**, combining: (1) a prefix-invariant Pre-Commit / Post-Execution feature contract backed by an import-qualified Python AST call-graph and real `ruff` diagnostics, (2) a 5-model Process Reward Model (PRM) ensemble calibrated with repo-disjoint Leave-One-Repo-Out (LORO) cross-validation, (3) an additive budget-aware backtracking objective ($V_{\text{retry}}$) with non-polluting git tree snapshots, and (4) uncertainty-gated 2-worktree `git worktree` forking. Across **250 unseen Python repositories (350 issues, 43,943 steps)**, our leak-free v2.0 CPU `HistGradientBoosting` ensemble reaches **`0.6939`** cross-repo AUROC (`0.0064` ECE after Platt scaling, `98.69%` veto precision at `14.99%` fork rate), outperforming a 5-model PyTorch MLP on 384-dim `BAAI/bge-small-en-v1.5` embeddings trained on Colab T4 GPU (`0.6197` without Aux Dynamics, `0.6084` with Aux Dynamics). Under an equal 40,000-token cap in offline rollout replay, Foresight Tree Search achieves `14.00%` `[10.57%, 17.43%]` Clean-Pass Rate and `3.71%` `[1.71%, 5.71%]` regression rate in `32.87` mean steps (measured under offline replay), compared to `11.43%` `[8.29%, 14.57%]` Clean-Pass and `7.14%` `[4.57%, 10.00%]` regressions for Matched-Token Best-of-N.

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

### 3.1 Cross-Repo Generalization & Colab T4 GPU Neural Ablation
![LORO AUROC and Selective Risk-Coverage Calibration](figures/fig1_loro_auroc_and_calibration.png)

Across 250 unseen repositories (`43,943` steps, `20` blobless-mirrored repos, `14,586` parsed edit steps, `2,147` non-zero `call_graph_fan_in` steps, `7,299` non-zero `ruff` steps):
- **CPU 5-Model `HistGradientBoosting` (15 engineered scalars):** **`0.6939`** LORO AUROC (`0.6936` on Colab), `0.0064` post-Platt ECE, `98.69%` veto precision (`19.91%` recall on failing steps, `4.26%` false-veto rate on wins) at `14.99%` fork rate ($\delta_{\text{veto}}=0.0455, \sigma_{\text{fork}}=0.0222$).
- **Colab T4 GPU 5-Model PyTorch MLP + 384-d `BAAI/bge-small-en-v1.5`:** **`0.6197`** without Auxiliary Next-Step Dynamics (`311.9s`), **`0.6084`** with Auxiliary Next-Step Dynamics (`351.3s`, $\Delta = -0.0113$). Frozen high-dimensional text embeddings overfit repo-specific vocabulary under strict repo-disjoint LORO, validating deployment of the compact `< 2 MB` tabular model.

### 3.2 Equal Token Cap (40k) — Offline Rollout Replay (350 Held-Out Issues)
![4-Way Equal Token Cap Offline Replay](figures/fig2_matched_token_benchmark.png)

| Policy | Clean-Pass Rate (95% CI) | Raw Pass Rate | Regression Rate (95% CI) | Mean Tokens | Mean Steps | Vetoes / Forks / Backtracks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Strong Heuristic Baseline | `11.43%` `[8.29%, 14.57%]` | `12.29%` | `4.29%` `[2.29%, 6.57%]` | `14,674` | `43.13` | `1,308 / 0 / 48` |
| Matched-Token Best-of-N | `11.43%` `[8.29%, 14.57%]` | `12.00%` | `7.14%` `[4.57%, 10.00%]` | `30,674` | `88.82` | `0 / 0 / 0` |
| Depth-1 PRM ($M_{\text{pre}}$ only) | **`14.57%`** `[10.86%, 18.29%]` | `14.86%` | `4.29%` `[2.29%, 6.29%]` | `22,444` | `65.16` | `1,186 / 0 / 0` |
| **Foresight Tree Search (Full)** | **`14.00%`** `[10.57%, 17.43%]` | `14.00%` | **`3.71%`** `[1.71%, 5.71%]` | `22,777` | **`32.87`** | `880 / 656 / 810` |

Note: Gate 0B evaluates policies by replaying pre-recorded multi-rollout trajectories offline; it is an offline proxy and does not capture how a live agent's subsequent steps would change after a veto or backtrack. 95% CIs are computed with `B = 2000` paired bootstrap resamples (`scripts/bootstrap_ci.py`, `seed = 42`).

![Component and Representation Ablations](figures/fig3_ablations.png)
![Held-Out Case Study Trajectory](figures/fig4_case_study_tree.png)

---

## 4. Error Analysis & Known Limitations
Full per-issue tables and 66 mixed-outcome repository AUROCs are in [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md).
1. **Cross-repo test-runner variance (`2,287` FP steps):** Repos with non-standard test runners do not match standard `N passed` regexes, leaving `prev_test_pass_rate = 0.0`.
2. **Dynamic/reflection calls (`2` FN steps):** Silent regressions or unverified failures can report `call_graph_fan_in = 0` when callers dispatch dynamically.
3. **Sample-size noise & offline proxy:** On 350 issues, small percentage differences between policies can fall within sampling noise; 95% bootstrap CIs are shown above. Live 10–15 issue `SWE-bench_Lite` Docker evaluation is implemented in `scripts/run_closed_loop_eval.py` for hosts with Docker + an LLM API key.
