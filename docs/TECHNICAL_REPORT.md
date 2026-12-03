# Execution-Grounded Foresight Engine: Pre-Commit Risk Scoring, AST Call-Graph Analysis, and Budget-Aware Backtracking for Coding Agents

**Technical write-up (v3.0 — 1,500 Issues · Leakage-Checked)**  
*Repository:* [ConcreteSky/foresight-engine](https://github.com/ConcreteSky/foresight-engine) · *Data Source:* `nebius/SWE-agent-trajectories` (`8,570` trajectories, `1,500` issues, `725` repositories, `188,917` steps)

---

## Abstract
Coding agents working across multi-turn repositories often propose bloated, syntax-broken, or regression-inducing patches before running expensive test suites. We build the **Execution-Grounded Foresight Engine**, combining: (1) a prefix-invariant Pre-Commit / Post-Execution feature contract backed by an import-qualified Python AST call-graph and real `ruff` diagnostics, (2) a 5-model Process Reward Model (PRM) ensemble calibrated with repo-disjoint Leave-One-Repo-Out (LORO) cross-validation, (3) an additive budget-aware backtracking objective ($V_{\text{retry}}$) with non-polluting git tree snapshots, and (4) uncertainty-gated 2-worktree `git worktree` forking. Across **725 unseen Python repositories (1,500 issues, 188,917 steps)**, our leakage-checked v3.0 CPU `HistGradientBoosting` ensemble reaches **`0.6970`** cross-repo AUROC (`0.9760` PR-AUC vs. `0.9503` base rate, `0.0040` ECE after Platt scaling, `98.95%` veto precision, `1.79%` false-veto rate at `14.99%` fork rate; `+0.0179` over a trivial 3-feature logistic regression baseline at `0.6791`, and `0.6692` from `step_frac` + `tokens_rem_frac` alone), scaling monotonically from `0.6619` (350 issues) → `0.6760` (750 issues) → `0.6970` (1,500 issues). Masking `step_frac` and `tokens_rem_frac` drops the deployed ensemble to `0.5598` AUROC (`-0.1373`), and evaluating four leakage-checked alternative targets (`y_reg`, `y_hygiene_bad`, `y_combined_step_bad`, `y_step_pass_delta`) did not trigger model replacement. Under an equal 40,000-token cap in offline rollout replay, Foresight Tree Search achieves `10.33%` `[8.87%, 11.80%]` Clean-Pass Rate (**`+2.07 pp`**, `p < 0.001` vs. Best-of-N (40k cap)), cuts regressions to `4.27%` (**`-2.53 pp`**, `p < 0.001` vs. Best-of-N (40k cap)), and reduces token spend to `26,711` mean tokens (**`-4,191`** tokens / **`-13.6%`** vs. Best-of-N (40k cap), **`-2,746`** tokens / **`-9.3%`** vs. Depth-1 PRM, `p < 0.001`, with `42.56` committed mean steps\* under offline replay).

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
- **Trivial Logistic Regression Baselines:** `0.6692` LORO AUROC (`0.9730` PR-AUC) from 2 step/budget scalars (`step_frac`, `tokens_rem_frac`), `0.6761` from (`step_frac`, `source_diff_lines`), and `0.6791` LORO AUROC (`0.9746` PR-AUC) from 3 scalars (`step_frac`, `source_diff_lines`, `test_diff_ratio`).
- **CPU 5-Model `HistGradientBoosting` (15 engineered scalars):** **`0.6970`** LORO AUROC (`0.9760` PR-AUC, `+0.0257` over `0.9503` base rate; `+0.0179` vs. 3-feature logistic baseline, `0.0040` post-Platt ECE, `98.95%` veto precision, `8.81%` recall on failing steps, `1.79%` false-veto rate on wins at `14.99%` fork rate, $\delta_{\text{veto}}=0.0505, \sigma_{\text{fork}}=0.0115$). Masking `step_frac` and `tokens_rem_frac` to `0` drops this deployed ensemble to **`0.5598`** AUROC (`-0.1373`, `0.9603` PR-AUC, `98.10%` veto precision).
- **Data-Scaling Curve (`seed = 42`):** `350` issues → `0.6619` AUROC; `750` issues → `0.6760` AUROC; `1,500` issues → `0.6970` AUROC (`+0.0351` gain from 4.3× scale).
- **Colab T4 GPU Neural & Semantic-Scalar Ablations (1,500 Issues · 725 Repos · 188,917 Steps):** Because Colab ran `extract_features.py` without the 45 local bare repo mirrors (`3.08%` edit steps with non-zero fan-in vs. `11.41%` locally), Colab's matched 15-feature `HistGradientBoosting` baseline scores `0.6941` LORO AUROC and `98.76%` veto precision (vs. `0.6970` AUROC / `98.95%` veto precision locally with 45 mirrors). On that exact Colab feature table, adding 3 compact Pre-Commit `BAAI/bge-small-en-v1.5` cosine scalars lifts AUROC to **`0.6990`** (`+0.0049`) and veto precision to **`99.04%`** (`+0.28 pp`). On the same 1,500-issue Colab T4 run, the 5-model PyTorch Neural PRM (15 scalars + compact 16-dim hashed embeddings) jumped from `0.6197` (No Aux) / `0.6084` (With Aux) with 384-dim `bge-small` at 350 issues to **`0.6808`** (No Aux) / **`0.6815`** (With Aux, `+0.0007`), closing much of the gap with scale while still trailing Tabular HGB (`0.6941` / `0.6990`).

### 3.2 Equal Token Cap (40k) — Offline Rollout Replay (1,500 Held-Out Issues)
![4-Way Equal Token Cap Offline Replay](figures/fig2_matched_token_benchmark.png)

| Policy | Clean-Pass Rate (95% CI) | Raw Pass Rate | Regression Rate (95% CI) | Mean Tokens | Mean Steps\* | Vetoes / Forks / Backtracks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Strong Heuristic Baseline | `7.53%` `[6.27%, 8.87%]` | `8.00%` | `3.07%` `[2.20%, 4.00%]` | `14,263` | `41.52` | `5,517 / 0 / 161` |
| Best-of-N (40k cap) | `8.27%` `[7.00%, 9.67%]` | `8.80%` | `6.80%` `[5.53%, 8.07%]` | `30,902` | `87.63` | `0 / 0 / 0` |
| Depth-1 PRM ($M_{\text{pre}}$ only) | `10.13%` `[8.67%, 11.67%]` | `10.60%` | `4.20%` `[3.27%, 5.20%]` | `29,457` | `83.37` | `2,641 / 0 / 0` |
| **Foresight Tree Search (Full)** | **`10.33%`** `[8.87%, 11.80%]` | `10.80%` | **`4.27%`** `[3.27%, 5.33%]` | **`26,711`** | `42.56` | `2,563 / 2,873 / 3,731` |

Paired bootstrap difference tests (`B = 2000`, `seed = 42`, `N = 1,500`):

| Comparison | Clean-Pass Δ (95% CI, `p`) | Regression Δ (95% CI, `p`) | Mean Tokens Δ (95% CI, `p`) |
| :--- | :---: | :---: | :---: |
| **Foresight Tree − Strong Heuristic** | **`+2.80 pp`** `[+1.60, +4.00]` (**`p < 0.001`**) | `+1.20 pp` `[+0.13, +2.33]` (`p = 0.029`) | `+12,448` `[+11,985, +12,903]` (`p < 0.001`) |
| **Foresight Tree − Best-of-N (40k cap)** | **`+2.07 pp`** `[+0.93, +3.27]` (**`p < 0.001`**) | **`-2.53 pp`** `[-3.87, -1.27]` (**`p < 0.001`**) | **`-4,191`** `[-4,587, -3,804]` (**`p < 0.001`**, `-13.6%`) |
| **Depth-1 PRM − Best-of-N (40k cap)** | **`+1.87 pp`** `[+0.73, +3.07]` (**`p = 0.001`**) | **`-2.60 pp`** `[-3.80, -1.33]` (**`p < 0.001`**) | **`-1,445`** `[-1,904, -970]` (**`p < 0.001`**, `-4.7%`) |
| **Foresight Tree − Depth-1 PRM** | `+0.20 pp` `[-0.67, +1.00]` (`p = 0.684`) | `+0.07 pp` `[-0.87, +0.93]` (`p = 0.976`) | **`-2,746`** `[-3,160, -2,334]` (**`p < 0.001`**, `-9.3%`) |

\*`Mean Steps` sums executed steps across probed/aborted rollouts and excludes vetoed/forked steps, so **Mean Tokens** (`-13.6%` / `-4,191` tokens vs. Best-of-N (40k cap); `-9.3%` / `-2,746` tokens vs. Depth-1 PRM) is the primary efficiency metric. Note: Gate 0B evaluates policies by replaying pre-recorded multi-rollout trajectories offline; it is an offline proxy and does not capture how a live agent's subsequent steps would change after a veto or backtrack.

![Component and Representation Ablations](figures/fig3_ablations.png)
![Held-Out Case Study Trajectory](figures/fig4_case_study_tree.png)

### 3.3 Feature-Group Ablation & Within-Issue Ranking (Diagnostic)
To measure which of the 15 Pre-Commit scalar features carry predictive signal, we ran a single-threaded 10-fold LORO ablation on `data/step_features.parquet` (`188,917` steps, `725` repos, `10` LORO folds) using a 1-seed `HistGradientBoostingClassifier(max_depth=5, learning_rate=0.06, max_iter=150, min_samples_leaf=20, random_state=42)` trained to predict `y_unverified_failure` directly. Note that this 1-seed direct diagnostic (`0.7502` OOF AUROC) is distinct from the deployed multi-head `TabularPRMEnsemble`, which scores `1 - p_pass + 0.5 * p_reg` across 5 seeds and achieves `0.6970` LORO AUROC (Section 3.1).

| Variant (Dropped Feature Group) | OOF AUROC | Δ vs. Full 15 |
| :--- | :---: | :---: |
| **Full 15 features** (direct `y_unverified_failure`, 1-seed) | **`0.7502`** | `—` |
| Drop **Progress & Budget** (`step_frac`, `tokens_rem_frac`, `prog_score`, `thrash_ratio_prev`) | **`0.5809`** | **`-0.1694`** |
| Drop **Static Analysis & AST** (`ast_parse_ok`, `call_graph_fan_in`, `cyclomatic_delta`, `ruff_new_errors`) | **`0.7223`** | **`-0.0280`** |
| Drop **Prior Execution Telemetry** (`prev_exit_code`, `prev_test_pass_rate`, `prev_tests_ran`) | **`0.7495`** | **`-0.0007`** |
| Drop **Diff Size & Hygiene** (`source_diff_lines`, `test_diff_lines`, `unrelated_file_scatter`, `issue_symbol_cosine`) | **`0.7525`** | **`+0.0022`** |

**Within-Issue Step Ranking (`full_15` OOF predictions):** Across all `267` mixed-outcome issues (out of `1,500`) that contain both passing and failing trajectory steps, ranking steps within the same issue yields a **mean within-issue AUROC of `0.7574`** and a **median of `0.7495`** (IQR `[0.6674, 0.8509]`), with **`95.88%`** of mixed issues exceeding `0.50` and **`64.79%`** exceeding `0.70`. This confirms the feature signal separates better from worse candidate trajectories on the same bug rather than merely separating easy repositories from hard ones.

### 3.4 Target Audit & Replacement Check (Tasks B0–B2)
Because `186,949 / 188,917` (`98.96%`) steps satisfy `y_unverified_failure == (1 - y_pass)`, `177,555` (`93.99%`) belong to failed episodes, and `145,734` (`77.14%` of all steps; `81.18%` of positive labels) are labeled bad solely via episode outcome (`y_reg == 0` and `ast_parse_ok == 1`), we audited the deployed model under step/budget masking and tested four leakage-checked alternative targets under 10-fold LORO ([BENCHMARKS.md](BENCHMARKS.md)):

| Target | Subset (`n` / Repos) | Positives (Base Rate) | Full HGB (AUROC / PR-AUC / Rec@90%) | Content-Only HGB (AUROC / PR-AUC / Rec@90%) | 3-Feat LogReg (AUROC / PR-AUC / Rec@90%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`y_unverified_failure`** (deployed 5-seed) | `188,917` / `725` | `179,523` (`95.03%`) | `0.6970` / `0.9760` / `1.0000` (trivial\*) | `0.5598` / `0.9603` / `1.0000` (trivial\*) | `0.6791` / `0.9746` / `1.0000` (trivial\*) |
| **`y_reg`** (step test regression) | `188,917` / `725` | `970` (`0.51%`) | `0.9328` / `0.1294` / `0.00%` | `0.8658` / `0.0934` / `0.00%` | `0.6420` / `0.0074` / `0.00%` |
| **`y_hygiene_bad`** (`ast_parse_ok == 0` or `ruff > 0`) | `188,917` / `725` | `32,868` (`17.40%`) | `0.9604` / `0.8368` / `38.56%` | `0.9494` / `0.7762` / `17.97%` | `0.7967` / `0.4468` / `0.00%` |
| **`y_combined_step_bad`** (`y_reg == 1` or hygiene) | `188,917` / `725` | `33,789` (`17.89%`) | `0.9552` / `0.8283` / `37.28%` | `0.9429` / `0.7699` / `17.11%` | `0.7885` / `0.4446` / `0.00%` |
| **`y_step_pass_delta`** (test-run subset) | `3,587` / `271` | `1,201` (`33.48%`) | `0.8237` / `0.7237` / `21.65%` | `0.6870` / `0.4543` / `0.00%` | `0.6386` / `0.4182` / `0.00%` |

\*For `y_unverified_failure`, Recall@90% precision is trivially `1.0000` because the `95.03%` base rate already exceeds `90%`; at the calibrated veto cutoff, full veto precision is `98.95%` (`+3.92 pp` lift, `8.81%` recall) vs. `98.10%` (`+3.07 pp` lift) when `step_frac` and `tokens_rem_frac` are masked out.

**Replacement Decision (Keep `0.6970` Deployed Model):** None of the candidate targets triggered replacement under the B2 rule: `y_reg` hits `0.00%` recall@90% precision; `y_hygiene_bad` and `y_combined_step_bad` (dropped leaky `ast_parse_ok`, `ruff_new_errors`) are `97.3%` static syntax/ruff signals already computed deterministically without ML; and `y_step_pass_delta` covers only `1.9%` of steps and drops to `0.00%` content-only recall@90%.

---

## 4. Error Analysis & Known Limitations
Full per-issue tables and 202 mixed-outcome repository AUROCs are in [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md).
1. **Cross-repo test-runner variance:** Repos with non-standard test runners do not match standard `N passed` regexes, leaving `prev_test_pass_rate = 0.0`.
2. **Dynamic/reflection calls:** Silent regressions or unverified failures can report `call_graph_fan_in = 0` when callers dispatch dynamically.
3. **Episode-inherited step labels:** `y_pass` (and `y_unverified_failure`) inherits the parent episode's final outcome (`186,949 / 188,917` steps, `98.96%`, satisfy `y_unverified_failure == (1 - y_pass)`; `177,555`, `93.99%`, belong to failed episodes; `145,734`, `77.14%` of all steps / `81.18%` of positives, are labeled bad solely via episode outcome). Consequently, `step_frac` + `tokens_rem_frac` logistic regression reaches `0.6692` AUROC (`0.9730` PR-AUC), 3-feature logistic regression reaches `0.6791` AUROC (`0.9746` PR-AUC), and masking `step_frac` and `tokens_rem_frac` drops the deployed 5-seed ensemble from `0.6970` to `0.5598` AUROC (`-0.1373`).
4. **Offline replay proxy & pending closed-loop run:** Live `SWE-bench_Lite` Docker evaluation is implemented in `scripts/run_closed_loop_eval.py` (with BM25/TF-IDF file retrieval and isolated per-repo Docker `pytest` setup). Docker and LLM API keys are not present in the local build environment, so no closed-loop numbers are reported yet (see [BENCHMARKS.md](BENCHMARKS.md) for the GitHub Codespaces and Docker Desktop runbook with `--max-cost-usd 5.0` and auto-resume).

---

## 5. Research Takeaways & Future Thesis Directions
- **Progress, budget, and static analysis drive the tabular signal:** Dropping Progress & Budget collapses the 1-seed direct diagnostic AUROC from `0.7502` to `0.5809` (`-0.1694`), and masking just `step_frac` and `tokens_rem_frac` in the deployed 5-seed `TabularPRMEnsemble` drops AUROC from `0.6970` to `0.5598` (`-0.1373`, `0.9760` → `0.9603` PR-AUC). Dropping Static Analysis & AST drops the 1-seed diagnostic to `0.7223` (`-0.0280`), while Prior Execution Telemetry (`-0.0007`) and Diff Size & Hygiene (`+0.0022`) add minimal marginal lift. Because trajectory step progress and budget depletion correlate strongly with eventual failure, a 2-feature step+budget logistic baseline reaches `0.6692` LORO AUROC and a 3-feature logistic baseline reaches `0.6791`, leaving `+0.0179` (`0.6970`) for the full 15-feature multi-head ensemble.
- **Episode-inherited labels cap step-level AUROC while candidate targets miss the replacement bar:** `77.14%` of all steps (`145,734 / 188,917`) carry `y_unverified_failure = 1` solely because their episode failed at the end, even when `y_reg == 0` and `ast_parse_ok == 1`. Penalizing sound intermediate edits in failing episodes creates irreducible label noise. In Task B1/B2, predicting `y_reg` (`n = 970`, `0.51%` base rate) reaches `0.9328` Full HGB AUROC (`0.8658` content-only; `0.6420` 3-feat LogReg) but only `0.1294` PR-AUC and `0.00%` recall@90% precision; `y_hygiene_bad` (`0.9604` / `0.8368` / `38.56%`) and `y_combined_step_bad` (`0.9552` / `0.8283` / `37.28%`) are `97.3%` deterministic static syntax/ruff signals already known without ML; and `y_step_pass_delta` covers only `1.9%` of steps (`n = 3,587`, `271` repos) with `0.00%` content-only recall@90%. Thus, the deployed `0.6970` model was kept.
- **Within-issue ranking confirms real intra-bug discrimination:** Across the `267` mixed-outcome issues, the `full_15` diagnostic achieves a mean within-issue AUROC of `0.7574` (median `0.7495`, `95.88% > 0.50`, `64.79% > 0.70`). Even when controlling for issue and repository difficulty, the pre-commit features distinguish winning from failing trajectory steps on the same bug.
- **Budget-aware search turns modest step accuracy into real token savings:** Even with `0.6970` deployed step-level AUROC, high-precision selective vetoing (`98.95%` precision at `1.79%` false-veto rate), uncertainty-gated 2-worktree forking, and additive $V_{\text{retry}}$ backtracking avoid spending tokens down dead-end branches—cutting mean spend by `13.6%` (`-4,191` tokens) and regressions by `-2.53 pp` while lifting Clean-Pass Rate by `+2.07 pp` vs. Best-of-N under an equal 40k cap.
- **Next master's-level thesis directions:** Three concrete steps would address the current bottlenecks: (1) replacing episode-inherited labels with true per-step counterfactual or intermediate execution labels (e.g., running the repo test subset per edit checkpoint during offline curation), (2) running live multi-seed Docker closed-loop evaluations (`scripts/run_closed_loop_eval.py`) to verify how agent trajectories adapt after live vetoes and rollbacks rather than relying on static offline replay, and (3) extending compact semantic code-change representations beyond the 3 `bge-small` cosine scalars (`+0.0049` tabular AUROC lift, `0.6941` → `0.6990`) toward diff-aware AST/control-flow encoders or fine-tuned patch representations, since the frozen 384-dim MLP (`0.6808` / `0.6815` at 1,500 issues) still trails Tabular HGB.
