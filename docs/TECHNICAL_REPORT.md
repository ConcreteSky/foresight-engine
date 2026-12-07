# Execution-Grounded Foresight Engine: Pre-Commit Risk Scoring, AST Call-Graph Analysis, and Budget-Aware Backtracking for Coding Agents

**Technical write-up (v3.0 — 1,500 Issues · Post-Fix Clean · Leakage-Checked)**  
*Repository:* [ConcreteSky/foresight-engine](https://github.com/ConcreteSky/foresight-engine) · *Data Source:* `nebius/SWE-agent-trajectories` (`8,570` trajectories, `1,500` issues, `725` repositories, `188,917` steps)

---

## Abstract
Coding agents working across multi-turn repositories often propose bloated, syntax-broken, or regression-inducing patches before running expensive test suites. We build the **Execution-Grounded Foresight Engine**, combining: (1) a prefix-invariant Pre-Commit / Post-Execution feature contract backed by an import-qualified Python AST call-graph and syntax/`ruff` checks, (2) a 5-model Process Reward Model (PRM) ensemble calibrated with repo-disjoint Leave-One-Repo-Out (LORO) cross-validation, (3) an additive budget-aware backtracking objective ($V_{\text{retry}}$) with non-polluting git tree snapshots, and (4) uncertainty-gated 2-worktree `git worktree` forking. After fixing four same-step extractor leaks (L1–L4 in `scripts/extract_features.py`; see `paper/evidence/leak_impact.md`) and regenerating `data/step_features.parquet`, across **725 unseen Python repositories (1,500 issues, 188,917 steps)** our leakage-checked v3.0 CPU `HistGradientBoosting` ensemble reaches **`0.7022`** cross-repo composite AUROC (`0.9738` PR-AUC vs. `0.9461` base rate; `0.7092` AUROC on `1 - p_pass` alone; `-0.0178` short of the pre-registered `0.72` Gate 0A target; `0.0031` ECE after in-sample Platt scaling, `98.59%` veto precision, `2.17%` false-veto rate at `14.98%` fork rate; `+0.0355` over a trivial 3-feature logistic regression baseline at `0.6667`, and `0.6566` from `step_frac` + `tokens_rem_frac` alone), scaling monotonically from `0.6697` (350 issues) → `0.6836` (750 issues) → `0.7022` (1,500 issues). Masking `step_frac` and `tokens_rem_frac` drops the deployed ensemble to `0.5735` composite AUROC (`-0.1288`), and evaluating leakage-checked step-local targets (`y_reg`, `y_hygiene_bad`, `y_combined_step_bad`) did not trigger model replacement. Under an equal 40,000-token cap in offline rollout replay, Foresight Tree Search achieves `10.13%` `[8.67%, 11.73%]` Clean-Pass Rate (**`+1.87 pp`**, `p = 0.003` vs. Best-of-N (40k cap)), cuts regressions to `5.20%` (**`-3.67 pp`**, `p < 0.0005` vs. Best-of-N (40k cap)), and reduces token spend to `28,063.6` mean tokens (**`-2,838.2`** tokens / **`-9.2%`** vs. Best-of-N (40k cap), **`-4,104.7`** tokens / **`-12.8%`** vs. Depth-1 PRM, `p < 0.0005`, with `45.56` committed mean steps\* under offline replay; Depth-1 PRM achieves `10.33%` Clean-Pass, statistically tied at `-0.20 pp`, `p = 0.703`, while spending `32,168.3` tokens).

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
Each ensemble member $m \in \{1,\dots,5\}$ predicts hidden-test survival $\hat{p}_{\text{pass}}$, regression risk $\hat{p}_{\text{reg}}$, non-circular episode hygiene $\hat{q}_{\text{hygiene}}$, and remaining token cost $\hat{c}_{\text{rem}}$, with an optional training-time Auxiliary Next-Step Dynamics head $(\Delta \text{tests\_pass}_{t+1}, \Delta \text{thrash}_{t+1})$ (note: `export_tabular_ensemble_json` defaults to `include_aux=False`, so the deployed `PurePythonPRMEnsemble` in `artifacts/prm_weights.json` exports the 4 primary heads only and returns `0.0` for the two auxiliary dynamics fields). Scalarized value is:
$$\hat{V}(s) = \hat{p}_{\text{pass}} - w_{\text{reg}} \hat{p}_{\text{reg}} + w_q \hat{q}_{\text{hygiene}}$$
with ensemble spread $\hat{\sigma}_t = \text{Std}_m(\hat{V}^{(m)}(s))$. During LORO calibration (`src/foresight/calibration.py`), $\delta_{\text{veto}} = 0.05621$ is tuned on global-median-centered OOF advantages `values - np.median(values)` (with $\sigma_{\text{fork}} = 0.01115$ at the $0.85$ quantile), whereas replay and live inference apply $\delta_{\text{veto}}$ to step-relative advantage $\Delta \hat{V}_t = \hat{V}_{\text{pre}}(s_t, a_t) - \hat{V}_{\text{post}}(s_{t-1})$:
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

Across 725 unseen repositories (`188,917` steps, `47` bare `.git` mirrors in `data/repo_mirrors/`, `50` cached AST call graphs in `data/ast_cache/`, `59,638` parsed edit steps, `11,653` total steps with non-zero `call_graph_fan_in` including `6,406` edit steps = `10.74%` of edits and `5,247` non-edit steps, `26,489` non-zero `ruff_new_errors` steps coinciding `100%` with `ast_parse_ok == 0`):
- **Trivial Logistic Regression Baselines:** `0.6566` LORO AUROC (`0.9693` PR-AUC) from 2 step/budget scalars (`step_frac`, `tokens_rem_frac`), `0.6601` from (`step_frac`, `diff_lines_total`), `0.6639` from (`step_frac`, `source_diff_lines`), and `0.6667` LORO AUROC (`0.9709` PR-AUC) from 3 scalars (`step_frac`, `source_diff_lines`, `test_diff_ratio`).
- **CPU 5-Model `HistGradientBoosting` (15 engineered scalars):** **`0.7022`** LORO composite AUROC (`0.7092` on `1 - p_pass` alone; `-0.0178` vs. the `0.72` Gate 0A target; `0.9738` PR-AUC, `+0.0277` over `0.9461` base rate; `+0.0355` vs. 3-feature logistic baseline, `0.0061 -> 0.0031` ECE under in-sample Platt scaling on OOF scores, `98.59%` veto precision, `8.66%` recall on failing steps, `2.17%` false-veto rate on wins at `14.98%` fork rate, $\delta_{\text{veto}}=0.05621, \sigma_{\text{fork}}=0.01115$). Masking `step_frac` and `tokens_rem_frac` to `0` drops this deployed ensemble to **`0.5735`** composite AUROC (`-0.1288`, `0.9580` PR-AUC, `98.54%` veto precision).
- **Data-Scaling Curve (`seed = 42`):** `350` issues → `0.6697` AUROC; `750` issues → `0.6836` AUROC; `1,500` issues → `0.7022` AUROC (`+0.0325` gain from 4.3× scale).
- **Pre-Fix Colab T4 GPU Neural & Semantic-Scalar Snapshot (Not Reproducible From This Repo):** In an earlier pre-fix Colab T4 snapshot (`artifacts/exp0a/neural_ensemble.json`, `artifacts/exp0a/semantic_scalars_ablation.json`), Colab extracted features without the `47` local bare `.git` mirrors and without `--use-ruff` (`3.08%` edit steps with non-zero fan-in vs. `11.41%` pre-fix / `10.74%` post-fix locally), yielding a matched 15-feature `HistGradientBoosting` baseline of `0.6941` LORO AUROC and `98.76%` veto precision, `0.6990` (`+0.0049`) / `99.04%` (`+0.28 pp`) with 3 `BAAI/bge-small-en-v1.5` cosine scalars, and `0.6808` (No Aux) / `0.6815` (With Aux, `+0.0007`) for the 5-model PyTorch Neural PRM (up from `0.6197` / `0.6084` at 350 issues). These Colab numbers are **not reproducible from this repository**: no raw OOF predictions or embeddings are checked in, `notebooks/train_colab.ipynb` Cell 5 computes 3 cosine scalars while leaving `16-dim` hashed vectors in `diff_emb`/`prev_stderr_emb`, and Cell 6 sets `epochs=15, batch_size=1024` (contradicting `neural_ensemble.json`'s `384-dim`, `epochs=20`, `batch_size=512`).

### 3.2 Equal Token Cap (40k) — Offline Rollout Replay (1,500 Held-Out Issues)
![4-Way Equal Token Cap Offline Replay](figures/fig2_matched_token_benchmark.png)
![Held-Out Case Study Tree Trajectory](figures/fig4_case_study_tree.png)

| Policy | Clean-Pass Rate (95% CI) | Raw Pass Rate | Regression Rate (95% CI) | Mean Tokens | Mean Steps\* | Vetoes / Forks / Backtracks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Strong Heuristic Baseline | `8.13%` `[6.80%, 9.53%]` | `8.47%` | `2.93%` `[2.13%, 3.80%]` | `10,259.4` | `30.10` | `3,235 / 0 / 186` |
| Best-of-N (40k cap) | `8.27%` `[6.93%, 9.67%]` | `9.13%` | `8.87%` `[7.47%, 10.27%]` | `30,901.8` | `87.63` | `0 / 0 / 0` |
| Depth-1 PRM ($M_{\text{pre}}$ only) | **`10.33%`** `[8.80%, 11.93%]` | `10.40%` | `5.07%` `[4.00%, 6.13%]` | `32,168.3` | `91.26` | `1,371 / 0 / 0` |
| **Foresight Tree Search (Full)** | **`10.13%`** `[8.67%, 11.73%]` | `10.53%` | **`5.20%`** `[4.13%, 6.40%]` | **`28,063.6`** | `45.56` | `1,684`\*\*` / 2,859 / 4,269` |

Paired bootstrap difference tests (`B = 2000`, `seed = 42`, `N = 1,500`):

| Comparison | Clean-Pass Δ (95% CI, `p`) | Regression Δ (95% CI, `p`) | Mean Tokens Δ (95% CI, `p`) |
| :--- | :---: | :---: | :---: |
| **Foresight Tree − Strong Heuristic** | **`+2.00 pp`** `[+0.87, +3.20]` (**`p = 0.002`**) | `+2.27 pp` `[+1.20, +3.40]` (`p < 0.0005`) | `+17,804.2` `[+17,394.8, +18,203.5]` (`p < 0.0005`) |
| **Foresight Tree − Best-of-N (40k cap)** | **`+1.87 pp`** `[+0.67, +3.07]` (**`p = 0.003`**) | **`-3.67 pp`** `[-5.13, -2.20]` (**`p < 0.0005`**) | **`-2,838.2`** `[-3,218.8, -2,465.4]` (**`p < 0.0005`**, `-9.2%`) |
| **Depth-1 PRM − Best-of-N (40k cap)** | **`+2.07 pp`** `[+0.87, +3.33]` (**`p = 0.001`**) | **`-3.80 pp`** `[-5.13, -2.40]` (**`p < 0.0005`**) | `+1,266.5` `[+916.9, +1,621.3]` (`p < 0.0005`, `+4.1%`) |
| **Foresight Tree − Depth-1 PRM** | `-0.20 pp` `[-1.20, +0.73]` (`p = 0.703`) | `+0.13 pp` `[-1.07, +1.33]` (`p = 0.895`) | **`-4,104.7`** `[-4,460.1, -3,745.1]` (**`p < 0.0005`**, `-12.8%`) |

\*`Mean Steps` sums executed steps across probed/aborted rollouts and excludes vetoed/forked steps, so **Mean Tokens** (`-9.2%` / `-2,838.2` tokens vs. Best-of-N (40k cap); `-12.8%` / `-4,104.7` tokens vs. Depth-1 PRM) is the primary efficiency metric.  
\*\*`total_vetoes = 1,684` includes unacted `s_idx == 0` gate signals (`ctrl.gate_proposed_action` increments `ctrl.total_vetoes` before `src/foresight/baselines.py` skips step-0 vetoes). Gate 0B evaluates policies by replaying pre-recorded multi-rollout trajectories offline; it is an offline proxy and does not capture how a live agent's subsequent steps would change after a veto or backtrack.

![Component and Representation Ablations](figures/fig3_ablations.png)

### 3.3 Feature-Group Ablation & Within-Issue Ranking (Diagnostic)
To measure which of the 15 Pre-Commit scalar features carry predictive signal, `scripts/run_ablations_and_targets.py` (saved in `artifacts/exp0a/ablations_and_targets.json`) runs a 10-fold LORO ablation on `data/step_features.parquet` (`188,917` steps, `725` repos, `10` LORO folds) using a 1-seed `HistGradientBoostingClassifier(max_depth=5, learning_rate=0.06, max_iter=150, min_samples_leaf=20, random_state=42)` trained to predict `y_unverified_failure` directly. Note that this 1-seed direct diagnostic (`0.7375` OOF AUROC) is distinct from the deployed multi-head `TabularPRMEnsemble`, which scores `1 - p_pass + 0.5 * p_reg` across 5 seeds and achieves `0.7022` LORO AUROC (Section 3.1). (Colab Cell 8's 5-seed ablation `artifacts/exp0a/feature_ablation.json` was not run and is not reproducible from this repo.)

| Variant (Dropped Feature Group) | OOF AUROC | Δ vs. Full 15 |
| :--- | :---: | :---: |
| **Full 15 features** (direct `y_unverified_failure`, 1-seed) | **`0.7375`** | `—` |
| Drop **Progress & Budget** (`step_frac`, `tokens_rem_frac`, `prog_score`, `thrash_ratio_prev`) | **`0.5622`** | **`-0.1753`** |
| Drop **Static Analysis & AST** (`ast_parse_ok`, `call_graph_fan_in`, `cyclomatic_delta`, `ruff_new_errors`) | **`0.7162`** | **`-0.0213`** |
| Drop **Prior Execution Telemetry** (`prev_exit_code`, `prev_test_pass_rate`, `prev_tests_ran`) | **`0.7372`** | **`-0.0003`** |
| Drop **Diff Size & Hygiene** (`source_diff_lines`, `test_diff_lines`, `unrelated_file_scatter`, `issue_symbol_cosine`) | **`0.7410`** | **`+0.0034`** |

**Within-Issue Step Ranking (`full_15` OOF predictions):** Across all `262` mixed-outcome issues (out of `1,500`) that contain both passing and failing trajectory steps, ranking steps within the same issue yields a **mean within-issue AUROC of `0.7168`** and a **median of `0.7178`** (IQR `[0.6251, 0.8075]`), with **`92.75%`** (`243 / 262`) exceeding `0.50` and **`55.34%`** (`145 / 262`) exceeding `0.70`. This confirms the feature signal separates better from worse candidate trajectories on the same bug rather than merely separating easy repositories from hard ones.

### 3.4 Target Audit & Replacement Check (Tasks B0–B2)
Because `187,736 / 188,917` (`99.37%`) steps satisfy `y_unverified_failure == (1 - y_pass)`, `177,555` (`93.99%`) belong to failed episodes, and `150,679` (`79.76%` of all steps; `84.30%` of positive labels) are labeled bad solely via episode outcome (`y_reg == 0` and `ast_parse_ok == 1`), we audited the deployed model under step/budget masking and tested leakage-checked step-local targets via `scripts/run_ablations_and_targets.py` ([BENCHMARKS.md](BENCHMARKS.md), `artifacts/exp0a/ablations_and_targets.json`):

| Target | Subset (`n` / Repos) | Positives (Base Rate) | Full HGB (AUROC / PR-AUC / Rec@90%) | Content-Only Drop-4 HGB (AUROC / PR-AUC / Rec@90%) | 3-Feat LogReg (AUROC / PR-AUC / Rec@90%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`y_unverified_failure`** (deployed 5-seed) | `188,917` / `725` | `178,736` (`94.61%`) | `0.7022` / `0.9738` / `1.0000` (trivial\*) | `0.5735` (Drop-2) / `0.9580` / `1.0000` (trivial\*) | `0.6667` / `0.9709` / `1.0000` (trivial\*) |
| **`y_reg`** (step test regression) | `188,917` / `725` | `1,577` (`0.83%`) | `0.9496` / `0.3016` / `0.00%` | `0.8643` / `0.1429` / `0.00%` | `0.7471` / `0.0171` / `0.00%` |
| **`y_hygiene_bad`** (`ast_parse_ok == 0` or `ruff > 0`) | `188,917` / `725` | `26,489` (`14.02%`) | `0.9706` / `0.8118` / `30.14%` | `0.9612` / `0.7387` / `10.91%` | `0.8107` / `0.3869` / `0.09%` |
| **`y_combined_step_bad`** (`y_reg == 1` or hygiene) | `188,917` / `725` | `28,057` (`14.85%`) | `0.9624` / `0.7942` / `28.10%` | `0.9485` / `0.7222` / `9.94%` | `0.7916` / `0.3808` / `0.09%` |
| **`y_step_pass_delta`** *(pre-fix; **not reproducible**)* | `3,587` / `271` | `1,201` (`33.48%`) | `0.8237` / `0.7237` / `21.65%` | `0.6870` / `0.4543` / `0.00%` | `0.6386` / `0.4182` / `0.00%` |

\*For `y_unverified_failure`, Recall@90% precision is trivially `1.0000` because the `94.61%` base rate already exceeds `90%`; at the calibrated veto cutoff, full veto precision is `98.59%` (`+3.98 pp` lift, `8.66%` recall) vs. `98.54%` (`+3.93 pp` lift) when `step_frac` and `tokens_rem_frac` are masked out.

**Replacement Decision (Keep `0.7022` Deployed Model):** None of the candidate targets triggered replacement under the B2 rule: `y_reg` hits `0.00%` recall@90% precision; `y_hygiene_bad` and `y_combined_step_bad` (`13` full / `9` Drop-4 cols after dropping leaky `ast_parse_ok`, `ruff_new_errors`) are `94.4%` static syntax/ruff signals already computed deterministically without ML; and `y_step_pass_delta` is **not reproducible from this repository** (label script absent; pre-fix snapshot covered only `1.9%` of steps and dropped to `0.00%` content-only recall@90%).

---

## 4. Error Analysis & Known Limitations
Full per-issue tables and `201` mixed-outcome repository AUROCs are in [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md).
1. **Cross-repo test-runner variance:** Repos with non-standard test runners do not match standard `N passed` regexes, leaving `prev_test_pass_rate = 0.0`.
2. **Dynamic/reflection calls:** Silent regressions or unverified failures can report `call_graph_fan_in = 0` when callers dispatch dynamically.
3. **Episode-inherited step labels:** `y_pass` (and `y_unverified_failure`) inherits the parent episode's final outcome (`187,736 / 188,917` steps, `99.37%`, satisfy `y_unverified_failure == (1 - y_pass)`; `177,555`, `93.99%`, belong to failed episodes; `150,679`, `79.76%` of all steps / `84.30%` of positives, are labeled bad solely via episode outcome). Consequently, `step_frac` + `tokens_rem_frac` logistic regression reaches `0.6566` AUROC (`0.9693` PR-AUC), 3-feature logistic regression reaches `0.6667` AUROC (`0.9709` PR-AUC), and masking `step_frac` and `tokens_rem_frac` drops the deployed 5-seed ensemble from `0.7022` to `0.5735` composite AUROC (`-0.1288`).
4. **Offline replay proxy & pending closed-loop run:** Live `SWE-bench_Lite` Docker evaluation is implemented in `scripts/run_closed_loop_eval.py` (with BM25/TF-IDF file retrieval and isolated per-repo Docker `pytest` setup). Docker and LLM API keys are not present in the local build environment, so no closed-loop numbers are reported yet (see [BENCHMARKS.md](BENCHMARKS.md) for the GitHub Codespaces and Docker Desktop runbook with `--max-cost-usd 5.0` and auto-resume).

---

## 5. Research Takeaways & Future Thesis Directions
- **Progress, budget, and static analysis drive the tabular signal:** Dropping Progress & Budget collapses the 1-seed direct diagnostic AUROC from `0.7375` to `0.5622` (`-0.1753`), and masking just `step_frac` and `tokens_rem_frac` in the deployed 5-seed `TabularPRMEnsemble` drops composite AUROC from `0.7022` to `0.5735` (`-0.1288`, `0.9738` → `0.9580` PR-AUC). Dropping Static Analysis & AST drops the 1-seed diagnostic to `0.7162` (`-0.0213`), while Prior Execution Telemetry (`-0.0003`) and Diff Size & Hygiene (`+0.0034`) add minimal marginal lift. Because trajectory step progress and budget depletion correlate strongly with eventual failure, a 2-feature step+budget logistic baseline reaches `0.6566` LORO AUROC and a 3-feature logistic baseline reaches `0.6667`, leaving `+0.0355` (`0.7022`) for the full 15-feature multi-head ensemble.
- **Episode-inherited labels cap step-level AUROC while candidate targets miss the replacement bar:** `79.76%` of all steps (`150,679 / 188,917`) carry `y_unverified_failure = 1` solely because their episode failed at the end, even when `y_reg == 0` and `ast_parse_ok == 1`. Penalizing sound intermediate edits in failing episodes creates irreducible label noise. In Task B1/B2, predicting `y_reg` (`n = 1,577`, `0.83%` base rate) reaches `0.9496` Full HGB AUROC (`0.8643` Drop-4 content-only; `0.7471` 3-feat LogReg) but only `0.3016` PR-AUC and `0.00%` recall@90% precision; `y_hygiene_bad` (`0.9706` / `0.8118` / `30.14%`) and `y_combined_step_bad` (`0.9624` / `0.7942` / `28.10%`) are `94.4%` deterministic static syntax/ruff signals already known without ML; and `y_step_pass_delta` is not reproducible from this repo. Thus, the deployed `0.7022` model was kept.
- **Within-issue ranking confirms real intra-bug discrimination:** Across the `262` mixed-outcome issues, the `full_15` diagnostic achieves a mean within-issue AUROC of `0.7168` (median `0.7178`, `92.75% > 0.50`, `55.34% > 0.70`). Even when controlling for issue and repository difficulty, the pre-commit features distinguish winning from failing trajectory steps on the same bug.
- **Budget-aware search turns modest step accuracy into real token savings:** Even with `0.7022` deployed step-level AUROC, high-precision selective vetoing (`98.59%` precision at `2.17%` false-veto rate), uncertainty-gated 2-worktree forking, and additive $V_{\text{retry}}$ backtracking avoid spending tokens down dead-end branches—cutting mean spend by `9.2%` (`-2,838.2` tokens) and regressions by `-3.67 pp` while lifting Clean-Pass Rate by `+1.87 pp` vs. Best-of-N under an equal 40k cap, and cutting mean spend by `12.8%` (`-4,104.7` tokens) vs. Depth-1 PRM at statistically tied pass/regression rates.
- **Next master's-level thesis directions:** Three concrete steps would address the current bottlenecks: (1) replacing episode-inherited labels with true per-step counterfactual or intermediate execution labels (e.g., running the repo test subset per edit checkpoint during offline curation), (2) running live multi-seed Docker closed-loop evaluations (`scripts/run_closed_loop_eval.py`) to verify how agent trajectories adapt after live vetoes and rollbacks rather than relying on static offline replay, and (3) extending compact semantic code-change representations beyond the 3 `bge-small` cosine scalars toward diff-aware AST/control-flow encoders or fine-tuned patch representations.
