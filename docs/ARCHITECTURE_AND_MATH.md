# Architecture & Mathematical Formulation

## 1. Leakage-Checked, Prefix-Invariant Pre-Commit vs. Post-Execution Split
To prevent lookahead leakage when evaluating a proposed edit $a_t$ prior to running tests, the feature schema (`src/foresight/schema.py`) enforces two disjoint model contracts:

- **Pre-Commit Process Reward Model ($M_{\text{pre}}$, 15 scalars + 2 embeddings):**
  - Prior state $s_t$ (`7` scalars + `1` embedding): `step_frac`, `tokens_rem_frac`, `prev_exit_code`, `prev_test_pass_rate`, `prev_tests_ran`, `prog_score`, `thrash_ratio_prev`, and `prev_stderr_emb`.
  - Static features of proposed edit $a_t$ (`8` scalars + `1` embedding): `source_diff_lines`, `test_diff_lines` (strictly separated so reproduction tests are never penalized), `ast_parse_ok`, `call_graph_fan_in`, `cyclomatic_delta`, `ruff_new_errors`, `unrelated_file_scatter`, `issue_symbol_cosine`, and `diff_emb`.
- **Post-Execution Evaluator ($M_{\text{post}}$, 19 scalars + 3 embeddings):**
  - All `PRE_COMMIT_COLS` plus execution telemetry: `post_exit_code`, `delta_tests_passed`, `delta_tests_failed`, `post_stderr_emb`, `traceback_repeat_sim`.

## 2. Multi-Head Process Reward Model (PRM) & Auxiliary Dynamics
Each ensemble member $m \in \{1, \dots, 5\}$ predicts reference-free outcome heads:
- $\hat{p}_{\text{pass}} \in [0, 1]$: hidden test survival probability,
- $\hat{p}_{\text{reg}} \in [0, 1]$: regression risk on previously passing tests,
- $\hat{q}_{\text{hygiene}} \in [0, 1]$: reference-free diff hygiene,
- $\hat{c}_{\text{rem}} \ge 0$: expected remaining token budget,
- **Auxiliary Next-Step Dynamics Head (training-only / ablated):** $(\Delta \text{tests\_pass}_{t+1}, \Delta \text{thrash}_{t+1})$. Note: `export_tabular_ensemble_json` defaults to `include_aux=False`, so the deployed `PurePythonPRMEnsemble` (`artifacts/prm_weights.json`) exports only the 4 primary heads (`pass`, `reg`, `hygiene`, `rem_tokens`) and returns `0.0` for `delta_tests_next` and `delta_thrash_next`.

Scalarized value:
$$\hat{V}(s) = \hat{p}_{\text{pass}} - w_{\text{reg}} \hat{p}_{\text{reg}} + w_q \hat{q}_{\text{hygiene}}$$

Epistemic uncertainty $\hat{\sigma}_t$ is the standard deviation of $\hat{V}^{(m)}(s)$ across the 5 ensemble members.

## 3. Step-Relative Pre-Commit 3-Way Gate
Given step-relative advantage $\Delta \hat{V}_t = \hat{V}_{\text{pre}}(s_t, a_t) - \hat{V}_{\text{post}}(s_{t-1})$:
1. **Veto / Re-propose:** $\Delta \hat{V}_t \le -\delta_{\text{veto}}$ AND $\hat{\sigma}_t \le \sigma_{\text{fork}}$.
2. **Fork 2 Isolated Git Worktrees (Blind Spot):** $\hat{\sigma}_t > \sigma_{\text{fork}}$ AND $B_{\text{rem}} \ge 2 c_{\text{fork}}$.
3. **Commit:** otherwise (`0` extra tokens).

## 4. Additive Budget-Aware Backtracking ($V_{\text{retry}}$)
Forward progress score $\text{prog}(s_k) \in [0, 3]$ (`+1` localized file, `+1` valid repro test, `+1` best test-pass improvement) removes do-nothing $s_0$ bias.

$$V_{\text{retry}}(s_k \mid B_{\text{rem}}) = \begin{cases} -\infty & \text{if } B_{\text{rem}} < \hat{c}_{\text{rem}}(s_k) + c_{\text{ov}} \text{ or } n_{\text{fail}}(s_k) \ge N_{\max} \\ \hat{V}(s_k) - \gamma \cdot n_{\text{fail}}(s_k) - \lambda_{\text{bt}} c_{\text{ov}} - \beta_{\text{prog}} \max(0, \text{prog}(s_t) - \text{prog}(s_k)) & \text{otherwise} \end{cases}$$

Backtrack to $k^* = \arg\max_{k < t} V_{\text{retry}}(s_k \mid B_{\text{rem}})$ **iff** $V_{\text{retry}}(s_{k^*}) > \hat{V}_{\text{post}}(s_t) + \delta_{\text{hyst}}$.

## 5. Leave-One-Repo-Out (LORO) Selective Calibration
All thresholds $(\delta_{\text{veto}}, \sigma_{\text{fork}})$ are tuned strictly on Leave-One-Repo-Out validation folds (`GroupKFold` by `repo`) to maximize veto precision subject to worktree fork rate $\le 15\%$. Specifically, `src/foresight/calibration.py:run_loro_calibration` sets $\sigma_{\text{fork}}$ at the $1 - 0.15 = 0.85$ quantile of out-of-fold $\hat{\sigma}_t$ and tunes $\delta_{\text{veto}}$ on global-median-centered advantages `values - np.median(values)` over OOF $M_{\text{pre}}$ predictions (whereas offline replay and live inference in `baselines.py` / `tree_search.py` apply $\delta_{\text{veto}}$ to step-relative advantages $\hat{V}_{\text{pre}}(s_t, a_t) - \hat{V}_{\text{post}}(s_{t-1})$).
