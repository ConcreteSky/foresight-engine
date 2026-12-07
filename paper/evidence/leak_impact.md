# Same-Step Leakage Verification and Impact Measurement (L1–L4)

- **Script:** `paper/evidence/leak_impact.py`
- **Raw results:** `paper/evidence/leak_impact.json`
- **Execution:** Single-threaded CPU (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `CUDA_VISIBLE_DEVICES=""`), 10-fold repo-disjoint LORO (`build_loro_folds(..., max_folds=10)`, `seed=42`), 4-way Exp0B offline replay (`token_budget=40000.0`), paired bootstrap CIs (`B=2000, seed=42`). Total runtime: `3,579.11 s`.
- **Artifact cross-check:** `as_is` 5-member replay matches `artifacts/bootstrap_ci.json` bit-for-bit (`policies_exact_match: true`, `paired_deltas_exact_match: true`; `leak_impact.json:artifact_cross_check`). Using `use_aux_dynamics=False` in `TabularPRMEnsemble` skips the two unused auxiliary heads (`delta_tests`, `delta_thrash`) while keeping `p_pass`, `p_reg`, `q_hygiene`, `c_rem`, `value`, and `sigma` bit-for-bit identical (`src/foresight/model.py:172-186`).

---

## 1. Line-by-Line Verification of L1–L4 and Affected Row Counts

Dataset alignment: `data/step_features.parquet` contains `188,917` step rows across `8,570` trajectories and `725` repos; `data/foresight.duckdb` contains `8,570` trajectories and `188,917` steps with `188,917 / 188,917` exact `(rollout_id, step_idx)` matches (`leak_impact.json:row_counts`).

| Leak ID | Code Location | Mechanism | Rows Affected (of 188,917) | Share |
| --- | --- | --- | ---: | ---: |
| **L1 (`prog_score`)** | `scripts/extract_features.py:501-514` | Line 501 calls `_parse_obs_telemetry(action, obs)` on current step $t$'s post-execution `obs`, updates `best_pass_rate` (line 508), and passes `best_test_pass_improved=improved or best_pass_rate > 0.0` into `compute_progress_score` (line 513) before constructing the pre-commit record. Clean version uses strictly prior `best_pass_rate_before > 0.0` (steps `0..t-1`). | `503` (same-step flip under current parser); `3,352` vs. stored parquet | `0.27%` / `1.77%` |
| **L2 (`ast_parse_ok`, `ruff_new_errors`, `call_graph_fan_in`)** | `scripts/extract_features.py:474-482, 526` | On non-edit steps (`not mod_snippets`), line 474 checks `if "SyntaxError" in obs:` on current step $t$'s `obs` and sets `ast_parse_ok=0`, `syntax_error_count=1` (so `ruff_new_errors=1`), and `call_graph_fan_in=graph.last_valid_fan_in`. Clean version always takes the non-edit `else` branch (`ast_parse_ok=1`, `ruff_new_errors=0`, base-graph fan-in). | `1,084` (`ast_parse_ok`: 1,084; `ruff_new_errors`: 1,084; `call_graph_fan_in`: 21) | `0.57%` |
| **L3 (`tokens_rem_frac`)** | `scripts/extract_features.py:403-411, 444, 518-519`; `src/foresight/features.py:42-43` | `cum_tokens += step_tok` adds current step $t$'s `estimate_step_tokens(...)` — which includes `len(observation)` (`0` rows have logged `tokens`) — before computing `tokens_rem_frac = max(0.0, 1.0 - cum_tokens / 40000.0)`. Clean version uses strictly prior `cum_tokens_before` through step `t-1`: `round(max(0.0, min(1.0, 1.0 - cum_tokens_before / 40000.0)), 4)`. | `188,917` (mean abs diff `0.008986`, max `0.0176`) | `100.00%` |
| **L4 (last-step `model_patch`)** | `scripts/extract_features.py:451-458` | On `s_idx == total_steps - 1` when `model_patch` is non-empty, lines 452-454 overwrite `step_diff` and `mod_snippets` with the final `model_patch` instead of `_extract_step_python_edits(action, ...)`. Clean version uses only the step's actual action diff. | `7,512` last steps (`6,270` had no action diff; `1,242` had an action diff); `7,493` changed at least one scalar column | `3.98%` |

Notes on row counts:
- **L1 note:** Recomputing `prog_score` with the current `_parse_obs_telemetry` produces `503` rows where step $t$'s `obs` flips `best_test_pass_improved` from `False` to `True`. Relative to `data/step_features.parquet`, `3,352` rows differ (`leak_impact.json:row_counts.l1_prog_score_changed`) because `3,115` rows in the stored parquet reflect an earlier parser commit before `_parse_obs_telemetry` was tightened.
- **L2 target note:** Only `29` of the `1,084` L2 rows have `resolved=True` and `y_reg=0` (`leak_impact.json:row_counts.l2_nonedit_syntaxerror_obs_resolved_noreg`). All ground-truth target columns (`y_pass`, `y_reg`, `y_hygiene`, `y_rem_tokens`, `y_unverified_failure`) are held fixed across all variants so LORO AUROC and replay outcomes are evaluated on the exact same labels.
- **L4 per-column changes** (`leak_impact.json:row_counts.l4_per_column_changed`): `issue_symbol_cosine` (`7,471`), `source_diff_lines` (`7,335`), `ruff_new_errors` (`5,847`), `ast_parse_ok` (`5,689`), `thrash_ratio_prev` (`5,111`), `unrelated_file_scatter` (`1,826`), `cyclomatic_delta` (`1,319`), `call_graph_fan_in` (`1,236`), `test_diff_lines` (`1,040`), `prog_score` (`652`).

---

## 2. Table 1 — 10-Fold Repo-Disjoint LORO Results

### Table 1a: Deployed 5-Member `TabularPRMEnsemble` (`As-Is` vs. `All-Clean`)

Source: `paper/evidence/leak_impact.json` (`loro_5member_full`).

| Variant | Mode | AUROC (`1-p_pass+0.5*p_reg`) | $\Delta$ AUROC vs. As-Is | AUROC (`1-p_pass`) | PR-AUC | Veto Prec. | Veto Recall | False Veto Rate | Fork Rate | ECE (before) | `delta_veto` | `sigma_fork` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| (a) As-Is | `M_pre` | `0.6970` | `0.0000` | `0.6998` | `0.9760` | `0.9895` | `0.0881` | `0.0179` | `0.1499` | `0.0102` | `0.05048` | `0.01154` |
| (c) All-Clean | `M_pre` | `0.7089` | `+0.0118` | `0.7105` | `0.9772` | `0.9899` | `0.0877` | `0.0170` | `0.1499` | `0.0103` | `0.05135` | `0.01096` |
| (a) As-Is | `M_post` | `0.7004` | `0.0000` | `0.6984` | `0.9775` | `0.9902` | `0.1011` | `0.0192` | `0.1500` | `0.0102` | `0.05142` | `0.01073` |
| (c) All-Clean | `M_post` | `0.7113` | `+0.0109` | `0.7092` | `0.9787` | `0.9900` | `0.1012` | `0.0196` | `0.1498` | `0.0103` | `0.05214` | `0.01013` |

Exact 6-decimal `M_pre` AUROC: `As-Is = 0.697014`, `All-Clean = 0.708857`, so $\Delta\text{AUROC}_{\text{drop}} = \text{AUROC}_{\text{as-is}} - \text{AUROC}_{\text{clean}} = -0.011843$ (cleaning **increased** AUROC by `+0.011843`).

### Table 1b: Single-Leak Attribution (1-Member `TabularPRMEnsemble`, `M_pre`, 10-Fold LORO)

Source: `paper/evidence/leak_impact.json` (`loro_1member_ablation`). With `n_ensemble=1`, epistemic std $\sigma = 0$, so `sigma_fork` defaults to `0.05` and `fork_rate = 0.0000`.

| Variant | AUROC (`1-p_pass+0.5*p_reg`) | $\Delta$ AUROC vs. As-Is | AUROC (`1-p_pass`) | PR-AUC | Veto Prec. | Veto Recall | False Veto Rate | ECE (before) | `delta_veto` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| (a) As-Is | `0.6957` | `0.0000` | `0.6983` | `0.9759` | `0.9874` | `0.1039` | `0.0253` | `0.0103` | `0.05048` |
| (b1) Clean L1 only (`prog_score`) | `0.6960` | `+0.0003` | `0.6984` | `0.9761` | `0.9863` | `0.1038` | `0.0275` | `0.0103` | `0.05005` |
| (b2) Clean L2 only (non-edit `SyntaxError`) | `0.6952` | `-0.0006` | `0.6978` | `0.9758` | `0.9870` | `0.1040` | `0.0262` | `0.0103` | `0.05024` |
| (b3) Clean L3 only (`tokens_rem_frac`) | `0.6959` | `+0.0002` | `0.6982` | `0.9762` | `0.9864` | `0.2595` | `0.0684` | `0.0103` | `0.03578` |
| (b4) Clean L4 only (last-step `model_patch`) | `0.7077` | `+0.0119` | `0.7094` | `0.9773` | `0.9875` | `0.2599` | `0.0628` | `0.0103` | `0.03696` |
| (c) All-Clean (L1+L2+L3+L4) | `0.7078` | `+0.0120` | `0.7089` | `0.9774` | `0.9873` | `0.2597` | `0.0639` | `0.0103` | `0.03673` |

**Attribution takeaway:** L1 (`+0.0003`), L2 (`-0.0006`), and L3 (`+0.0002`) have negligible impact on AUROC. Nearly 100% of the `+0.0118`–`+0.0120` AUROC gain comes from **removing L4** (`model_patch` overwrite on the last step), which had injected noisy final-patch diffs (and `5,689` spurious `ast_parse_ok=0` flags) onto terminal steps where `6,270 / 7,512` actions contained no code edit.

---

## 3. Table 2 — 4-Way Offline Replay Comparison (`As-Is` vs. `All-Clean`)

Source: `paper/evidence/leak_impact.json` (`replay_4way`, `num_issues=1500`, `token_budget=40000.0`, `B=2000, seed=42`).

### Table 2a: Per-Policy Summary Metrics

| Policy | Variant | Clean Pass | Raw Pass | Regression | Mean Tokens | Mean Steps | Vetoes | Forks | Backtracks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Strong Heuristic | As-Is | `7.53%` | `8.00%` | `3.07%` | `14,263.2` | `41.52` | `5,517` | `0` | `161` |
| Strong Heuristic | All-Clean | `8.27%` | `8.47%` | `1.87%` | `10,304.0` | `30.21` | `3,269` | `0` | `112` |
| Matched-Token Best-of-N | As-Is | `8.27%` | `8.80%` | `6.80%` | `30,901.8` | `87.63` | `0` | `0` | `0` |
| Matched-Token Best-of-N | All-Clean | `8.27%` | `8.80%` | `6.80%` | `30,901.8` | `87.63` | `0` | `0` | `0` |
| Depth-1 PRM | As-Is | `10.13%` | `10.60%` | `4.20%` | `29,456.9` | `83.37` | `2,641` | `0` | `0` |
| Depth-1 PRM | All-Clean | `10.93%` | `11.20%` | `3.67%` | `31,675.0` | `89.98` | `1,714` | `0` | `0` |
| Foresight Tree Search | As-Is | `10.33%` | `10.80%` | `4.27%` | `26,710.7` | `42.56` | `2,563` | `2,873` | `3,731` |
| Foresight Tree Search | All-Clean | `9.67%` | `9.93%` | `3.53%` | `27,850.1` | `45.50` | `1,909` | `2,875` | `3,986` |

### Table 2b: Paired Bootstrap Deltas and Two-Sided $p$-Values (`B=2000, seed=42`)

| Comparison | Metric | As-Is $\Delta$ (`95% CI`) | As-Is $p$ | All-Clean $\Delta$ (`95% CI`) | All-Clean $p$ | Flipped? |
| --- | --- | --- | ---: | --- | ---: | --- |
| Tree Search − Strong Heuristic | Clean Pass | `+0.0280` (`[0.0160, 0.0400]`) | `0.000` | `+0.0140` (`[0.0020, 0.0260]`) | `0.028` | No |
| Tree Search − Strong Heuristic | Regression | `+0.0120` (`[0.0013, 0.0233]`) | `0.029` | `+0.0167` (`[0.0080, 0.0260]`) | `0.000` | No |
| Tree Search − Strong Heuristic | Mean Tokens | `+12,447.5` (`[11984.9, 12902.9]`) | `0.000` | `+17,546.1` (`[17161.0, 17945.6]`) | `0.000` | No |
| Tree Search − Strong Heuristic | Mean Steps | `+1.04` (`[-0.19, 2.32]`) | `0.105` | `+15.29` (`[14.20, 16.41]`) | `0.000` | **YES** (n.s. -> sig.) |
| Tree Search − Best-of-N | Clean Pass | `+0.0207` (`[0.0093, 0.0327]`) | `0.000` | `+0.0140` (`[0.0033, 0.0253]`) | `0.019` | No |
| Tree Search − Best-of-N | Regression | `-0.0253` (`[-0.0387, -0.0127]`) | `0.000` | `-0.0327` (`[-0.0460, -0.0200]`) | `0.000` | No |
| Tree Search − Best-of-N | Mean Tokens | `-4,191.1` (`[-4587.0, -3804.4]`) | `0.000` | `-3,051.7` (`[-3422.9, -2667.2]`) | `0.000` | No |
| Tree Search − Best-of-N | Mean Steps | `-45.07` (`[-46.22, -43.95]`) | `0.000` | `-42.14` (`[-43.18, -41.06]`) | `0.000` | No |
| Depth-1 PRM − Best-of-N | Clean Pass | `+0.0187` (`[0.0073, 0.0307]`) | `0.001` | `+0.0267` (`[0.0160, 0.0393]`) | `0.000` | No |
| Depth-1 PRM − Best-of-N | Regression | `-0.0260` (`[-0.0380, -0.0133]`) | `0.000` | `-0.0313` (`[-0.0447, -0.0180]`) | `0.000` | No |
| Depth-1 PRM − Best-of-N | Mean Tokens | `-1,444.9` (`[-1903.9, -970.1]`) | `0.000` | `+773.2` (`[413.7, 1136.0]`) | `0.000` | **YES** (sign flip) |
| Depth-1 PRM − Best-of-N | Mean Steps | `-4.26` (`[-5.54, -2.98]`) | `0.000` | `+2.35` (`[1.36, 3.33]`) | `0.000` | **YES** (sign flip) |
| Tree Search − Depth-1 PRM | Clean Pass | `+0.0020` (`[-0.0067, 0.0100]`) | `0.684` | `-0.0127` (`[-0.0227, -0.0033]`) | `0.007` | **YES** (n.s. -> sig. negative) |
| Tree Search − Depth-1 PRM | Regression | `+0.0007` (`[-0.0087, 0.0093]`) | `0.976` | `-0.0013` (`[-0.0107, 0.0080]`) | `0.823` | No |
| Tree Search − Depth-1 PRM | Mean Tokens | `-2,746.2` (`[-3159.5, -2333.5]`) | `0.000` | `-3,824.9` (`[-4196.2, -3439.1]`) | `0.000` | No |
| Tree Search − Depth-1 PRM | Mean Steps | `-40.81` (`[-42.02, -39.70]`) | `0.000` | `-44.48` (`[-45.55, -43.35]`) | `0.000` | No |

---

## 4. Check Against Neon's Fixed Decision Rule

1. **Is $\Delta\text{AUROC} = \text{AUROC}_{\text{as-is}} - \text{AUROC}_{\text{clean}} \le 0.01$?**
   - **YES:** `0.697014 - 0.708857 = -0.011843 <= 0.01` (`leak_impact.json:decision_rule`). Cleaning L1–L4 did not inflate AUROC; it *increased* 5-member `M_pre` LORO AUROC by `+0.0118` (driven by removing L4 last-step `model_patch` corruption).
2. **Do all replay significance conclusions remain unchanged?**
   - **NO (`any_replay_significance_flipped: true`):** 4 of 16 paired bootstrap comparisons flipped significance or sign:
     - `foresight_tree_search - depth1_prm` (`clean_pass`): flipped from `+0.20 pp` (`p = 0.684`, n.s.) to **`-1.27 pp`** (`95% CI [-2.27, -0.33] pp`, `p = 0.007`) — Depth-1 PRM (`10.93%`) now significantly outperforms Foresight Tree Search (`9.67%`) on clean pass rate, while Tree Search still reduces tokens (`-3,824.9`) and steps (`-44.48`, both `p = 0.000`).
     - `depth1_prm - matched_token_best_of_n` (`mean_tokens` and `mean_steps`): flipped sign from `-1,444.9` tokens / `-4.26` steps to `+773.2` tokens / `+2.35` steps (both `p = 0.000`).
     - `foresight_tree_search - strong_heuristic` (`mean_steps`): flipped from `+1.04` steps (`p = 0.105`, n.s.) to `+15.29` steps (`p = 0.000`).
     - Note: Headline clean-pass and regression advantages of both PRM policies over unsteered Best-of-N and Strong Heuristic keep the same sign and statistical significance (`p < 0.03`).
