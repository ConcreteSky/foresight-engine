# Benchmarks & Evaluation Report (v3.0 — 1,500 Issues · Leak-Free)

All metrics below come from real streamed trajectories (`nebius/SWE-agent-trajectories`: **8,570 trajectories**, **1,500 issues**, **725 distinct Python repositories**, **188,917 step records**) evaluated under strict repo-disjoint 10-fold Leave-Repos-Out (`GroupKFold` by `repo`) cross-validation on `local_cpu` with natural prevalence (`9.66%` base rollout pass rate). Zero synthetic, smoothed, or placeholder numbers are used.

---

## 1. Gate 0A — Prefix-Invariant Zero-Leakage & Cross-Repo LORO Calibration

| Check / Metric | v2.0 (350 issues · 250 repos) | **v3.0 (1,500 issues · 725 repos)** | Status |
| :--- | :---: | :---: | :---: |
| Prefix-invariance & zero-leakage suite (`pytest`) | 40/40 | **40 / 40 passed** | **PASS** |
| Parsed edit steps / non-zero `call_graph_fan_in` | `14,586` / `2,147` | **`65,863`** / **`12,688`** (`11.41%` of edits) | **PASS** |
| Real non-zero `ruff_new_errors` steps (`--use-ruff`) | `7,299` | **`32,868`** | **PASS** |
| **CPU Tabular 5-Model LORO Cross-Repo AUROC** | `0.6939` | **`0.6970`** | **VERIFIED** |
| **Base Failure Rate** | `94.18%` | **`95.03%`** | **REPORTED** |
| **Calibrated Veto Precision** | `98.69%` | **`98.95%`** | **PASS** |
| **Veto Recall on Failing Steps** | `19.91%` | **`8.81%`** | **REPORTED** |
| **False-Veto Rate on Passing/Resolved Steps** | `4.26%` | **`1.79%`** | **PASS** |
| **Calibrated Worktree Fork Rate** | `14.99%` ($\delta=0.0455, \sigma=0.0222$) | **`14.99%`** ($\delta=0.0505, \sigma=0.0115$) | **PASS** |
| **ECE (Before → After Platt Scaling)** | `0.0131 → 0.0064` | **`0.0102 → 0.0040`** | **PASS** |
| 5-Model PyTorch + 384-d `bge-small` (`cloud_gpu`, T4) | `0.6197` (No Aux) / `0.6084` (With Aux) | _Scaled 3-scalar notebook ready in `notebooks/train_colab.ipynb`_ | **RECORDED** |

### Data-Scaling Curve (10-Fold LORO, CPU Tabular PRM, `seed = 42`)
Saved in [artifacts/exp0a/scaling_curve.json](../artifacts/exp0a/scaling_curve.json) and plotted in `docs/figures/fig5_data_scaling.png`:

| Scale (Issues) | Trajectories | Resolved Trajectories | Step Records | Repos | LORO AUROC | Veto Precision | Raw ECE |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `350` | `1,994` | `205` | `43,581` | `236` | `0.6619` | `97.61%` | `0.0106` |
| `750` | `4,293` | `449` | `93,303` | `443` | `0.6760` | `98.34%` | `0.0107` |
| **`1,500`** | **`8,570`** | **`828`** | **`188,917`** | **`725`** | **`0.6970`** | **`98.95%`** | **`0.0102`** |

---

## 2. Gate 0B — Equal Token Cap (40k) — Offline Rollout Replay (1,500 Held-Out Issues, Real Step Tokens)

Evaluated on all **1,500 held-out issues** across **725 unseen repositories** using out-of-fold LORO predictions and **real per-step token counts** (`step_tokens` from logged text lengths) under an equal **40,000-token cap**. 95% confidence intervals and paired difference tests are computed via `B = 2000` paired bootstrap resamples over `instance_id` (`scripts/bootstrap_ci.py`, `seed = 42`, saved in [artifacts/bootstrap_ci.json](../artifacts/bootstrap_ci.json)):

| Policy | Clean-Pass Rate (95% CI) | Raw Pass Rate (95% CI) | Regression Rate (95% CI) | Mean Tokens | Mean Steps (95% CI) | Vetoes | Forks | Backtracks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Strong Heuristic Baseline** | `7.53%` `[6.27%, 8.87%]` | `8.00%` `[6.67%, 9.40%]` | `3.07%` `[2.20%, 4.00%]` | `14,263` | `41.52` `[40.29, 42.65]` | `5,517` | `0` | `161` |
| **Matched-Token Best-of-N** | `8.27%` `[7.00%, 9.67%]` | `8.80%` `[7.47%, 10.27%]` | `6.80%` `[5.53%, 8.07%]` | `30,902` | `87.63` `[86.53, 88.73]` | `0` | `0` | `0` |
| **Depth-1 PRM** ($M_{\text{pre}}$ only) | `10.13%` `[8.67%, 11.67%]` | `10.60%` `[9.13%, 12.20%]` | `4.20%` `[3.27%, 5.20%]` | `29,457` | `83.37` `[81.78, 84.93]` | `2,641` | `0` | `0` |
| **Foresight Tree Search (Full)** | **`10.33%`** `[8.87%, 11.80%]` | `10.80%` `[9.33%, 12.33%]` | **`4.27%`** `[3.27%, 5.33%]` | `26,711` | **`42.56`** `[41.63, 43.48]` | `2,563` | `2,873` | `3,731` |

### Paired Bootstrap Δ Significance Tests (`B = 2000`, `seed = 42`, `N = 1,500`)
| Comparison | Clean-Pass Δ (95% CI, `p`) | Regression Δ (95% CI, `p`) | Mean Steps Δ (95% CI, `p`) |
| :--- | :---: | :---: | :---: |
| **Foresight Tree − Best-of-N** | **`+2.07 pp`** `[+0.93, +3.27]` (**`p < 0.001`**) | **`-2.53 pp`** `[-3.87, -1.27]` (**`p < 0.001`**) | **`-45.07`** `[-46.22, -43.95]` (**`p < 0.001`**) |
| **Depth-1 PRM − Best-of-N** | **`+1.87 pp`** `[+0.73, +3.07]` (**`p = 0.001`**) | **`-2.60 pp`** `[-3.80, -1.33]` (**`p < 0.001`**) | **`-4.26`** `[-5.54, -2.98]` (**`p < 0.001`**) |
| **Foresight Tree − Depth-1 PRM** | `+0.20 pp` `[-0.67, +1.00]` (`p = 0.684`) | `+0.07 pp` `[-0.87, +0.93]` (`p = 0.976`) | **`-40.81`** `[-42.02, -39.70]` (**`p < 0.001`**) |

Note: Gate 0B evaluates policies by replaying pre-recorded multi-rollout trajectories offline; it is an offline proxy and does not capture how a live agent's subsequent steps would change after a veto or backtrack.

### Key Takeaways (v3.0)
- **Statistically significant offline gains over Best-of-N (`N = 1,500`):** Scaling from 350 to 1,500 issues narrows 95% CIs enough to confirm statistically significant Clean-Pass (`+2.07 pp`, `p < 0.001`) and regression (`-2.53 pp`, `p < 0.001`) gains for Foresight Tree Search over Matched-Token Best-of-N.
- **Half the steps of Depth-1 PRM measured under offline replay:** Foresight Tree Search matches Depth-1 PRM on Clean-Pass (`+0.20 pp`, `p = 0.684`) and regression rate (`+0.07 pp`, `p = 0.976`) while executing **`40.81` fewer mean steps** (`42.56` vs. `83.37`, `p < 0.001`, measured under offline replay) and spending `2,746` fewer mean tokens.
- **Monotonic data scaling:** LORO AUROC climbs steadily from `0.6619` (350 issues) → `0.6760` (750 issues) → `0.6970` (1,500 issues), and post-Platt ECE improves to `0.0040`.
- **Live Closed-Loop Pilot:** `scripts/run_closed_loop_eval.py` (with BM25/TF-IDF file retrieval and isolated per-repo Docker `pytest` setup) is ready to run on any host with Docker Desktop / GitHub Codespaces and an LLM API key.
