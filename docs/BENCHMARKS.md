# Benchmarks & Evaluation Report (v2.0 Leak-Free)

All metrics below come strictly from real streamed trajectories (`nebius/SWE-agent-trajectories`: **2,027 trajectories**, **350 issues**, **250 distinct Python repositories**, **43,943 step records**) evaluated under strict repo-disjoint 10-fold Leave-Repos-Out (`GroupKFold` by `repo`) cross-validation on `local_cpu`. Zero synthetic, smoothed, or placeholder numbers are used.

---

## 1. Gate 0A — Zero-Leakage Prefix Invariance & Cross-Repo LORO Calibration

In v2.0, we eliminated future trajectory-length leakage (`step_frac` now divides by fixed `MAX_STEP_BUDGET = 30`, `tokens_rem_frac` uses causal cumulative step tokens / `MAX_TOKEN_BUDGET = 40,000`, enforced by `test_prefix_invariance_no_future_length_leakage`), replaced circular `y_hygiene` with non-circular episode-level quality targets, mirrored the top 20 repositories with blobless bare clones, parsed intermediate SWE-agent edits (`edit`, `str_replace_editor`, heredocs), and enabled real `--use-ruff`.

| Check / Metric | v1.1 (had length confound) | **v2.0 (Strictly Leak-Free)** | Status |
| :--- | :---: | :---: | :---: |
| Prefix-invariance & zero-leakage suite (`pytest`) | 30/30 | **40 / 40 passed** | **PASS** |
| Parsed edit steps / non-zero `call_graph_fan_in` | — / `208` | **`14,586`** / **`2,147`** (**10.3×**) | **PASS** |
| Real non-zero `ruff_new_errors` steps (`--use-ruff`) | syntax only | **`7,299`** | **PASS** |
| **CPU Tabular 5-Model LORO Cross-Repo AUROC** | `0.7378` | **`0.6939`** *(causal, zero leak)* | **HONEST BASELINE** |
| **Base Failure Rate** | `94.14%` | **`94.18%`** | **REPORTED** |
| **Calibrated Veto Precision** | `100.0%` | **`98.69%`** | **PASS** |
| **Veto Recall on Failing Steps** | `9.59%` | **`19.91%`** (**+10.32 pp**) | **PASS** |
| **False-Veto Rate on Passing/Resolved Steps** | `0.00%` | **`4.26%`** | **REPORTED** |
| **Calibrated Worktree Fork Rate** | `14.99%` | **`14.99%`** ($\delta=0.0455, \sigma=0.0222$) | **PASS** |
| **ECE (Before → After Platt Calibration)** | `0.0259 → 0.0095` | **`0.0131 → 0.0064`** | **PASS** |
| 5-Model PyTorch + Full 384-d `bge-small` (`cloud_gpu`, T4) | _Pending_ | **`0.6197` (No Aux) / `0.6084` (With Aux)** | **COMPLETED ON COLAB T4** |

### Per-Fold Cross-Repo AUROC Breakdown (250 Repos, v2.0 Leak-Free)
| Repo-Disjoint Fold | Held-Out AUROC |
| :--- | :---: |
| `fold_1 (3 repos)` | **`0.7593`** |
| `fold_2 (25 repos)` | **`0.7759`** |
| `fold_3 (26 repos)` | `0.6386` |
| `fold_4 (27 repos)` | `0.7040` |
| `fold_5 (28 repos)` | `0.6810` |
| `fold_6 (28 repos)` | **`0.7395`** |
| `fold_7 (28 repos)` | **`0.7685`** |
| `fold_8 (28 repos)` | `0.6831` |
| `fold_9 (29 repos)` | `0.6739` |
| `fold_10 (28 repos)` | `0.6754` |
| **Overall Out-of-Fold AUROC** | **`0.6939`** |

---

## 2. Gate 0B — Equal Token Cap (40k) — Offline Rollout Replay (350 Held-Out Issues, Real Step Tokens)

Evaluated on all **350 held-out issues** across **250 unseen repositories** using out-of-fold LORO predictions and **real per-step token counts** (`step_tokens` from logged text lengths, no flat `1400.0` constant) under an equal **40,000-token cap**. 95% confidence intervals are computed via `B = 2000` paired bootstrap resamples over `instance_id` (`scripts/bootstrap_ci.py`, `seed = 42`):

| Policy | Clean-Pass Rate (95% CI) | Raw Pass Rate (95% CI) | Regression Rate (95% CI) | Mean Tokens | Mean Steps | Vetoes | Forks | Backtracks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Strong Heuristic Baseline** | `11.43%` `[8.29%, 14.57%]` | `12.29%` `[8.86%, 15.71%]` | `4.29%` `[2.29%, 6.57%]` | `14,674` | `43.13` | `1,308` | `0` | `48` |
| **Matched-Token Best-of-N** | `11.43%` `[8.29%, 14.57%]` | `12.00%` `[8.57%, 15.43%]` | `7.14%` `[4.57%, 10.00%]` | `30,674` | `88.82` | `0` | `0` | `0` |
| **Depth-1 PRM** ($M_{\text{pre}}$ only) | **`14.57%`** `[10.86%, 18.29%]` | `14.86%` `[11.14%, 18.57%]` | `4.29%` `[2.29%, 6.29%]` | `22,444` | `65.16` | `1,186` | `0` | `0` |
| **Foresight Tree Search (Full)** | **`14.00%`** `[10.57%, 17.43%]` | `14.00%` `[10.57%, 17.43%]` | **`3.71%`** `[1.71%, 5.71%]` | `22,777` | **`32.87`** | `880` | `656` | `810` |

Note: Gate 0B evaluates policies by replaying pre-recorded multi-rollout trajectories offline; it is an offline proxy and does not capture how a live agent's subsequent steps would change after a veto or backtrack.

### Key Takeaways (v2.0)
- **Sample-size honesty:** On 350 issues, small percentage differences between policies can fall within sampling noise; overlapping 95% CIs are shown above alongside point estimates.
- **Step and regression reductions measured under offline replay:** Full Foresight Tree Search records the lowest regression rate (`3.71%` vs. `7.14%` Best-of-N) and fewest steps (`32.87` vs. `88.82` Best-of-N, `65.16` Depth-1 PRM) measured under offline replay, spending `22,777` mean tokens vs. `30,674` for Best-of-N.
- **Colab T4 GPU Neural Ablation:** On the same 43,943 leak-free steps across 250 unseen repos, the 5-model PyTorch MLP on 384-dim `BAAI/bge-small-en-v1.5` embeddings scored `0.6197` (No Aux) and `0.6084` (With Aux), underperforming the 15-feature `HistGradientBoosting` ensemble (`0.6939` local / `0.6936` Colab).
- **Live Closed-Loop Pilot:** `scripts/run_closed_loop_eval.py` is implemented for 10–15 `SWE-bench_Lite` issues in isolated Docker containers, pending execution on a host with Docker + an LLM API key.
