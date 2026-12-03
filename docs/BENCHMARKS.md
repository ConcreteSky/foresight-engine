# Benchmarks & Evaluation Report (v3.0 — 1,500 Issues · Leakage-Checked)

All metrics below come from real streamed trajectories (`nebius/SWE-agent-trajectories`: **8,570 trajectories**, **1,500 issues**, **725 distinct Python repositories**, **188,917 step records**) evaluated under strict repo-disjoint 10-fold Leave-Repos-Out (`GroupKFold` by `repo`) cross-validation on `local_cpu` with natural prevalence (`9.66%` base rollout pass rate). Zero synthetic, smoothed, or placeholder numbers are used.

---

## 1. Gate 0A — Prefix-Invariant & Cross-Repo LORO Calibration (Leakage-Checked)

| Check / Metric | v2.0 (350 issues · 250 repos) | **v3.0 (1,500 issues · 725 repos)** | Status |
| :--- | :---: | :---: | :---: |
| Prefix-invariance & leakage-check suite (`pytest`) | 40/40 | **43 / 43 passed** | **PASS** |
| Parsed edit steps / non-zero `call_graph_fan_in` | `14,586` / `2,147` | **`65,863`** / **`12,688`** (`11.41%` of edits) | **PASS** |
| Real non-zero `ruff_new_errors` steps (`--use-ruff`) | `7,299` | **`32,868`** | **PASS** |
| **Trivial 3-Feature Logistic Regression (`step_frac`, `source_diff_lines`, `test_diff_ratio`)** | — | **`0.6791`** (`0.6761` for 2-feat `step_frac`, `source_diff_lines`) | **BASELINE** |
| **CPU Tabular 5-Model LORO Cross-Repo AUROC (15 scalars)** | `0.6939` | **`0.6970`** (`+0.0179` vs. 3-feat) | **REPORTED** |
| **Base Failure Rate** | `94.18%` | **`95.03%`** | **REPORTED** |
| **Calibrated Veto Precision** | `98.69%` | **`98.95%`** (`+3.92 pp` lift) | **PASS** |
| **Veto Recall on Failing Steps** | `19.91%` | **`8.81%`** (conservative gate) | **REPORTED** |
| **False-Veto Rate on Passing/Resolved Steps** | `4.26%` | **`1.79%`** | **PASS** |
| **Calibrated Worktree Fork Rate** | `14.99%` ($\delta=0.0455, \sigma=0.0222$) | **`14.99%`** ($\delta=0.0505, \sigma=0.0115$) | **PASS** |
| **ECE (Before → After Platt Scaling)** | `0.0131 → 0.0064` | **`0.0102 → 0.0040`** | **PASS** |

### Data-Scaling Curve (10-Fold LORO, CPU Tabular PRM, `seed = 42`)
Saved in [artifacts/exp0a/scaling_curve.json](../artifacts/exp0a/scaling_curve.json) and plotted in `docs/figures/fig5_data_scaling.png`:

| Scale (Issues) | Trajectories | Resolved Trajectories | Step Records | Repos | LORO AUROC | Veto Precision | Raw ECE |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `350` | `1,994` | `205` | `43,581` | `236` | `0.6619` | `97.61%` | `0.0106` |
| `750` | `4,293` | `449` | `93,303` | `443` | `0.6760` | `98.34%` | `0.0107` |
| **`1,500`** | **`8,570`** | **`828`** | **`188,917`** | **`725`** | **`0.6970`** | **`98.95%`** | **`0.0102`** |

### Colab T4 GPU Ablations: Semantic Cosine Scalars & 5-Model PyTorch Neural PRM (1,500 Issues · 725 Repos · 188,917 Steps)
Saved in [artifacts/exp0a/semantic_scalars_ablation.json](../artifacts/exp0a/semantic_scalars_ablation.json) and [artifacts/exp0a/neural_ensemble.json](../artifacts/exp0a/neural_ensemble.json) from Cell 6 of [notebooks/train_colab.ipynb](../notebooks/train_colab.ipynb):

| Colab T4 GPU Model / Feature Set (10-Fold LORO) | 350 Issues (250 Repos) | **1,500 Issues (725 Repos · 188,917 Steps)** | Veto Precision |
| :--- | :---: | :---: | :---: |
| **Matched Tabular HGB (15 scalars, no local repo mirrors)\*** | `0.6936` | **`0.6941`** | `98.76%` |
| **Tabular HGB (15 scalars + 3 Pre-Commit `bge-small` cosine scalars)** | — | **`0.6990`** (`+0.0049`) | **`99.04%`** (`+0.28 pp`) |
| **5-Model PyTorch Neural PRM (No Aux)** | `0.6197` (384-d) | **`0.6808`** (16-d) | — |
| **5-Model PyTorch Neural PRM (With Aux)** | `0.6084` (384-d) | **`0.6815`** (16-d, `+0.0007` vs. No Aux) | — |

\*Colab ran `extract_features.py` without the 45 local bare repo mirrors (`3.08%` edit steps with non-zero `call_graph_fan_in` vs. `11.41%` locally), which accounts for the `0.6941` Colab 15-feature baseline (vs. `0.6970` locally with 45 mirrors). On that exact Colab feature table, adding the 3 Pre-Commit `BAAI/bge-small-en-v1.5` cosine scalars lifted AUROC from `0.6941` to `0.6990` (`+0.0049`) and veto precision from `98.76%` to `99.04%` (`+0.28 pp`).

---

## 2. Gate 0B — Equal Token Cap (40k) — Offline Rollout Replay (1,500 Held-Out Issues, Real Step Tokens)

Evaluated on all **1,500 held-out issues** across **725 unseen repositories** using out-of-fold LORO predictions and **real per-step token counts** (`step_tokens` from logged text lengths) under an equal **40,000-token cap**. 95% confidence intervals and paired difference tests are computed via `B = 2000` paired bootstrap resamples over `instance_id` (`scripts/bootstrap_ci.py`, `seed = 42`, saved in [artifacts/bootstrap_ci.json](../artifacts/bootstrap_ci.json)):

| Policy | Clean-Pass Rate (95% CI) | Raw Pass Rate (95% CI) | Regression Rate (95% CI) | Mean Tokens | Mean Steps\* (95% CI) | Vetoes | Forks | Backtracks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Strong Heuristic Baseline** | `7.53%` `[6.27%, 8.87%]` | `8.00%` `[6.67%, 9.40%]` | `3.07%` `[2.20%, 4.00%]` | `14,263` | `41.52` `[40.29, 42.65]` | `5,517` | `0` | `161` |
| **Best-of-N (40k cap)** | `8.27%` `[7.00%, 9.67%]` | `8.80%` `[7.47%, 10.27%]` | `6.80%` `[5.53%, 8.07%]` | `30,902` | `87.63` `[86.53, 88.73]` | `0` | `0` | `0` |
| **Depth-1 PRM** ($M_{\text{pre}}$ only) | `10.13%` `[8.67%, 11.67%]` | `10.60%` `[9.13%, 12.20%]` | `4.20%` `[3.27%, 5.20%]` | `29,457` | `83.37` `[81.78, 84.93]` | `2,641` | `0` | `0` |
| **Foresight Tree Search (Full)** | **`10.33%`** `[8.87%, 11.80%]` | `10.80%` `[9.33%, 12.33%]` | **`4.27%`** `[3.27%, 5.33%]` | **`26,711`** | `42.56` `[41.63, 43.48]` | `2,563` | `2,873` | `3,731` |

### Paired Bootstrap Δ Significance Tests (`B = 2000`, `seed = 42`, `N = 1,500`)
| Comparison | Clean-Pass Δ (95% CI, `p`) | Regression Δ (95% CI, `p`) | Mean Tokens Δ (95% CI, `p`) |
| :--- | :---: | :---: | :---: |
| **Foresight Tree − Strong Heuristic** | **`+2.80 pp`** `[+1.60, +4.00]` (**`p < 0.001`**) | `+1.20 pp` `[+0.13, +2.33]` (`p = 0.029`) | `+12,448` `[+11,985, +12,903]` (`p < 0.001`) |
| **Foresight Tree − Best-of-N (40k cap)** | **`+2.07 pp`** `[+0.93, +3.27]` (**`p < 0.001`**) | **`-2.53 pp`** `[-3.87, -1.27]` (**`p < 0.001`**) | **`-4,191`** `[-4,587, -3,804]` (**`p < 0.001`**, `-13.6%`) |
| **Depth-1 PRM − Best-of-N (40k cap)** | **`+1.87 pp`** `[+0.73, +3.07]` (**`p = 0.001`**) | **`-2.60 pp`** `[-3.80, -1.33]` (**`p < 0.001`**) | **`-1,445`** `[-1,904, -970]` (**`p < 0.001`**, `-4.7%`) |
| **Foresight Tree − Depth-1 PRM** | `+0.20 pp` `[-0.67, +1.00]` (`p = 0.684`) | `+0.07 pp` `[-0.87, +0.93]` (`p = 0.976`) | **`-2,746`** `[-3,160, -2,334]` (**`p < 0.001`**, `-9.3%`) |

\*`Mean Steps` sums executed steps across probed/aborted rollouts and excludes vetoed/forked steps, so **Mean Tokens** (`-13.6%` / `-4,191` tokens vs. Best-of-N (40k cap); `-9.3%` / `-2,746` tokens vs. Depth-1 PRM) is the primary efficiency metric. Note: Gate 0B evaluates policies by replaying pre-recorded multi-rollout trajectories offline; it is an offline proxy and does not capture how a live agent's subsequent steps would change after a veto or backtrack.

### Key Takeaways (v3.0)
- **Statistically significant offline gains over both baselines (`N = 1,500`):** Foresight Tree Search outperforms Strong Heuristic by `+2.80 pp` Clean-Pass (`p < 0.001`, spending `+12,448` more tokens than the early-stopping heuristic) and outperforms Best-of-N (40k cap) by `-13.6%` mean tokens (`-4,191` tokens; `26,711` vs. `30,902`, `p < 0.001`), `+2.07 pp` Clean-Pass (`p < 0.001`), and `-2.53 pp` regressions (`p < 0.001`).
- **9.3% token savings over Depth-1 PRM at statistically tied pass/regression rates:** Foresight Tree Search matches Depth-1 PRM on Clean-Pass (`+0.20 pp`, `p = 0.684`) and regression rate (`+0.07 pp`, `p = 0.976`) while spending **`2,746` fewer mean tokens (`-9.3%`, `p < 0.001`)**.
- **Conservative veto gate & trivial baseline context:** Veto precision is `98.95%` against a `95.03%` base step failure rate (`+3.92 pp` lift) with `8.81%` recall on failing steps. Because step labels inherit their parent episode's `resolved` outcome, a trivial 3-feature `LogisticRegression` on `step_frac`, `source_diff_lines`, and `test_diff_ratio` reaches `0.6791` LORO AUROC (2-feature `step_frac`, `source_diff_lines` reaches `0.6761`), and the 15-feature `HistGradientBoosting` PRM adds `+0.0179` AUROC (`0.6970`).
- **Monotonic data scaling:** LORO AUROC climbs steadily from `0.6619` (350 issues) → `0.6760` (750 issues) → `0.6970` (1,500 issues), and post-Platt ECE improves to `0.0040`.
- **1,500-issue Colab T4 GPU ablations:** On the full 1,500-issue / 725-repo / 188,917-step run (`notebooks/train_colab.ipynb` Cell 6), Colab ran `extract_features.py` without the 45 local bare repo mirrors (`3.08%` vs. `11.41%` edit steps with fan-in locally), giving a matched 15-feature tabular baseline of `0.6941` AUROC and `98.76%` veto precision (vs. `0.6970` AUROC / `98.95%` veto precision locally). Adding the 3 Pre-Commit `BAAI/bge-small-en-v1.5` cosine scalars on that exact Colab feature table lifted AUROC to **`0.6990`** (`+0.0049`) and veto precision to **`99.04%`** (`+0.28 pp`). On that same 1,500-issue Colab T4 run, the 5-model PyTorch Neural PRM jumped from `0.6197` (No Aux) / `0.6084` (With Aux) at 350 issues to **`0.6808`** (No Aux) / **`0.6815`** (With Aux, `+0.0007`), still trailing Tabular HGB (`0.6941` / `0.6990`).

---

## 3. Running Closed-Loop Evaluation (Docker Desktop or GitHub Codespaces)

Docker and LLM API keys are not present in the local build environment, so no closed-loop numbers are reported yet. `scripts/run_closed_loop_eval.py` (with BM25/TF-IDF file retrieval and isolated per-repo Docker `pytest` setup) can be checked and run on any host with Docker Desktop or GitHub Codespaces:

- **Dry-run check (no Docker or API key required):**
  ```bash
  python scripts/run_closed_loop_eval.py --dry-run
  ```
- **Live multi-seed run (3+ seeds per issue, requires Docker + LLM API key):**
  - Linux/macOS:
    ```bash
    export OPENAI_API_KEY=...
    python scripts/run_closed_loop_eval.py --provider openai --num-issues 12 --seeds 42,43,44 --out artifacts/exp0b_closed_loop.json
    ```
  - PowerShell:
    ```powershell
    $env:OPENAI_API_KEY=...
    python scripts/run_closed_loop_eval.py --provider openai --num-issues 12 --seeds 42,43,44 --out artifacts/exp0b_closed_loop.json
    ```
