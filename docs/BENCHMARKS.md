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

## 3. Alternative Targets & Replacement Evaluation (Tasks B0–B2)

All evaluations below run strict 10-fold Leave-One-Repo-Out (`GroupKFold` by `repo`) cross-validation on `data/step_features.parquet` (`188,917` steps, `725` repos) with direct target-defining columns removed to prevent label leakage.

### Task B0: `y_unverified_failure` Baseline & Content-Only Masking (`n = 188,917`, `725` repos, `95.03%` base rate)
- **Label overlap:** `186,949 / 188,917` (`98.96%`) steps satisfy `y_unverified_failure == (1 - y_pass)`; `177,555` (`93.99%`) belong to failed episodes; `145,734` (`77.14%` of all steps; `81.18%` of positive labels) are labeled bad solely via episode outcome (`y_reg == 0` and `ast_parse_ok == 1`).
- **Deployed 5-seed `TabularPRMEnsemble`:** `0.6970` AUROC, `0.9760` PR-AUC (`+0.0257` over `0.9503` base rate), `1.0000` Recall@90% prec (trivial because base rate `95.03% > 90%`; at the calibrated veto cutoff, veto precision is `98.95%` / `+3.92 pp` lift at `8.81%` recall).
- **Step+Budget Logistic (`step_frac`, `tokens_rem_frac`):** `0.6692` AUROC, `0.9730` PR-AUC.
- **3-Feature Logistic (`step_frac`, `source_diff_lines`, `test_diff_ratio`):** `0.6791` AUROC, `0.9746` PR-AUC.
- **Content-Only Deployed Model** (`TabularPRMEnsemble` with `step_frac` and `tokens_rem_frac` masked to `0`): `0.5598` AUROC (`-0.1373` vs. full), `0.9603` PR-AUC, `98.10%` veto precision (`+3.07 pp` lift).

### Tasks B1/B2: Candidate Target Comparison (10-Fold LORO, Leakage-Checked)

| Candidate Target | Subset (`n` / Repos) | Positives (Base Rate) | Dropped Leaky Cols | Full HGB (AUROC / PR-AUC / Rec@90%) | Content-Only HGB (AUROC / PR-AUC / Rec@90%) | 3-Feat LogReg (AUROC / PR-AUC / Rec@90%) | Step+Budget LogReg (AUROC / PR-AUC / Rec@90%) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **`y_reg`** (step test regression) | `188,917` / `725` | `970` (`0.51%`) | `None` (`0` cols) | `0.9328` / `0.1294` / `0.00%` | `0.8658` / `0.0934` / `0.00%` | `0.6420` / `0.0074` / `0.00%` | `0.5446` / `0.0053` / `0.00%` |
| **`y_hygiene_bad`** (`ast_parse_ok == 0` or `ruff_new_errors > 0`) | `188,917` / `725` | `32,868` (`17.40%`) | `ast_parse_ok`, `ruff_new_errors` | `0.9604` / `0.8368` / `38.56%` | `0.9494` / `0.7762` / `17.97%` | `0.7967` / `0.4468` / `0.00%` | `0.6822` / `0.2930` / `0.00%` |
| **`y_combined_step_bad`** (`y_reg == 1` or `ast_parse_ok == 0` or `ruff_new_errors > 0`) | `188,917` / `725` | `33,789` (`17.89%`) | `ast_parse_ok`, `ruff_new_errors` | `0.9552` / `0.8283` / `37.28%` | `0.9429` / `0.7699` / `17.11%` | `0.7885` / `0.4446` / `0.00%` | `0.6813` / `0.2977` / `0.00%` |
| **`y_step_pass_delta`** (test-run subset) | `3,587` / `271` | `1,201` (`33.48%`) | `None` (`0` cols) | `0.8237` / `0.7237` / `21.65%` | `0.6870` / `0.4543` / `0.00%` | `0.6386` / `0.4182` / `0.00%` | `0.5093` / `0.3491` / `0.00%` |

### Task B2 Decision: Keep the Current Deployed `0.6970` Model
None of the four candidate targets met the replacement rule (beating the deployed model's `0.9760` PR-AUC and high-precision recall without circular or trivial proxy gains):
- **`y_reg`:** Hits `0.00%` recall at `90%` precision (`0.1294` full PR-AUC, `0.0934` content-only PR-AUC) due to the `0.51%` positive rate, so it cannot drive a high-precision veto gate.
- **`y_hygiene_bad` & `y_combined_step_bad`:** `y_hygiene_bad` accounts for `97.3%` (`32,868 / 33,789`) of `y_combined_step_bad` positives, and both targets measure static syntax (`ast_parse_ok`) and linter (`ruff_new_errors`) outputs that are already available deterministically before commit without needing an ML predictor.
- **`y_step_pass_delta`:** Covers only `1.9%` (`3,587 / 188,917`) of trajectory steps (steps where tests actually ran) and drops to `0.6870` AUROC / `0.4543` PR-AUC / `0.00%` recall at `90%` precision when `step_frac` and `tokens_rem_frac` are removed.

---

## 4. Running Closed-Loop Evaluation (Task C3 — GitHub Codespaces & Docker Desktop Runbook)

Docker and LLM API keys are not present in the local build environment, so no closed-loop numbers are reported yet. `scripts/run_closed_loop_eval.py` (with BM25/TF-IDF file retrieval and isolated per-repo Docker `pytest` setup) can be run on **GitHub Codespaces** or **Docker Desktop**.

### Prerequisites & Cost / Runtime Expectations
- **API key (one of):** `OPENAI_API_KEY`, `GEMINI_API_KEY`, or `GROQ_API_KEY`.
- **Expected cost:** `~$0.50–$2.00` total on `gpt-4o-mini` or `gemini-2.0-flash`, enforced by a hard `--max-cost-usd 5.0` cap.
- **Expected duration:** `~30–60 min` for `12` issues × `3` seeds (`36` episodes).

### Option A: GitHub Codespaces (Linux container with Docker-in-Docker)
1. Open the repository in GitHub Codespaces (choose at least a 4-core machine with Docker enabled) and verify Docker is running:
   ```bash
   docker info
   pip install -e ".[dev]"
   ```
2. Run the dry-run check (no Docker images or API key required):
   ```bash
   python scripts/run_closed_loop_eval.py --dry-run
   ```
3. Set your LLM provider API key (`OPENAI_API_KEY`, `GEMINI_API_KEY`, or `GROQ_API_KEY`):
   ```bash
   export OPENAI_API_KEY="sk-..."
   # or: export GEMINI_API_KEY="..."
   # or: export GROQ_API_KEY="..."
   ```
4. Launch the live multi-seed run (`--provider openai` / `gemini` / `groq`):
   ```bash
   python scripts/run_closed_loop_eval.py \
     --provider openai \
     --num-issues 12 \
     --seeds 42,43,44 \
     --max-cost-usd 5.0 \
     --temperature 0.0 \
     --log-dir artifacts/closed_loop \
     --out artifacts/exp0b_closed_loop.json
   ```

### Option B: Docker Desktop (Windows PowerShell or macOS/Linux)
1. Start **Docker Desktop** and confirm the daemon is responsive (`docker info`).
2. Run the dry-run check:
   ```powershell
   python scripts/run_closed_loop_eval.py --dry-run
   ```
3. Set your API key in PowerShell (`OPENAI_API_KEY`, `GEMINI_API_KEY`, or `GROQ_API_KEY`):
   ```powershell
   $env:OPENAI_API_KEY = "sk-..."
   # or: $env:GEMINI_API_KEY = "..."
   # or: $env:GROQ_API_KEY = "..."
   ```
4. Launch the live multi-seed run:
   ```powershell
   python scripts/run_closed_loop_eval.py `
     --provider openai `
     --num-issues 12 `
     --seeds 42,43,44 `
     --max-cost-usd 5.0 `
     --temperature 0.0 `
     --log-dir artifacts/closed_loop `
     --out artifacts/exp0b_closed_loop.json
   ```

### Resuming or Overwriting Interrupted Runs
- **Resume automatically:** If a run stops early (timeout, network drop, or `--max-cost-usd 5.0` stop), re-run the exact same command. Finished `(instance_id, seed)` logs under `artifacts/closed_loop/` are skipped automatically.
- **Start fresh:** Pass `--no-resume` to overwrite existing per-episode logs in `artifacts/closed_loop/`.
