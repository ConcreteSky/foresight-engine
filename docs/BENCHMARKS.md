# Benchmarks & Evaluation Report (v3.0 — 1,500 Issues · Post-Fix Clean · Leakage-Checked)

All metrics below come from real streamed trajectories (`nebius/SWE-agent-trajectories`: **8,570 trajectories**, **1,500 issues**, **725 distinct Python repositories**, **188,917 step records**) evaluated under strict repo-disjoint 10-fold Leave-Repos-Out (`GroupKFold` by `repo`) cross-validation on `local_cpu` with natural prevalence (`9.66%` base rollout pass rate). Zero synthetic, smoothed, or placeholder numbers are used. Following the audit of same-step extractor leaks L1–L4 in `scripts/extract_features.py` (see `paper/evidence/leak_impact.md`), all four leaks were fixed and `data/step_features.parquet` plus all downstream `local_cpu` artifacts were regenerated (see `artifacts/`).

---

## 1. Gate 0A — Prefix-Invariant & Cross-Repo LORO Calibration (Leakage-Checked)

| Check / Metric | v2.0 (350 issues · 250 repos) | **v3.0 Post-Fix Clean (1,500 issues · 725 repos)** | Status |
| :--- | :---: | :---: | :---: |
| Prefix-invariance & leakage-check suite (`pytest`) | 40/40 | **76 / 76 passed** (`19` in `tests/test_zero_leakage.py`) + **23 / 23** Vitest | **PASS** |
| Parsed edit steps / non-zero `call_graph_fan_in` | `14,586` / `2,147` | **`59,638`** edits / **`11,653`** total (`6,406` edits = `10.74%` of edits; `5,247` non-edit steps) | **PASS** |
| Non-zero `ruff_new_errors` steps (`--use-ruff`)\* | `7,299` | **`26,489`** (`100%` identical to `ast_parse_ok == 0`; `0` lint-only hits) | **REPORTED** |
| **2-Feature LogReg (`step_frac`, `tokens_rem_frac` / `diff_lines_total` / `source_diff_lines`)** | — | **`0.6566`** / **`0.6601`** / **`0.6639`** | **BASELINE** |
| **3-Feature LogReg (`step_frac`, `source_diff_lines`, `test_diff_ratio`)** | — | **`0.6667`** (`0.9709` PR-AUC) | **BASELINE** |
| **CPU Tabular 5-Model LORO Cross-Repo AUROC (15 scalars, `1 - p_pass + 0.5*p_reg`)** | `0.6939` | **`0.7022`** (`-0.0178` vs. `0.72` Gate 0A target; `1 - p_pass` alone: `0.7092`) | **BELOW 0.72 TARGET** |
| **Base Failure Rate (`y_unverified_failure == 1`)** | `94.18%` | **`94.61%`** (`178,736 / 188,917`) | **REPORTED** |
| **Calibrated Veto Precision** | `98.69%` | **`98.59%`** (`+3.98 pp` lift over base rate) | **PASS** |
| **Veto Recall on Failing Steps** | `19.91%` | **`8.66%`** (conservative gate) | **REPORTED** |
| **False-Veto Rate on Passing/Resolved Steps** | `4.26%` | **`2.17%`** | **PASS** |
| **Calibrated Worktree Fork Rate** | `14.99%` ($\delta=0.0455, \sigma=0.0222$) | **`14.98%`** ($\delta_{\text{veto}}=0.05621, \sigma_{\text{fork}}=0.01115$) | **PASS** |
| **ECE (Before → In-Sample Platt Scaling on OOF Scores)\*\*** | `0.0131 → 0.0064` | **`0.0061 → 0.0031`** (Brier `0.0496 → 0.0499`) | **PASS** |

\*`ruff_new_errors > 0` (`26,489` post-fix clean rows) coincides `100%` with `ast_parse_ok == 0` (`0` lint-only hits on parseable Python); `/api/evaluate` proxies `ruff_new_errors` with `syntax_error_count`.  
\*\*`ece_after = 0.0031` is computed in `scripts/analyze_errors.py` by fitting and evaluating `LogisticRegression` **in-sample** on all `188,917` out-of-fold `1 - p_pass` scores (not nested OOF and not exported to `artifacts/prm_weights.json`). Gating calibration in `src/foresight/calibration.py` sets `sigma_fork = 0.01115` at the `0.85` quantile and tunes `delta_veto = 0.05621` on `values - median(values)` over OOF `M_pre` predictions (whereas replay/inference applies `delta_veto` to step-relative `v_pre - v_post_prev`).

### Data-Scaling Curve (10-Fold LORO, CPU Tabular PRM, `seed = 42`)
Saved in [artifacts/exp0a/scaling_curve.json](../artifacts/exp0a/scaling_curve.json) and plotted in `docs/figures/fig5_data_scaling.png`:

| Scale (Issues) | Trajectories | Resolved Trajectories | Step Records | Repos | LORO AUROC | Veto Precision | Raw ECE |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `350` | `1,994` | `205` | `43,581` | `236` | `0.6697` | `97.24%` | `0.0060` |
| `750` | `4,293` | `449` | `93,303` | `443` | `0.6836` | `98.13%` | `0.0061` |
| **`1,500`** | **`8,570`** | **`828`** | **`188,917`** | **`725`** | **`0.7022`** | **`98.59%`** | **`0.0061`** |

### Colab T4 GPU Ablations (Pre-Fix Snapshot — Not Reproducible From This Repository)
The numbers below come from a **pre-fix Colab T4 snapshot** saved in [artifacts/exp0a/semantic_scalars_ablation.json](../artifacts/exp0a/semantic_scalars_ablation.json) and [artifacts/exp0a/neural_ensemble.json](../artifacts/exp0a/neural_ensemble.json) and are **not reproducible from this repository**: no raw OOF predictions or dense embeddings are checked in, `notebooks/train_colab.ipynb` Cell 5 computes 3 cosine scalars while leaving `16-dim` hashed vectors in `diff_emb`/`prev_stderr_emb`, and Cell 6 sets `epochs=15, batch_size=1024` (contradicting `neural_ensemble.json`'s `384-dim`, `epochs=20`, `batch_size=512`). Cell 8's 5-seed ablation (`artifacts/exp0a/feature_ablation.json`) was also not run and is **not reproducible from this repository**.

| Pre-Fix Colab T4 GPU Model / Feature Set (10-Fold LORO) | 350 Issues (250 Repos) | 1,500 Issues (725 Repos · Pre-Fix Snapshot) | Veto Precision |
| :--- | :---: | :---: | :---: |
| Matched Tabular HGB (15 scalars, no local repo mirrors / no `--use-ruff`)\* | `0.6936` | `0.6941` | `98.76%` |
| Tabular HGB (15 scalars + 3 Pre-Commit `bge-small` cosine scalars) | — | `0.6990` (`+0.0049`) | `99.04%` (`+0.28 pp`) |
| 5-Model PyTorch Neural PRM (No Aux) | `0.6197` (384-d) | `0.6808` (16-d hashed in Cell 5/6) | — |
| 5-Model PyTorch Neural PRM (With Aux) | `0.6084` (384-d) | `0.6815` (16-d hashed, `+0.0007` vs. No Aux) | — |

\*Colab ran `extract_features.py` without the `47` bare `.git` mirrors in `data/repo_mirrors/` (`50` cached repos in `data/ast_cache/`) and without `--use-ruff` (`3.08%` edit steps with non-zero `call_graph_fan_in` vs. `11.41%` pre-fix / `10.74%` post-fix locally), giving `0.6941` pre-fix on Colab (vs. `0.6970` pre-fix / `0.7022` post-fix locally).

---

## 2. Gate 0B — Equal Token Cap (40k) — Offline Rollout Replay (1,500 Held-Out Issues, Real Step Tokens)

Evaluated on all **1,500 held-out issues** across **725 unseen repositories** using out-of-fold LORO predictions and **real per-step token counts** (`step_tokens` from logged text lengths) under an equal **40,000-token cap** (saved in [artifacts/exp0b_benchmark.json](../artifacts/exp0b_benchmark.json); older `checkpoints/exp0b_benchmark.json` and `checkpoints/error_analysis.json` are superseded v1/v2 snapshots). 95% confidence intervals and paired difference tests are computed via `B = 2000` paired bootstrap resamples over `instance_id` (`scripts/bootstrap_ci.py`, `seed = 42`, saved in [artifacts/bootstrap_ci.json](../artifacts/bootstrap_ci.json)):

| Policy | Clean-Pass Rate (95% CI) | Raw Pass Rate (95% CI) | Regression Rate (95% CI) | Mean Tokens | Mean Steps\* (95% CI) | Vetoes | Forks | Backtracks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Strong Heuristic Baseline** | `8.13%` `[6.80%, 9.53%]` | `8.47%` `[7.13%, 9.87%]` | `2.93%` `[2.13%, 3.80%]` | `10,259.4` | `30.10` `[29.14, 31.05]` | `3,235` | `0` | `186` |
| **Best-of-N (40k cap)** | `8.27%` `[6.93%, 9.67%]` | `9.13%` `[7.73%, 10.53%]` | `8.87%` `[7.47%, 10.27%]` | `30,901.8` | `87.63` `[86.53, 88.73]` | `0` | `0` | `0` |
| **Depth-1 PRM** ($M_{\text{pre}}$ only) | **`10.33%`** `[8.80%, 11.93%]` | `10.40%` `[8.87%, 12.00%]` | `5.07%` `[4.00%, 6.13%]` | `32,168.3` | `91.26` `[89.82, 92.67]` | `1,371` | `0` | `0` |
| **Foresight Tree Search (Full)** | **`10.13%`** `[8.67%, 11.73%]` | `10.53%` `[9.07%, 12.20%]` | **`5.20%`** `[4.13%, 6.40%]` | **`28,063.6`** | `45.56` `[44.65, 46.41]` | `1,684`**\*\*** | `2,859` | `4,269` |

### Paired Bootstrap Δ Significance Tests (`B = 2000`, `seed = 42`, `N = 1,500`)
| Comparison | Clean-Pass Δ (95% CI, `p`) | Regression Δ (95% CI, `p`) | Mean Tokens Δ (95% CI, `p`) | Mean Steps Δ (95% CI, `p`) |
| :--- | :---: | :---: | :---: | :---: |
| **Foresight Tree − Strong Heuristic** | **`+2.00 pp`** `[+0.87, +3.20]` (**`p = 0.002`**) | `+2.27 pp` `[+1.20, +3.40]` (`p < 0.0005`) | `+17,804.2` `[+17,394.8, +18,203.5]` (`p < 0.0005`) | `+15.45` `[+14.38, +16.52]` (`p < 0.0005`) |
| **Foresight Tree − Best-of-N (40k cap)** | **`+1.87 pp`** `[+0.67, +3.07]` (**`p = 0.003`**) | **`-3.67 pp`** `[-5.13, -2.20]` (**`p < 0.0005`**) | **`-2,838.2`** `[-3,218.8, -2,465.4]` (**`p < 0.0005`**, `-9.2%`) | **`-42.08`** `[-43.19, -41.02]` (**`p < 0.0005`**) |
| **Depth-1 PRM − Best-of-N (40k cap)** | **`+2.07 pp`** `[+0.87, +3.33]` (**`p = 0.001`**) | **`-3.80 pp`** `[-5.13, -2.40]` (**`p < 0.0005`**) | `+1,266.5` `[+916.9, +1,621.3]` (`p < 0.0005`, `+4.1%`) | `+3.63` `[+2.65, +4.60]` (`p < 0.0005`) |
| **Foresight Tree − Depth-1 PRM** | `-0.20 pp` `[-1.20, +0.73]` (`p = 0.703`) | `+0.13 pp` `[-1.07, +1.33]` (`p = 0.895`) | **`-4,104.7`** `[-4,460.1, -3,745.1]` (**`p < 0.0005`**, `-12.8%`) | **`-45.71`** `[-46.74, -44.62]` (**`p < 0.0005`**) |

\*`Mean Steps` sums executed steps across probed/aborted rollouts and excludes vetoed/forked steps, so **Mean Tokens** (`-9.2%` / `-2,838.2` tokens vs. Best-of-N (40k cap); `-12.8%` / `-4,104.7` tokens vs. Depth-1 PRM) is the primary efficiency metric.  
\*\*`total_vetoes = 1,684` for Foresight Tree Search includes unacted `s_idx == 0` gate signals because `ctrl.gate_proposed_action` increments `ctrl.total_vetoes` before `src/foresight/baselines.py` skips step-0 vetoes. Gate 0B evaluates policies by replaying pre-recorded multi-rollout trajectories offline; it is an offline proxy and does not capture how a live agent's subsequent steps would change after a veto or backtrack.

### Key Takeaways (v3.0 Post-Fix Clean)
- **Statistically significant offline gains over both baselines (`N = 1,500`):** Foresight Tree Search outperforms Strong Heuristic by `+2.00 pp` Clean-Pass (`p = 0.002`, spending `+17,804.2` more tokens than the early-stopping heuristic) and outperforms Best-of-N (40k cap) by `-9.2%` mean tokens (`-2,838.2` tokens; `28,063.6` vs. `30,901.8`, `p < 0.0005`), `+1.87 pp` Clean-Pass (`p = 0.003`), and `-3.67 pp` regressions (`p < 0.0005`).
- **12.8% token savings over Depth-1 PRM at statistically tied pass/regression rates:** Foresight Tree Search matches Depth-1 PRM on Clean-Pass (`-0.20 pp`, `p = 0.703`) and regression rate (`+0.13 pp`, `p = 0.895`) while spending **`4,104.7` fewer mean tokens (`-12.8%`, `p < 0.0005`)**.
- **Conservative veto gate & trivial baseline context:** Veto precision is `98.59%` against a `94.61%` base step failure rate (`+3.98 pp` lift) with `8.66%` recall on failing steps and `2.17%` false-veto rate on passing steps. Because step labels inherit their parent episode's `resolved` outcome, a trivial 3-feature `LogisticRegression` on `step_frac`, `source_diff_lines`, and `test_diff_ratio` reaches `0.6667` LORO AUROC (2-feature `step_frac`, `source_diff_lines` reaches `0.6639`), and the 15-feature `HistGradientBoosting` PRM adds **`+0.0355`** AUROC (`0.7022`, though still `-0.0178` below the `0.72` Gate 0A target).
- **Monotonic data scaling:** LORO AUROC climbs steadily from `0.6697` (350 issues) → `0.6836` (750 issues) → `0.7022` (1,500 issues), and in-sample Platt ECE improves from `0.0061` to `0.0031`.

---

## 3. Alternative Targets & Replacement Evaluation (Tasks B0–B2)

All post-fix evaluations below are reproduced by `scripts/run_ablations_and_targets.py` and saved in [artifacts/exp0a/ablations_and_targets.json](../artifacts/exp0a/ablations_and_targets.json), running strict 10-fold Leave-One-Repo-Out (`GroupKFold` by `repo`) cross-validation on `data/step_features.parquet` (`188,917` steps, `725` repos) with direct target-defining columns removed to prevent label leakage.

### Task B0: `y_unverified_failure` Baseline & Content-Only Masking (`n = 188,917`, `725` repos, `94.61%` base rate)
- **Label overlap:** `187,736 / 188,917` (`99.37%`) steps satisfy `y_unverified_failure == (1 - y_pass)`; `177,555` (`93.99%`) belong to failed episodes; `150,679` (`79.76%` of all steps; `84.30%` of positive labels) are labeled bad solely via episode outcome (`y_reg == 0` and `ast_parse_ok == 1`).
- **Deployed 5-seed `TabularPRMEnsemble`:** `0.7022` composite AUROC (`0.7092` on `1 - p_pass` alone), `0.9738` composite PR-AUC (`0.9766` on `1 - p_pass`; `+0.0277` composite lift over `0.9461` base rate), `1.0000` Recall@90% prec (trivial because base rate `94.61% > 90%`; at the calibrated veto cutoff, veto precision is `98.59%` / `+3.98 pp` lift at `8.66%` recall).
- **Step+Budget Logistic (`step_frac`, `tokens_rem_frac`):** `0.6566` AUROC, `0.9693` PR-AUC.
- **3-Feature Logistic (`step_frac`, `source_diff_lines`, `test_diff_ratio`):** `0.6667` AUROC, `0.9709` PR-AUC.
- **Content-Only Deployed Model** (`TabularPRMEnsemble` with `step_frac` and `tokens_rem_frac` masked to `0`): `0.5735` composite AUROC (`-0.1288` vs. full; `0.5795` on `1 - p_pass`), `0.9580` PR-AUC, `98.54%` veto precision (`+3.93 pp` lift).
- **1-Seed Drop-One-Group Ablation (`max_iter=150`, `min_samples_leaf=20`, direct `y_unverified_failure`):** `0.7375` (`full_15`), `0.5622` (`drop_progress_budget`, `-0.1753`), `0.7162` (`drop_static_ast`, `-0.0213`), `0.7372` (`drop_prior_telemetry`, `-0.0003`), `0.7410` (`drop_diff_hygiene`, `+0.0034`).
- **Within-Issue Step Ranking (`full_15` OOF on `262` mixed-outcome issues):** `0.7168` mean AUROC (`0.7178` median, IQR `[0.6251, 0.8075]`, `92.75% > 0.50`, `55.34% > 0.70`).

### Tasks B1/B2: Candidate Target Comparison (10-Fold LORO, Leakage-Checked)
Here **Content-Only Drop-4 HGB** drops all 4 Progress & Budget columns (`step_frac`, `tokens_rem_frac`, `prog_score`, `thrash_ratio_prev`), leaving `11` features for `y_reg` and `9` features for `y_hygiene_bad`/`y_combined_step_bad` (which also exclude `ast_parse_ok`, `ruff_new_errors`). For comparison, **Content-Only Drop-2 HGB** (dropping only `step_frac`, `tokens_rem_frac`; `13` cols for `y_reg`, `11` cols for hygiene targets) yields `0.9404` (`y_reg`), `0.9678` (`y_hygiene_bad`), and `0.9595` (`y_combined_step_bad`).

| Candidate Target | Subset (`n` / Repos) | Positives (Base Rate) | Dropped Leaky Cols | Full HGB (AUROC / PR-AUC / Rec@90%) | Content-Only Drop-4 HGB (AUROC / PR-AUC / Rec@90%) | 3-Feat LogReg (AUROC / PR-AUC / Rec@90%) | Step+Budget LogReg (AUROC / PR-AUC / Rec@90%) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **`y_reg`** (step test regression) | `188,917` / `725` | `1,577` (`0.83%`) | `None` (`0` cols; `15 -> 11` Drop-4) | `0.9496` / `0.3016` / `0.00%` | `0.8643` / `0.1429` / `0.00%` | `0.7471` / `0.0171` / `0.00%` | `0.6233` / `0.0120` / `0.00%` |
| **`y_hygiene_bad`** (`ast_parse_ok == 0` or `ruff_new_errors > 0`) | `188,917` / `725` | `26,489` (`14.02%`) | `ast_parse_ok`, `ruff_new_errors` (`13 -> 9` Drop-4) | `0.9706` / `0.8118` / `30.14%` | `0.9612` / `0.7387` / `10.91%` | `0.8107` / `0.3869` / `0.09%` | `0.6679` / `0.2315` / `0.00%` |
| **`y_combined_step_bad`** (`y_reg == 1` or `ast_parse_ok == 0` or `ruff_new_errors > 0`) | `188,917` / `725` | `28,057` (`14.85%`) | `ast_parse_ok`, `ruff_new_errors` (`13 -> 9` Drop-4) | `0.9624` / `0.7942` / `28.10%` | `0.9485` / `0.7222` / `9.94%` | `0.7916` / `0.3808` / `0.09%` | `0.6695` / `0.2437` / `0.00%` |
| **`y_step_pass_delta`** *(pre-fix snapshot; **not reproducible from this repo**)* | `3,587` / `271` | `1,201` (`33.48%`) | `None` (`0` cols) | `0.8237` / `0.7237` / `21.65%` | `0.6870` / `0.4543` / `0.00%` | `0.6386` / `0.4182` / `0.00%` | `0.5093` / `0.3491` / `0.00%` |

### Task B2 Decision: Keep the Current Deployed `0.7022` Model
None of the candidate targets met the replacement rule (beating the deployed model's `0.9738` PR-AUC and high-precision recall without circular or trivial proxy gains):
- **`y_reg`:** Hits `0.00%` recall at `90%` precision (`0.3016` full PR-AUC, `0.1429` Drop-4 content-only PR-AUC) due to the `0.83%` positive rate, so it cannot drive a high-precision veto gate.
- **`y_hygiene_bad` & `y_combined_step_bad`:** `y_hygiene_bad` accounts for `94.4%` (`26,489 / 28,057`) of `y_combined_step_bad` positives, and both targets measure static syntax (`ast_parse_ok`) and `ruff_new_errors` outputs that are already available deterministically before commit without needing an ML predictor.
- **`y_step_pass_delta`:** **Not reproducible from this repository** (label-generation script was not checked in); in the pre-fix snapshot it covered only `1.9%` (`3,587 / 188,917`) of trajectory steps and dropped to `0.6870` AUROC / `0.4543` PR-AUC / `0.00%` recall@90% precision under content-only masking.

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
