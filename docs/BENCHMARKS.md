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

## 2. Gate 0B — 4-Way Matched-Token-Budget Evaluation (350 Held-Out Issues, Real Step Tokens)

Evaluated on all **350 held-out issues** across **250 unseen repositories** using strictly out-of-fold LORO predictions and **real per-step token counts** (`step_tokens` from logged text lengths, no flat `1400.0` constant) at an identical **40,000-token budget**:

| Policy | Clean-Pass Rate | Raw Pass Rate | Regression Rate | Mean Tokens | Mean Steps | Vetoes | Forks | Backtracks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Strong Heuristic Baseline** | `11.43%` | `12.29%` | `4.29%` | `14,674` | `43.13` | `1,308` | `0` | `48` |
| **Matched-Token Best-of-N** | `11.43%` | `12.00%` | `7.14%` | `30,674` | `88.82` | `0` | `0` | `0` |
| **Depth-1 PRM** ($M_{\text{pre}}$ only) | **`14.57%`** | `14.86%` | `4.29%` | `22,444` | `65.16` | `1,186` | `0` | `0` |
| **Foresight Tree Search (Full)** | **`14.00%`** | `14.00%` | **`3.71%`** | `22,777` | **`32.87`** | `880` | `656` | `810` |

### Key Takeaways (v2.0)
- **Eliminating leakage improved downstream policy quality:** Once `step_frac`/`tokens_rem_frac` stopped leaking future length, PRM-guided policies jumped from `12.86%` to **`14.00%`–`14.57%`** Clean-Pass Rate (**+2.57 to +3.14 pp** over both Strong Heuristic and Matched-Token Best-of-N).
- **Lowest Regression Rate & 2.7× Fewer Steps:** Full Foresight Tree Search achieves the **lowest regression rate (`3.71%`)** across all 4 policies (nearly half of Best-of-N's `7.14%`) while executing **2.7× fewer steps** than Best-of-N (`32.87` vs. `88.82`) and **2.0× fewer steps** than Depth-1 PRM (`65.16`), saving **25.7% tokens** vs. Best-of-N.
- **Closed-Loop Docker Evaluation:** `scripts/run_closed_loop_eval.py` is ready for 10–15 issue `SWE-bench_Lite` Docker evaluation on any host with Docker + an LLM API key.
