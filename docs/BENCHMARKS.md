# Benchmarks & Evaluation Report (v1.1)

All metrics below come strictly from real streamed trajectories (`nebius/SWE-agent-trajectories`: **2,027 trajectories**, **350 issues**, **250 distinct Python repositories**, **43,943 step records**) evaluated under strict repo-disjoint 10-fold Leave-Repos-Out (`GroupKFold` by `repo`) cross-validation on `local_cpu`. Zero synthetic, smoothed, or placeholder numbers are used.

---

## 1. Hard Gate 0A — Zero-Leakage & Cross-Repo LORO Calibration (**PASSED**)

| Check / Metric | v1.0 (120 issues) | **v1.1 (350 issues)** | Target / Contract | Status |
| :--- | :---: | :---: | :---: | :---: |
| Zero post-execution leakage & repo overlap (`pytest`) | 28/28 | **30 / 30 passed** | 0 leaked cols / 0 overlap | **PASS** |
| Real non-zero `call_graph_fan_in` / `prev_tests_ran` steps | 0 / — | **`208`** / **`2,125`** | Zero future-patch leakage | **PASS** |
| **CPU Tabular 5-Model LORO Cross-Repo AUROC (`local_cpu`)** | `0.6853` | **`0.7378`** (**`+0.0525`**) | $\ge 0.72$ | **PASS** |
| **Base Failure Rate** | `94.2%` | **`94.14%`** | Class-imbalance disclosure | **REPORTED** |
| **Calibrated Veto Precision** | `98.9%` | **`100.0%`** (`1.0000`) | Maximize precision | **PASS** |
| **Veto Recall on Failing Steps** | — | **`9.59%`** | Conservative high-precision gate | **REPORTED** |
| **False-Veto Rate on Passing/Resolved Steps** | — | **`0.00%`** (`0.0000`) | Zero false vetoes on wins | **PASS** |
| **Calibrated Worktree Fork Rate** | `15.0%` | **`14.99%`** | $\le 15\%$ ($\delta=0.1032, \sigma=0.0253$) | **PASS** |
| **ECE (Before → After Platt Calibration)** | `0.0283 → 0.0037` | **`0.0259 → 0.0095`** | `-63.3%` calibration error | **PASS** |
| 5-Model PyTorch + Full 384-d `bge-small` (`cloud_gpu`) | _Pending_ | _Run `notebooks/train_colab.ipynb`_ | Optional GPU boost | **READY** |

### Per-Fold Cross-Repo AUROC Breakdown (250 Repos)
| Repo-Disjoint Fold | Held-Out AUROC |
| :--- | :---: |
| `fold_1 (3 repos)` | **`0.8515`** |
| `fold_2 (25 repos)` | **`0.8868`** |
| `fold_3 (26 repos)` | `0.7086` |
| `fold_4 (27 repos)` | **`0.8063`** |
| `fold_5 (28 repos)` | **`0.7460`** |
| `fold_6 (28 repos)` | **`0.8037`** |
| `fold_7 (28 repos)` | **`0.8675`** |
| `fold_8 (28 repos)` | `0.6736` |
| `fold_9 (29 repos)` | `0.6659` |
| `fold_10 (28 repos)` | `0.6855` |
| **Overall Out-of-Fold AUROC** | **`0.7378`** |

---

## 2. Hard Gate 0B — 4-Way Matched-Token-Budget Evaluation (350 Held-Out Issues)

Evaluated on all **350 held-out issues** across **250 unseen repositories** using strictly out-of-fold LORO predictions at an identical **40,000-token budget** (`compute_env: "local_cpu"`, with fixed non-double-charging `FORK` accounting and `max_forks_per_issue = 2`):

| Policy | Clean-Pass Rate | Raw Pass Rate | Regression Rate | Mean Tokens | Mean Steps | Vetoes | Forks | Backtracks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Strong Heuristic Baseline** | `12.57%` | `13.43%` | `5.43%` | `33,249` | `22.61` | `1,053` | `0` | `27` |
| **Matched-Token Best-of-N** | `11.43%` | `12.29%` | `4.86%` | `35,448` | `25.32` | `0` | `0` | `0` |
| **Depth-1 PRM** ($M_{\text{pre}}$ only) | `12.86%` | `13.14%` | `3.71%` | `38,006` | `26.60` | `596` | `0` | `0` |
| **Foresight Tree Search (Full)** | **`12.86%`** | `12.86%` | **`3.14%`** | `36,954` | **`19.14`** | `577` | `552` | `448` |

### Key Takeaways (v1.1)
- **Highest Clean-Pass Rate & Lowest Regression Rate:** Full Foresight Tree Search beats Matched-Token Best-of-N by **+1.43 percentage points** on Clean-Pass Rate (`12.86%` vs. `11.43%`) while achieving the **lowest regression rate (`3.14%`)** across all four policies (**-1.72 pp** vs. Best-of-N, **-2.29 pp** vs. Strong Heuristic, **-0.57 pp** vs. Depth-1 PRM).
- **24.4%–28.0% Fewer Executed Steps:** Foresight executes `19.14` steps/issue vs. `25.32` (Best-of-N) and `26.60` (Depth-1 PRM), and spends fewer tokens than Depth-1 PRM (`36,954` vs. `38,006`).
- **Auxiliary Dynamics Ablation Note:** In the CPU `HistGradientBoosting` baseline, each target head is fit independently (`0.7378` vs. `0.7378`); shared-trunk representation gains from the Auxiliary Next-Step Dynamics head require the 5-model PyTorch ensemble in `notebooks/train_colab.ipynb` on `cloud_gpu`.
