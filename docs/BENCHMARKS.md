# Benchmarks & Evaluation Report

All metrics below come strictly from real streamed trajectories (`nebius/SWE-agent-trajectories`: **684 trajectories**, **120 issues**, **94 distinct Python repositories**, **15,357 step records**) evaluated under strict repo-disjoint 10-fold Leave-Repos-Out (`GroupKFold` by `repo`) cross-validation on `local_cpu`. Zero synthetic, smoothed, or placeholder numbers are used.

---

## 1. Hard Gate 0A — Zero-Leakage & Cross-Repo LORO Calibration

| Check / Metric | Result | Target / Contract | Status |
| :--- | :---: | :---: | :---: |
| Zero post-execution leakage in $M_{\text{pre}}$ (`pytest`) | **28 / 28 passed** | 0 leaked columns | **PASS** |
| Zero same-repo fold overlap (`build_loro_folds`) | **0 overlap across 94 repos** | Strictly repo-disjoint | **PASS** |
| Cached AST incremental equivalence & broken-syntax resilience | **Verified** (`0.83 ms` incremental) | No crashes on `SyntaxError` | **PASS** |
| CPU Tabular 5-Model Ensemble Cross-Repo AUROC (`local_cpu`) | **`0.6853`** | $\ge 0.72$ | **BELOW TARGET (-0.0347)** |
| LORO Calibrated Veto Precision ($\delta_{\text{veto}}=0.1062, \sigma_{\text{fork}}=0.0391$) | **`98.9%`** (`0.9890`) | Maximize precision | **PASS** |
| Calibrated Worktree Fork Rate | **`15.0%`** (`0.1500`) | $\le 15\%$ | **PASS** |
| Selective Risk (10% → 100% coverage) | **`2.08%` → `6.69%`** | Monotonic risk reduction | **PASS** |
| 5-Model PyTorch + Frozen `bge-small` Ensemble (`cloud_gpu`) | _Run `notebooks/train_colab.ipynb`_ | $\ge 0.72$ | **PENDING COLAB PRO** |

### Per-Fold Cross-Repo AUROC Breakdown (94 Repos)
| Repo-Disjoint Fold | Held-Out AUROC |
| :--- | :---: |
| `iterative/dvc` (11 issues, 66 rollouts) | `0.4860` |
| `fold_2 (9 repos)` | `0.6039` |
| `fold_3 (9 repos)` | `0.7968` |
| `fold_4 (10 repos)` | `0.8097` |
| `fold_5 (10 repos)` | `0.6815` |
| `fold_6 (11 repos)` | `0.6737` |
| `fold_7 (11 repos)` | `0.6369` |
| `fold_8 (11 repos)` | `0.7310` |
| `fold_9 (11 repos)` | `0.7819` |
| `fold_10 (11 repos)` | `0.7352` |
| **Overall Out-of-Fold AUROC** | **`0.6853`** |

**Honest Root-Cause Analysis (Why CPU Tabular AUROC is `0.6853` vs. `0.72` target):**
1. Five of the ten repo-disjoint folds already exceed `0.72` (up to `0.8097`), but large domain-shifted repositories (`iterative/dvc` at `0.4860`) pull the global average down when only static scalar AST/diff features are used without dense semantic code embeddings.
2. In the CPU tabular baseline (`HistGradientBoosting`), each output head is fit as an independent tree ensemble, so toggling the Auxiliary Next-Step Dynamics head yields identical `0.6853` AUROC (`with_aux` vs. `no_aux`). Shared-trunk representation gains from Auxiliary Dynamics require the 5-model PyTorch `NeuralPRMEnsemble` + frozen `BAAI/bge-small-en-v1.5` embeddings in `notebooks/train_colab.ipynb` on `cloud_gpu`.

---

## 2. Hard Gate 0B — 4-Way Matched-Token-Budget Evaluation (120 Held-Out Issues)

Evaluated on all **120 held-out issues** across **94 unseen repositories** using strictly out-of-fold LORO predictions at an identical **40,000-token budget** (`compute_env: "local_cpu"`):

| Policy | Clean-Pass Rate | Raw Pass Rate | Regression Rate | Mean Tokens | Mean Steps | Vetoes | Forks | Backtracks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Strong Heuristic Baseline** | `5.00%` | `13.33%` | `47.50%` | `23,272` | `15.12` | `448` | `0` | `23` |
| **Matched-Token Best-of-N** | `5.83%` | `13.33%` | `57.50%` | `36,540` | `26.10` | `0` | `0` | `0` |
| **Depth-1 PRM** ($M_{\text{pre}}$ only) | `5.00%` | `11.67%` | `49.17%` | `36,930` | `25.64` | `275` | `0` | `0` |
| **Foresight Tree Search (Full)** | **`5.83%`** | `11.67%` | **`44.17%`** | `37,667` | **`13.97`** | `131` | `395` | `119` |

### Key Takeaways
- **Lowest Regression Rate:** Full Foresight Tree Search reduces test regressions by **-13.33 percentage points** compared to Matched-Token Best-of-N (`44.17%` vs. `57.50%`) and **-5.00 pp** vs. Depth-1 PRM (`49.17%`), while matching Best-of-N Clean-Pass Rate (`5.83%`).
- **46.5% Fewer Executed Steps:** Foresight executes `13.97` steps/issue vs. `26.10` for Best-of-N by vetoing low-value edits and backtracking early when viability collapses.
- **Hard Gate 0B Engineering Guarantees:** Verified by `pytest` — additive $V_{\text{retry}}$ monotonicity on negative values, zero infinite backtrack loops ($n_{\text{fail}} \le 2$), and isolated `git worktree` execution without editable-install collisions.
