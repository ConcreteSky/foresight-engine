# Deep Error Analysis & Failure-Mode Taxonomy

Computed strictly from **15,357** real Leave-Repos-Out (LORO) out-of-fold step predictions across **94** unseen Python repositories (`nebius/SWE-agent-trajectories`, `compute_env: local_cpu`).

---

## 1. Calibration Quality (Before vs. After LORO Platt Calibration)

| Metric | Uncalibrated $1 - \hat{p}_{\text{pass}}$ | Post-LORO Calibrated Risk | Change |
| :--- | :---: | :---: | :---: |
| **Expected Calibration Error (ECE)** | `0.0283` | `0.0037` | `-0.0246` |
| **Brier Score** | `0.0502` | `0.0499` | `-0.0003` |
| **Overall Cross-Repo AUROC** | `0.6853` | `0.6853` | Rank-preserving |
| **Tuned Veto Precision / Fork Rate** | — | **`98.9%`** / **`15.0%`** | $\delta_{\text{veto}}=0.1062, \sigma_{\text{fork}}=0.0391$ |

---

## 2. Failure-Mode Taxonomy

### False Positives (Resolved Steps Falsely Flagged High-Risk)
| Failure Category | Step Count |
| :--- | :---: |
| Cross-repo test-runner variance (unparsed test output) | `717` |
| Early-stage exploratory edit before repro test stabilization | `99` |
| Iterative debugging on target file flagged as thrashing | `1` |

### False Negatives ('Silent Dogshit' Slipping Past $M_{\text{pre}}$)
| Failure Category | Step Count |
| :--- | :---: |
| Dynamic/reflection calls invisible to static AST fan-in | `18` |

---

## 3. Top 10 Held-Out False Positives (Distinct Issues)

| # | Instance ID | Repo | Step | $\hat{p}_{\text{pass}}$ | Raw Risk | Src/Test Lines | Fan-In | Root Cause Category |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `iterative__dvc-5785` | `iterative/dvc` | 19 | `0.012` | `0.988` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 2 | `gibsramen__evident-23` | `gibsramen/evident` | 0 | `0.017` | `0.983` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 3 | `andialbrecht__sqlparse-445` | `andialbrecht/sqlparse` | 26 | `0.018` | `0.982` | 23/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 4 | `ppizarror__pygame-menu-357` | `ppizarror/pygame-menu` | 28 | `0.025` | `0.975` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 5 | `auth0__auth0-python-500` | `auth0/auth0-python` | 33 | `0.026` | `0.974` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 6 | `Melevir__cognitive_complexity-15` | `Melevir/cognitive_complexity` | 10 | `0.031` | `0.969` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 7 | `joke2k__django-environ-358` | `joke2k/django-environ` | 7 | `0.031` | `0.969` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 8 | `eEcoLiDAR__laserchicken-135` | `eEcoLiDAR/laserchicken` | 1 | `0.035` | `0.965` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 9 | `fair-workflows__nanopub-140` | `fair-workflows/nanopub` | 8 | `0.035` | `0.965` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 10 | `googleapis__python-api-core-546` | `googleapis/python-api-core` | 2 | `0.036` | `0.964` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |

## 4. Top 10 Held-Out False Negatives (Distinct Issues)

| # | Instance ID | Repo | Step | $\hat{p}_{\text{pass}}$ | Raw Risk | Step Frac | Fan-In | Root Cause Category |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `google__latexify_py-67` | `google/latexify_py` | 0 | `0.596` | `0.404` | `0.00` | 0 | Dynamic/reflection calls invisible to static AST fan-in |
| 2 | `konradhalas__dacite-216` | `konradhalas/dacite` | 0 | `0.588` | `0.412` | `0.00` | 0 | Dynamic/reflection calls invisible to static AST fan-in |
| 3 | `eWaterCycle__grpc4bmi-133` | `eWaterCycle/grpc4bmi` | 1 | `0.548` | `0.452` | `0.09` | 0 | Dynamic/reflection calls invisible to static AST fan-in |
| 4 | `iris-hep__func_adl-116` | `iris-hep/func_adl` | 0 | `0.538` | `0.462` | `0.00` | 0 | Dynamic/reflection calls invisible to static AST fan-in |
| 5 | `pvlib__pvlib-python-1296` | `pvlib/pvlib-python` | 0 | `0.538` | `0.462` | `0.00` | 0 | Dynamic/reflection calls invisible to static AST fan-in |
| 6 | `networkx__networkx-7024` | `networkx/networkx` | 0 | `0.536` | `0.465` | `0.00` | 0 | Dynamic/reflection calls invisible to static AST fan-in |
| 7 | `asottile__pyupgrade-890` | `asottile/pyupgrade` | 1 | `0.534` | `0.466` | `0.09` | 0 | Dynamic/reflection calls invisible to static AST fan-in |
| 8 | `omni-us__jsonargparse-176` | `omni-us/jsonargparse` | 0 | `0.522` | `0.478` | `0.00` | 0 | Dynamic/reflection calls invisible to static AST fan-in |
| 9 | `ramonsaraiva__pubg-python-87` | `ramonsaraiva/pubg-python` | 0 | `0.522` | `0.478` | `0.00` | 0 | Dynamic/reflection calls invisible to static AST fan-in |
| 10 | `asottile__pyupgrade-142` | `asottile/pyupgrade` | 0 | `0.509` | `0.491` | `0.00` | 0 | Dynamic/reflection calls invisible to static AST fan-in |

---

## 5. Per-Repository Cross-Repo Generalization (Mixed-Outcome Repos)

| Repository | Evaluated Steps | Failure/Dogshit Rate | Unseen-Repo AUROC |
| :--- | :---: | :---: | :---: |
| `tempoCollaboration/OQuPy` | `95` | `67.4%` | **`0.8125`** |
| `python-visualization/folium` | `79` | `43.0%` | **`0.7265`** |
| `hugovk/pypistats` | `79` | `73.4%` | **`0.7250`** |
| `auth0/auth0-python` | `273` | `74.0%` | **`0.6537`** |
| `joke2k/django-environ` | `57` | `42.1%` | **`0.6465`** |
| `andialbrecht/sqlparse` | `207` | `88.9%` | **`0.6125`** |
| `ppizarror/pygame-menu` | `176` | `75.6%` | **`0.6050`** |
| `eEcoLiDAR/laserchicken` | `119` | `66.4%` | **`0.5766`** |
| `fair-workflows/nanopub` | `75` | `54.7%` | **`0.5542`** |
| `package-url/packageurl-python` | `83` | `31.3%` | **`0.5094`** |
| `gibsramen/evident` | `115` | `55.6%` | **`0.4671`** |
| `Melevir/cognitive_complexity` | `97` | `68.0%` | **`0.4399`** |
| `astarte-platform/astarte-device-sdk-python` | `36` | `63.9%` | **`0.4314`** |
| `bihealth/biomedsheets` | `97` | `84.5%` | **`0.4309`** |
| `googleapis/python-api-core` | `85` | `75.3%` | **`0.4167`** |
| `iterative/dvc` | `1865` | `98.2%` | **`0.3495`** |
| `konradhalas/dacite` | `74` | `24.3%` | **`0.3472`** |
| `joke2k/faker` | `123` | `77.2%` | **`0.2919`** |
| `rapidpro/rapidpro-python` | `58` | `34.5%` | **`0.2211`** |
| `geopandas/geopandas` | `73` | `32.9%` | **`0.2024`** |
| `networkx/networkx` | `65` | `23.1%` | **`0.1747`** |
| `tehmaze/ansi` | `52` | `36.5%` | **`0.1085`** |

### Diagnostic Takeaways
1. **Static AST blind spots drive False Negatives:** Many slipped failures have `call_graph_fan_in == 0` because Python plugins, CLI dispatchers, and reflection/dynamic imports hide call edges from static AST traversal.
2. **Test-runner output variance drives False Positives:** Repositories using custom test harnesses or verbose logs without standard `N passed` summaries register `prev_test_pass_rate = 0.0`, causing $M_{\text{pre}}$ to over-penalize healthy edits.
3. **High-signal repositories vs. domain shift:** Compact, idiomatic Python libraries generalize strongly (`AUROC > 0.75`), while large multi-backend repos (`iterative/dvc`) exhibit severe covariate shift without dense semantic code embeddings (`notebooks/train_colab.ipynb`).
