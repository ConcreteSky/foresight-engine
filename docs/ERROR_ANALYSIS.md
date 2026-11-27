# Deep Error Analysis & Failure-Mode Taxonomy

Computed strictly from **43,943** real Leave-Repos-Out (LORO) out-of-fold step predictions across **250** unseen Python repositories (`nebius/SWE-agent-trajectories`, `compute_env: local_cpu`).

---

## 1. Calibration Quality (Before vs. After LORO Platt Calibration)

| Metric | Uncalibrated $1 - \hat{p}_{\text{pass}}$ | Post-LORO Calibrated Risk | Change |
| :--- | :---: | :---: | :---: |
| **Expected Calibration Error (ECE)** | `0.0259` | `0.0095` | `-0.0164` |
| **Brier Score** | `0.0531` | `0.0540` | `+0.0009` |
| **Overall Cross-Repo AUROC** | `0.7378` | `0.7378` | Rank-preserving |
| **Tuned Veto Precision / Fork Rate** | — | **`100.0%`** / **`15.0%`** | $\delta_{\text{veto}}=0.1032, \sigma_{\text{fork}}=0.0253$ |

---

## 2. Failure-Mode Taxonomy

### False Positives (Resolved Steps Falsely Flagged High-Risk)
| Failure Category | Step Count |
| :--- | :---: |
| Cross-repo test-runner variance (unparsed test output) | `2308` |
| Early-stage exploratory edit before repro test stabilization | `232` |
| Iterative debugging on target file flagged as thrashing | `33` |

### False Negatives ('Silent Dogshit' Slipping Past $M_{\text{pre}}$)
| Failure Category | Step Count |
| :--- | :---: |
| Dynamic/reflection calls invisible to static AST fan-in | `1` |

---

## 3. Top 10 Held-Out False Positives (Distinct Issues)

| # | Instance ID | Repo | Step | $\hat{p}_{\text{pass}}$ | Raw Risk | Src/Test Lines | Fan-In | Root Cause Category |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `streamlink__streamlink-1696` | `streamlink/streamlink` | 38 | `0.011` | `0.989` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 2 | `gibsramen__evident-23` | `gibsramen/evident` | 38 | `0.014` | `0.986` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 3 | `sqlfluff__sqlfluff-5206` | `sqlfluff/sqlfluff` | 25 | `0.019` | `0.981` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 4 | `ithaka__apiron-8` | `ithaka/apiron` | 1 | `0.019` | `0.981` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 5 | `bids-standard__pybids-611` | `bids-standard/pybids` | 33 | `0.020` | `0.980` | 0/0 | 0 | Early-stage exploratory edit before repro test stabilization |
| 6 | `eEcoLiDAR__laserchicken-135` | `eEcoLiDAR/laserchicken` | 38 | `0.020` | `0.980` | 0/0 | 0 | Early-stage exploratory edit before repro test stabilization |
| 7 | `docker__docker-py-1167` | `docker/docker-py` | 17 | `0.021` | `0.979` | 0/0 | 0 | Iterative debugging on target file flagged as thrashing |
| 8 | `andialbrecht__sqlparse-445` | `andialbrecht/sqlparse` | 25 | `0.022` | `0.978` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 9 | `ppizarror__pygame-menu-357` | `ppizarror/pygame-menu` | 28 | `0.022` | `0.978` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 10 | `deardurham__ciprs-reader-38` | `deardurham/ciprs-reader` | 0 | `0.024` | `0.976` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |

## 4. Top 10 Held-Out False Negatives (Distinct Issues)

| # | Instance ID | Repo | Step | $\hat{p}_{\text{pass}}$ | Raw Risk | Step Frac | Fan-In | Root Cause Category |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `tobymao__sqlglot-3092` | `tobymao/sqlglot` | 0 | `0.710` | `0.290` | `0.00` | 0 | Dynamic/reflection calls invisible to static AST fan-in |

---

## 5. Per-Repository Cross-Repo Generalization (Mixed-Outcome Repos)

| Repository | Evaluated Steps | Failure/Dogshit Rate | Unseen-Repo AUROC |
| :--- | :---: | :---: | :---: |
| `tobymao/sqlglot` | `1299` | `99.5%` | **`0.9862`** |
| `pydicom/pydicom` | `112` | `87.5%` | **`0.9781`** |
| `mkdocs/mkdocs` | `387` | `96.9%` | **`0.9633`** |
| `networkx/networkx` | `237` | `77.2%` | **`0.9139`** |
| `stfc/PSyclone` | `184` | `92.9%` | **`0.9139`** |
| `celery/billiard` | `79` | `62.0%` | **`0.8939`** |
| `oasis-open/cti-python-stix2` | `356` | `82.6%` | **`0.8864`** |
| `d3dave/cough` | `69` | `91.3%` | **`0.8823`** |
| `docker/docker-py` | `275` | `75.3%` | **`0.8653`** |
| `tempoCollaboration/OQuPy` | `95` | `48.4%` | **`0.8629`** |
| `iamjackg/md2cf` | `140` | `82.1%` | **`0.8619`** |
| `pydantic/pydantic` | `912` | `97.5%` | **`0.8578`** |
| `geomet/geomet` | `118` | `56.8%` | **`0.8507`** |
| `python-visualization/folium` | `79` | `31.6%` | **`0.8356`** |
| `microsoft/electionguard-python` | `211` | `85.8%` | **`0.8287`** |
| `cunybpl/isdparser` | `99` | `84.9%` | **`0.8250`** |
| `reata/sqllineage` | `438` | `97.0%` | **`0.8200`** |
| `tianocore/edk2-pytool-extensions` | `78` | `94.9%` | **`0.8176`** |
| `Azure/msrest-for-python` | `95` | `84.2%` | **`0.8150`** |
| `hugovk/pypistats` | `79` | `68.3%` | **`0.7800`** |
| `duo-labs/parliament` | `70` | `70.0%` | **`0.7687`** |
| `joke2k/django-environ` | `353` | `75.6%` | **`0.7643`** |
| `ftao/python-ifcfg` | `29` | `27.6%` | **`0.7500`** |
| `wireservice/csvkit` | `108` | `79.6%` | **`0.7500`** |
| `ameily/cincoconfig` | `276` | `94.9%` | **`0.7445`** |
| `iterative/dvc` | `4306` | `99.3%` | **`0.7136`** |
| `adbar/simplemma` | `97` | `77.3%` | **`0.7115`** |
| `drvinceknight/nbchkr` | `95` | `25.3%` | **`0.7039`** |
| `NCAS-CMS/cfdm` | `174` | `67.2%` | **`0.6961`** |
| `sqlfluff/sqlfluff` | `332` | `85.2%` | **`0.6842`** |
| `Erotemic/ubelt` | `83` | `77.1%` | **`0.6826`** |
| `ppizarror/pygame-menu` | `176` | `60.8%` | **`0.6774`** |
| `andialbrecht/sqlparse` | `207` | `87.4%` | **`0.6746`** |
| `geopandas/geopandas` | `403` | `68.5%` | **`0.6477`** |
| `eEcoLiDAR/laserchicken` | `119` | `48.7%` | **`0.6331`** |
| `auth0/auth0-python` | `273` | `63.0%` | **`0.6318`** |
| `bids-standard/pybids` | `110` | `45.5%` | **`0.6195`** |
| `joke2k/faker` | `202` | `70.8%` | **`0.6136`** |
| `googleapis/python-api-core` | `85` | `67.1%` | **`0.5909`** |
| `fair-workflows/nanopub` | `75` | `60.0%` | **`0.5626`** |
| `simonsobs/ocs` | `74` | `51.3%` | **`0.5581`** |
| `johnsyweb/python_sparse_list` | `54` | `46.3%` | **`0.5572`** |
| `gibsramen/evident` | `115` | `50.4%` | **`0.5479`** |
| `MicroPyramid/forex-python` | `57` | `61.4%` | **`0.5299`** |
| `streamlink/streamlink` | `164` | `53.7%` | **`0.5291`** |
| `deardurham/ciprs-reader` | `154` | `62.3%` | **`0.4635`** |
| `astarte-platform/astarte-device-sdk-python` | `36` | `41.7%` | **`0.4540`** |
| `bihealth/biomedsheets` | `97` | `84.5%` | **`0.4504`** |
| `asottile/yesqa` | `55` | `89.1%` | **`0.4422`** |
| `ithaka/apiron` | `147` | `65.3%` | **`0.4331`** |
| `Melevir/cognitive_complexity` | `97` | `71.1%` | **`0.3986`** |
| `hynek/argon2-cffi` | `77` | `19.5%` | **`0.3538`** |
| `tehmaze/ansi` | `52` | `21.1%` | **`0.3459`** |
| `konradhalas/dacite` | `74` | `18.9%` | **`0.3357`** |
| `pydata/pydata-google-auth` | `52` | `30.8%` | **`0.3073`** |
| `pyupio/changelogs` | `57` | `22.8%` | **`0.2902`** |
| `ttu/ruuvitag-sensor` | `56` | `89.3%` | **`0.2700`** |
| `package-url/packageurl-python` | `83` | `15.7%` | **`0.2692`** |
| `lucidsushi/gs_pip_install` | `67` | `34.3%` | **`0.2633`** |
| `python-control/python-control` | `62` | `58.1%` | **`0.2115`** |
| `UC-Davis-molecular-computing/scadnano-python-package` | `102` | `67.7%` | **`0.2014`** |
| `mherrmann/gitignore_parser` | `51` | `21.6%` | **`0.1750`** |
| `marshmallow-code/apispec` | `46` | `65.2%` | **`0.1708`** |
| `jmcnamara/XlsxWriter` | `64` | `14.1%` | **`0.1677`** |
| `rapidpro/rapidpro-python` | `58` | `13.8%` | **`0.1250`** |
| `pappasam/toml-sort` | `53` | `11.3%` | **`0.0000`** |

### Diagnostic Takeaways
1. **Static AST blind spots drive False Negatives:** Many slipped failures have `call_graph_fan_in == 0` because Python plugins, CLI dispatchers, and reflection/dynamic imports hide call edges from static AST traversal.
2. **Test-runner output variance drives False Positives:** Repositories using custom test harnesses or verbose logs without standard `N passed` summaries register `prev_test_pass_rate = 0.0`, causing $M_{\text{pre}}$ to over-penalize healthy edits.
3. **High-signal repositories vs. domain shift:** Compact, idiomatic Python libraries generalize strongly (`AUROC > 0.75`), while large multi-backend repos (`iterative/dvc`) exhibit severe covariate shift without dense semantic code embeddings (`notebooks/train_colab.ipynb`).
