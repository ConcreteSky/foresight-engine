# Deep Error Analysis & Failure-Mode Taxonomy

Computed strictly from **43,943** real Leave-Repos-Out (LORO) out-of-fold step predictions across **250** unseen Python repositories (`nebius/SWE-agent-trajectories`, `compute_env: local_cpu`).

---

## 1. Calibration Quality (Before vs. After LORO Platt Calibration)

| Metric | Uncalibrated $1 - \hat{p}_{\text{pass}}$ | Post-LORO Calibrated Risk | Change |
| :--- | :---: | :---: | :---: |
| **Expected Calibration Error (ECE)** | `0.0131` | `0.0064` | `-0.0067` |
| **Brier Score** | `0.0544` | `0.0541` | `-0.0003` |
| **Overall Cross-Repo AUROC** | `0.6939` | `0.6939` | Rank-preserving |
| **Tuned Veto Precision / Fork Rate** | — | **`98.7%`** / **`15.0%`** | $\delta_{\text{veto}}=0.0455, \sigma_{\text{fork}}=0.0222$ |

---

## 2. Failure-Mode Taxonomy

### False Positives (Resolved Steps Falsely Flagged High-Risk)
| Failure Category | Step Count |
| :--- | :---: |
| Cross-repo test-runner variance (unparsed test output) | `2287` |
| Early-stage exploratory edit before repro test stabilization | `162` |
| Iterative debugging on target file flagged as thrashing | `107` |

### False Negatives (Silent Regression or Unverified Failure Slipping Past $M_{\text{pre}}$)
| Failure Category | Step Count |
| :--- | :---: |
| Cross-repo test-runner variance (missing local test signal) | `3` |
| Dynamic/reflection calls invisible to static AST fan-in | `2` |

---

## 3. Top 10 Held-Out False Positives (Distinct Issues)

| # | Instance ID | Repo | Step | $\hat{p}_{\text{pass}}$ | Raw Risk | Src/Test Lines | Fan-In | Root Cause Category |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `joke2k__django-environ-325` | `joke2k/django-environ` | 35 | `0.002` | `0.998` | 4/0 | 0 | Iterative debugging on target file flagged as thrashing |
| 2 | `gibsramen__evident-23` | `gibsramen/evident` | 36 | `0.003` | `0.997` | 13/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 3 | `bids-standard__pybids-611` | `bids-standard/pybids` | 30 | `0.005` | `0.995` | 22/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 4 | `auth0__auth0-python-500` | `auth0/auth0-python` | 33 | `0.006` | `0.994` | 5/0 | 0 | Iterative debugging on target file flagged as thrashing |
| 5 | `joke2k__faker-828` | `joke2k/faker` | 28 | `0.008` | `0.992` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 6 | `ppizarror__pygame-menu-357` | `ppizarror/pygame-menu` | 28 | `0.008` | `0.992` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 7 | `NCAS-CMS__cfdm-158` | `NCAS-CMS/cfdm` | 28 | `0.009` | `0.992` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 8 | `eEcoLiDAR__laserchicken-135` | `eEcoLiDAR/laserchicken` | 37 | `0.009` | `0.991` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 9 | `iterative__dvc-5785` | `iterative/dvc` | 15 | `0.010` | `0.990` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 10 | `drvinceknight__nbchkr-14` | `drvinceknight/nbchkr` | 16 | `0.010` | `0.990` | 20/0 | 0 | Iterative debugging on target file flagged as thrashing |

## 4. Top 10 Held-Out False Negatives (Distinct Issues)

| # | Instance ID | Repo | Step | $\hat{p}_{\text{pass}}$ | Raw Risk | Step Frac | Fan-In | Root Cause Category |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `iterative__dvc-4415` | `iterative/dvc` | 8 | `0.603` | `0.397` | `0.27` | 11 | Cross-repo test-runner variance (missing local test signal) |
| 2 | `cookiecutter__cookiecutter-839` | `cookiecutter/cookiecutter` | 14 | `0.571` | `0.429` | `0.47` | 0 | Dynamic/reflection calls invisible to static AST fan-in |
| 3 | `betodealmeida__shillelagh-340` | `betodealmeida/shillelagh` | 9 | `0.569` | `0.431` | `0.30` | 0 | Dynamic/reflection calls invisible to static AST fan-in |
| 4 | `google__mobly-311` | `google/mobly` | 6 | `0.525` | `0.475` | `0.20` | 8 | Cross-repo test-runner variance (missing local test signal) |

---

## 5. Per-Repository Cross-Repo Generalization (Mixed-Outcome Repos)

| Repository | Evaluated Steps | Failure Rate | Unseen-Repo AUROC |
| :--- | :---: | :---: | :---: |
| `tobymao/sqlglot` | `1299` | `99.5%` | **`0.9094`** |
| `duo-labs/parliament` | `70` | `71.4%` | **`0.8470`** |
| `stfc/PSyclone` | `184` | `95.1%` | **`0.8117`** |
| `geomet/geomet` | `118` | `56.8%` | **`0.8107`** |
| `mkdocs/mkdocs` | `387` | `96.9%` | **`0.8026`** |
| `docker/docker-py` | `275` | `75.3%` | **`0.7967`** |
| `reata/sqllineage` | `438` | `96.8%` | **`0.7902`** |
| `ameily/cincoconfig` | `276` | `94.6%` | **`0.7792`** |
| `celery/billiard` | `79` | `60.8%` | **`0.7712`** |
| `oasis-open/cti-python-stix2` | `356` | `82.0%` | **`0.7699`** |
| `iamjackg/md2cf` | `140` | `82.1%` | **`0.7483`** |
| `joke2k/faker` | `202` | `69.3%` | **`0.7360`** |
| `joke2k/django-environ` | `353` | `69.7%` | **`0.7278`** |
| `hugovk/pypistats` | `79` | `69.6%` | **`0.7239`** |
| `streamlink/streamlink` | `164` | `50.6%` | **`0.7084`** |
| `ftao/python-ifcfg` | `29` | `20.7%` | **`0.7029`** |
| `Azure/msrest-for-python` | `95` | `83.2%` | **`0.7021`** |
| `cunybpl/isdparser` | `99` | `80.8%` | **`0.7013`** |
| `NCAS-CMS/cfdm` | `174` | `66.1%` | **`0.6820`** |
| `networkx/networkx` | `237` | `78.9%` | **`0.6801`** |
| `andialbrecht/sqlparse` | `207` | `87.9%` | **`0.6753`** |
| `pydicom/pydicom` | `112` | `87.5%` | **`0.6746`** |
| `wireservice/csvkit` | `108` | `81.5%` | **`0.6693`** |
| `microsoft/electionguard-python` | `211` | `87.2%` | **`0.6666`** |
| `bids-standard/pybids` | `110` | `52.7%` | **`0.6441`** |
| `auth0/auth0-python` | `273` | `63.0%` | **`0.6434`** |
| `ppizarror/pygame-menu` | `176` | `59.7%` | **`0.6366`** |
| `sqlfluff/sqlfluff` | `332` | `86.5%` | **`0.6358`** |
| `gibsramen/evident` | `115` | `56.5%` | **`0.6242`** |
| `pydantic/pydantic` | `912` | `97.5%` | **`0.6163`** |
| `adbar/simplemma` | `97` | `79.4%` | **`0.6123`** |
| `bihealth/biomedsheets` | `97` | `83.5%` | **`0.6107`** |
| `deardurham/ciprs-reader` | `154` | `60.4%` | **`0.6043`** |
| `tianocore/edk2-pytool-extensions` | `78` | `96.2%` | **`0.5867`** |
| `geopandas/geopandas` | `403` | `70.5%` | **`0.5859`** |
| `fair-workflows/nanopub` | `75` | `56.0%` | **`0.5812`** |
| `python-visualization/folium` | `79` | `35.4%` | **`0.5798`** |
| `johnsyweb/python_sparse_list` | `54` | `48.1%` | **`0.5714`** |
| `tempoCollaboration/OQuPy` | `95` | `55.8%` | **`0.5705`** |
| `iterative/dvc` | `4306` | `99.3%` | **`0.5657`** |
| `ithaka/apiron` | `147` | `59.9%` | **`0.5537`** |
| `Erotemic/ubelt` | `83` | `77.1%` | **`0.5535`** |
| `drvinceknight/nbchkr` | `95` | `43.2%` | **`0.5404`** |
| `eEcoLiDAR/laserchicken` | `119` | `50.4%` | **`0.5131`** |
| `googleapis/python-api-core` | `85` | `68.2%` | **`0.5128`** |
| `package-url/packageurl-python` | `83` | `13.2%` | **`0.4924`** |
| `pydata/pydata-google-auth` | `52` | `30.8%` | **`0.4826`** |
| `ttu/ruuvitag-sensor` | `56` | `91.1%` | **`0.4824`** |
| `MicroPyramid/forex-python` | `57` | `59.7%` | **`0.4668`** |
| `d3dave/cough` | `69` | `89.9%` | **`0.4551`** |
| `python-control/python-control` | `62` | `59.7%` | **`0.4481`** |
| `simonsobs/ocs` | `74` | `51.3%` | **`0.4430`** |
| `astarte-platform/astarte-device-sdk-python` | `36` | `47.2%` | **`0.4133`** |
| `lucidsushi/gs_pip_install` | `67` | `26.9%` | **`0.4104`** |
| `hynek/argon2-cffi` | `77` | `18.2%` | **`0.3878`** |
| `Melevir/cognitive_complexity` | `97` | `75.3%` | **`0.3559`** |
| `konradhalas/dacite` | `74` | `25.7%` | **`0.3359`** |
| `UC-Davis-molecular-computing/scadnano-python-package` | `102` | `60.8%` | **`0.3143`** |
| `asottile/yesqa` | `55` | `89.1%` | **`0.3027`** |
| `marshmallow-code/apispec` | `46` | `65.2%` | **`0.2094`** |
| `pyupio/changelogs` | `57` | `21.1%` | **`0.1574`** |
| `rapidpro/rapidpro-python` | `58` | `10.3%` | **`0.0801`** |
| `jmcnamara/XlsxWriter` | `64` | `21.9%` | **`0.0700`** |
| `pappasam/toml-sort` | `53` | `11.3%` | **`0.0638`** |
| `tehmaze/ansi` | `52` | `13.5%` | **`0.0635`** |
| `mherrmann/gitignore_parser` | `51` | `27.5%` | **`0.0251`** |

### Diagnostic Takeaways
1. **Static AST blind spots drive False Negatives:** Many slipped failures have `call_graph_fan_in == 0` because Python plugins, CLI dispatchers, and reflection/dynamic imports hide call edges from static AST traversal.
2. **Test-runner output variance drives False Positives:** Repositories using custom test harnesses or verbose logs without standard `N passed` summaries register `prev_test_pass_rate = 0.0`, causing $M_{\text{pre}}$ to over-penalize healthy edits.
3. **High-signal repositories vs. domain shift:** Compact, idiomatic Python libraries generalize strongly (`AUROC > 0.75`), while large multi-backend repos (`iterative/dvc`) exhibit severe covariate shift without dense semantic code embeddings (`notebooks/train_colab.ipynb`).
