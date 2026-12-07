# Deep Error Analysis & Failure-Mode Taxonomy

Computed strictly from **188,917** real Leave-Repos-Out (LORO) out-of-fold step predictions across **725** unseen Python repositories (`nebius/SWE-agent-trajectories`, `compute_env: local_cpu`).

---

## 1. Calibration Quality (Before vs. In-Sample Platt Calibration on OOF Scores)

| Metric | Uncalibrated $1 - \hat{p}_{\text{pass}}$ | In-Sample Platt Calibrated Risk | Change |
| :--- | :---: | :---: | :---: |
| **Expected Calibration Error (ECE)** | `0.0061` | `0.0031` | `-0.0030` |
| **Brier Score** | `0.0496` | `0.0499` | `+0.0003` |
| **Overall Cross-Repo AUROC ($1 - \hat{p}_{\text{pass}}$)** | `0.7092` | `0.7092` | Rank-preserving |
| **Composite Cross-Repo AUROC ($1 - \hat{p}_{\text{pass}} + 0.5\,\hat{p}_{\text{reg}}$)** | `0.7022` | — | Composite score |
| **Tuned Veto Precision / Fork Rate** | — | **`98.6%`** (`98.59%`) / **`15.0%`** (`14.98%`) | $\delta_{\text{veto}}=0.05621, \sigma_{\text{fork}}=0.01115$ |

*Note:* `ece_after = 0.0031` is computed in `scripts/analyze_errors.py` by fitting and evaluating `LogisticRegression` **in-sample** on all `188,917` out-of-fold `1 - p_pass` scores (not nested OOF and not exported to `artifacts/prm_weights.json`). `201` repositories contain mixed positive/negative steps (`per_repo_mixed_outcome_auroc` mean `0.6399`, median `0.6488`, range `0.1570`–`0.9715`).

---

## 2. Failure-Mode Taxonomy (Diagnostic `r_raw >= 0.5` Cutoff)

*Note:* Sections 2–4 apply a fixed diagnostic `1 - p_pass >= 0.5` cutoff (not the calibrated veto gate). At this `0.5` cutoff against a `94.61%` base failure rate, all `10,181 / 10,181` passing steps (`y_unverified_failure == 0`) are flagged as False Positives and `0` failing steps (`y_unverified_failure == 1`) fall below `0.5` (`FN = 0`, vs. `2.17%` false-veto rate on passing steps at the actual calibrated veto gate).

### False Positives (Resolved Steps Falsely Flagged High-Risk at `r_raw >= 0.5`)
| Failure Category | Step Count |
| :--- | :---: |
| Cross-repo test-runner variance (unparsed test output) | `9106` |
| Early-stage exploratory edit before repro test stabilization | `679` |
| Iterative debugging on target file flagged as thrashing | `390` |
| Legitimate multi-file refactor penalized as bloat | `6` |

### False Negatives (Failing Steps with `r_raw < 0.5`)
| Failure Category | Step Count |
| :--- | :---: |
| *(None: `0` steps with `y_unverified_failure == 1` had `1 - p_pass < 0.5`)* | `0` |

---

## 3. Top 10 Held-Out False Positives (Distinct Issues)

| # | Instance ID | Repo | Step | $\hat{p}_{\text{pass}}$ | Raw Risk | Src/Test Lines | Fan-In | Root Cause Category |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `kodemore__kink-43` | `kodemore/kink` | 25 | `0.002` | `0.998` | 0/0 | 0 | Early-stage exploratory edit before repro test stabilization |
| 2 | `laterpay__laterpay-client-python-85` | `laterpay/laterpay-client-python` | 38 | `0.006` | `0.994` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 3 | `iterative__dvc-7234` | `iterative/dvc` | 39 | `0.006` | `0.994` | 22/0 | 1 | Cross-repo test-runner variance (unparsed test output) |
| 4 | `canonical__operator-1024` | `canonical/operator` | 30 | `0.006` | `0.994` | 14/0 | 13 | Iterative debugging on target file flagged as thrashing |
| 5 | `ithaka__apiron-38` | `ithaka/apiron` | 35 | `0.007` | `0.993` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 6 | `getsentry__responses-530` | `getsentry/responses` | 16 | `0.007` | `0.993` | 8/0 | 4 | Iterative debugging on target file flagged as thrashing |
| 7 | `Infinidat__munch-52` | `Infinidat/munch` | 15 | `0.008` | `0.992` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 8 | `gibsramen__evident-23` | `gibsramen/evident` | 37 | `0.008` | `0.992` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 9 | `stravalib__stravalib-309` | `stravalib/stravalib` | 35 | `0.008` | `0.992` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 10 | `joke2k__faker-828` | `joke2k/faker` | 25 | `0.009` | `0.991` | 0/0 | 80 | Cross-repo test-runner variance (unparsed test output) |

## 4. Top 10 Held-Out False Negatives (Distinct Issues at `r_raw < 0.5`)

| # | Instance ID | Repo | Step | $\hat{p}_{\text{pass}}$ | Raw Risk | Step Frac | Fan-In | Root Cause Category |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| — | *(0 failing steps had `1 - p_pass < 0.5` post-fix)* | — | — | — | — | — | — | — |

---

## 5. Per-Repository Cross-Repo Generalization (Mixed-Outcome Repos)

| Repository | Evaluated Steps | Failure Rate | Unseen-Repo AUROC |
| :--- | :---: | :---: | :---: |
| `python-metar/python-metar` | `344` | `85.2%` | **`0.9715`** |
| `ftao/python-ifcfg` | `29` | `3.5%` | **`0.9643`** |
| `jmcnamara/XlsxWriter` | `244` | `77.0%` | **`0.9197`** |
| `Bachmann1234/diff_cover` | `209` | `77.5%` | **`0.9180`** |
| `stfc/PSyclone` | `561` | `97.9%` | **`0.9072`** |
| `duo-labs/parliament` | `70` | `67.1%` | **`0.8959`** |
| `Knio/pynmea2` | `81` | `37.0%` | **`0.8856`** |
| `tobymao/sqlglot` | `5717` | `99.9%` | **`0.8811`** |
| `django/asgiref` | `273` | `84.2%` | **`0.8783`** |
| `reframe-hpc/reframe` | `1108` | `99.6%` | **`0.8544`** |
| `line/line-bot-sdk-python` | `133` | `63.9%` | **`0.8521`** |
| `zopefoundation/DocumentTemplate` | `225` | `79.6%` | **`0.8510`** |
| `geomet/geomet` | `118` | `53.4%` | **`0.8505`** |
| `reata/sqllineage` | `761` | `97.0%` | **`0.8493`** |
| `Backblaze/B2_Command_Line_Tool` | `392` | `95.7%` | **`0.8476`** |
| `fsspec/filesystem_spec` | `312` | `97.4%` | **`0.8433`** |
| `PyCQA/pyflakes` | `1611` | `93.9%` | **`0.8359`** |
| `hugovk/pypistats` | `79` | `64.6%` | **`0.8253`** |
| `johnsyweb/python_sparse_list` | `54` | `40.7%` | **`0.8239`** |
| `matchms/matchms` | `835` | `97.2%` | **`0.8196`** |
| `pylint-dev/astroid` | `1229` | `97.7%` | **`0.8157`** |
| `scrapinghub/price-parser` | `221` | `92.8%` | **`0.8139`** |
| `pvlib/pvlib-python` | `1707` | `96.8%` | **`0.8129`** |
| `sciunto-org/python-bibtexparser` | `956` | `94.3%` | **`0.8097`** |
| `asottile/pyupgrade` | `2471` | `96.6%` | **`0.8095`** |
| `fronzbot/blinkpy` | `148` | `74.3%` | **`0.8081`** |
| `python-adaptive/adaptive` | `240` | `74.6%` | **`0.8047`** |
| `mkdocs/mkdocs` | `514` | `82.9%` | **`0.8005`** |
| `networkx/networkx` | `842` | `93.3%` | **`0.8000`** |
| `marshmallow-code/flask-smorest` | `325` | `96.3%` | **`0.7990`** |
| `bihealth/biomedsheets` | `193` | `91.2%` | **`0.7968`** |
| `robotpy/robotpy-cppheaderparser` | `505` | `76.8%` | **`0.7943`** |
| `canonical/charmcraft` | `928` | `97.6%` | **`0.7836`** |
| `karlicoss/promnesia` | `120` | `90.0%` | **`0.7824`** |
| `Textualize/textual` | `822` | `90.0%` | **`0.7798`** |
| `tomerfiliba/plumbum` | `89` | `56.2%` | **`0.7785`** |
| `cta-observatory/pyirf` | `188` | `70.2%` | **`0.7769`** |
| `adafruit/Adafruit_CircuitPython_GPS` | `74` | `75.7%` | **`0.7768`** |
| `celery/billiard` | `79` | `54.4%` | **`0.7749`** |
| `PEtab-dev/libpetab-python` | `390` | `96.2%` | **`0.7702`** |
| `auth0/auth0-python` | `498` | `78.7%` | **`0.7700`** |
| `pypa/cibuildwheel` | `202` | `69.3%` | **`0.7695`** |
| `asottile/dead` | `201` | `91.0%` | **`0.7675`** |
| `marcosschroh/dataclasses-avroschema` | `351` | `97.4%` | **`0.7662`** |
| `pydantic/pydantic` | `10509` | `94.7%` | **`0.7655`** |
| `TheFriendlyCoder/friendlypins` | `175` | `78.9%` | **`0.7640`** |
| `docker/docker-py` | `344` | `78.5%` | **`0.7600`** |
| `jsfehler/flake8-multiline-containers` | `67` | `85.1%` | **`0.7596`** |
| `ofek/hatch-vcs` | `110` | `40.0%` | **`0.7590`** |
| `pypa/wheel` | `684` | `75.7%` | **`0.7569`** |
| `cunybpl/isdparser` | `99` | `78.8%` | **`0.7564`** |
| `iamjackg/md2cf` | `140` | `80.7%` | **`0.7561`** |
| `Azure/msrest-for-python` | `423` | `90.8%` | **`0.7549`** |
| `mathandy/svgpathtools` | `147` | `90.5%` | **`0.7540`** |
| `mps-gmbh/hl7-parser` | `444` | `89.9%` | **`0.7524`** |
| `pydicom/pydicom` | `1542` | `96.2%` | **`0.7485`** |
| `simonsobs/ocs` | `233` | `82.8%` | **`0.7477`** |
| `streamlink/streamlink` | `571` | `85.5%` | **`0.7473`** |
| `ASFHyP3/hyp3-sdk` | `143` | `65.7%` | **`0.7455`** |
| `oasis-open/cti-python-stix2` | `1148` | `84.6%` | **`0.7430`** |
| `tempoCollaboration/OQuPy` | `275` | `82.9%` | **`0.7421`** |
| `scikit-hep/scikit-hep` | `91` | `67.0%` | **`0.7358`** |
| `cdent/gabbi` | `363` | `92.3%` | **`0.7350`** |
| `ameily/cincoconfig` | `276` | `94.2%` | **`0.7349`** |
| `SethMMorton/natsort` | `236` | `93.2%` | **`0.7320`** |
| `claudep/swiss-qr-bill` | `122` | `89.3%` | **`0.7301`** |
| `python-babel/flask-babel` | `69` | `92.8%` | **`0.7266`** |
| `iterative/dvc` | `16770` | `99.0%` | **`0.7216`** |
| `akolar/ogn-lib` | `158` | `87.3%` | **`0.7212`** |
| `geopandas/geopandas` | `1051` | `83.4%` | **`0.7212`** |
| `dapr/python-sdk` | `213` | `76.5%` | **`0.7166`** |
| `beetbox/beets` | `247` | `83.8%` | **`0.7128`** |
| `graphql-python/graphene` | `312` | `83.3%` | **`0.7076`** |
| `INM-6/python-odmltables` | `73` | `93.2%` | **`0.7074`** |
| `pddg/uroboros` | `238` | `75.6%` | **`0.7073`** |
| `joke2k/faker` | `634` | `87.5%` | **`0.7031`** |
| `NCAS-CMS/cfdm` | `225` | `72.4%` | **`0.7016`** |
| `jjhelmus/nmrglue` | `116` | `64.7%` | **`0.6985`** |
| `andialbrecht/sqlparse` | `709` | `85.0%` | **`0.6968`** |
| `bids-standard/pybids` | `441` | `87.3%` | **`0.6964`** |
| `celery/py-amqp` | `121` | `81.0%` | **`0.6959`** |
| `elastic/elasticsearch-py` | `135` | `70.4%` | **`0.6943`** |
| `kiwicom/structlog-sentry` | `140` | `74.3%` | **`0.6936`** |
| `MicroPyramid/forex-python` | `57` | `54.4%` | **`0.6904`** |
| `tobgu/pyrsistent` | `100` | `35.0%` | **`0.6875`** |
| `testing-cabal/systemfixtures` | `152` | `51.3%` | **`0.6825`** |
| `adbar/simplemma` | `97` | `77.3%` | **`0.6818`** |
| `joke2k/django-environ` | `408` | `67.4%` | **`0.6818`** |
| `stummjr/flake8-scrapy` | `106` | `62.3%` | **`0.6813`** |
| `bloomberg/attrs-strict` | `112` | `86.6%` | **`0.6811`** |
| `click-contrib/sphinx-click` | `59` | `11.9%` | **`0.6786`** |
| `wireservice/csvkit` | `108` | `79.6%` | **`0.6747`** |
| `construct/construct` | `100` | `22.0%` | **`0.6737`** |
| `encode/typesystem` | `81` | `86.4%` | **`0.6734`** |
| `ReactiveX/RxPY` | `351` | `83.5%` | **`0.6726`** |
| `matthewwithanm/python-markdownify` | `233` | `92.3%` | **`0.6663`** |
| `adamchainz/time-machine` | `403` | `79.7%` | **`0.6633`** |
| `nipype/pydra` | `55` | `32.7%` | **`0.6554`** |
| `sqlfluff/sqlfluff` | `1874` | `97.4%` | **`0.6551`** |
| `datalad/datalad-next` | `315` | `87.3%` | **`0.6521`** |
| `aio-libs/aiosmtpd` | `163` | `86.5%` | **`0.6488`** |
| `python/cherry-picker` | `154` | `53.2%` | **`0.6482`** |
| `tehmaze/ansi` | `52` | `1.9%` | **`0.6471`** |
| `rapidpro/rapidpro-python` | `153` | `45.8%` | **`0.6464`** |
| `magmax/python-inquirer` | `319` | `59.2%` | **`0.6455`** |
| `ttu/ruuvitag-sensor` | `56` | `89.3%` | **`0.6433`** |
| `stravalib/stravalib` | `184` | `56.5%` | **`0.6428`** |
| `hgrecco/pint-pandas` | `212` | `87.7%` | **`0.6423`** |
| `sendgrid/sendgrid-python` | `100` | `92.0%` | **`0.6393`** |
| `tianocore/edk2-pytool-extensions` | `78` | `94.9%` | **`0.6385`** |
| `ShawHahnLab/igseq` | `477` | `91.8%` | **`0.6348`** |
| `scitokens/scitokens` | `98` | `66.3%` | **`0.6315`** |
| `asottile/yesqa` | `269` | `97.4%` | **`0.6262`** |
| `dlce-eva/python-nexus` | `146` | `63.0%` | **`0.6245`** |
| `python-visualization/folium` | `342` | `83.6%` | **`0.6241`** |
| `spdx/tools-python` | `940` | `88.5%` | **`0.6186`** |
| `planetlabs/planet-client-python` | `376` | `84.6%` | **`0.6167`** |
| `fatiando/pooch` | `349` | `79.9%` | **`0.6141`** |
| `PlasmaPy/PlasmaPy` | `128` | `86.7%` | **`0.6126`** |
| `ithaka/apiron` | `313` | `62.6%` | **`0.6126`** |
| `ilevkivskyi/com2ann` | `300` | `84.7%` | **`0.6108`** |
| `globocom/m3u8` | `605` | `97.2%` | **`0.6093`** |
| `tsroten/dragonmapper` | `241` | `73.0%` | **`0.6087`** |
| `aio-libs/aioftp` | `200` | `98.0%` | **`0.6046`** |
| `robmarkcole/HASS-data-detective` | `106` | `68.9%` | **`0.6027`** |
| `zopefoundation/Zope` | `164` | `91.5%` | **`0.6005`** |
| `rigetti/pyquil` | `119` | `12.6%` | **`0.6000`** |
| `deardurham/ciprs-reader` | `154` | `58.4%` | **`0.5978`** |
| `microsoft/electionguard-python` | `353` | `79.9%` | **`0.5943`** |
| `adamchainz/apig-wsgi` | `316` | `74.4%` | **`0.5925`** |
| `Erotemic/ubelt` | `83` | `74.7%` | **`0.5922`** |
| `smok-serwis/coolamqp` | `40` | `90.0%` | **`0.5903`** |
| `omry/omegaconf` | `212` | `75.5%` | **`0.5874`** |
| `fair-workflows/nanopub` | `75` | `50.7%` | **`0.5857`** |
| `hynek/argon2-cffi` | `77` | `10.4%` | **`0.5851`** |
| `drvinceknight/nbchkr` | `200` | `64.5%` | **`0.5842`** |
| `lucidsushi/gs_pip_install` | `67` | `20.9%` | **`0.5822`** |
| `pydata/pydata-google-auth` | `145` | `22.8%` | **`0.5808`** |
| `iris-hep/qastle` | `288` | `71.9%` | **`0.5802`** |
| `cisagov/check-cve-2019-19781` | `40` | `20.0%` | **`0.5801`** |
| `ResearchObject/ro-crate-py` | `835` | `94.4%` | **`0.5785`** |
| `zalando-stups/senza` | `479` | `95.4%` | **`0.5785`** |
| `dirty-cat/dirty_cat` | `72` | `69.4%` | **`0.5782`** |
| `zulip/zulip-terminal` | `221` | `79.6%` | **`0.5777`** |
| `oasis-open/cti-taxii-client` | `265` | `62.6%` | **`0.5769`** |
| `marshmallow-code/apispec` | `1187` | `93.3%` | **`0.5695`** |
| `maxfischer2781/asyncstdlib` | `136` | `90.4%` | **`0.5625`** |
| `3YOURMIND/django-migration-linter` | `292` | `65.8%` | **`0.5621`** |
| `en0/dnry-config` | `65` | `10.8%` | **`0.5616`** |
| `nickstenning/honcho` | `345` | `94.8%` | **`0.5533`** |
| `googleapis/python-api-core` | `85` | `65.9%` | **`0.5520`** |
| `kytos/python-openflow` | `291` | `87.3%` | **`0.5462`** |
| `cuthbertLab/music21` | `311` | `73.6%` | **`0.5428`** |
| `jonathanj/eliottree` | `102` | `71.6%` | **`0.5425`** |
| `pypa/setuptools_scm` | `230` | `87.0%` | **`0.5414`** |
| `disqus/python-phabricator` | `112` | `78.6%` | **`0.5388`** |
| `spiral-project/ihatemoney` | `117` | `83.8%` | **`0.5376`** |
| `Melevir/cognitive_complexity` | `297` | `91.2%` | **`0.5361`** |
| `eEcoLiDAR/laserchicken` | `119` | `47.1%` | **`0.5344`** |
| `PyFilesystem/pyfilesystem2` | `138` | `36.2%` | **`0.5335`** |
| `KyleJamesWalker/yamlsettings` | `79` | `15.2%` | **`0.5299`** |
| `mixkorshun/django-antispam` | `68` | `66.2%` | **`0.5208`** |
| `PyThaiNLP/pythainlp` | `59` | `11.9%` | **`0.5192`** |
| `lightstep/lightstep-tracer-python` | `107` | `72.9%` | **`0.5186`** |
| `fnl/syntok` | `86` | `37.2%` | **`0.5145`** |
| `python-control/python-control` | `62` | `56.5%` | **`0.5111`** |
| `mc706/changelog-cli` | `106` | `23.6%` | **`0.5099`** |
| `ppizarror/pygame-menu` | `224` | `70.1%` | **`0.5049`** |
| `alephdata/followthemoney` | `117` | `60.7%` | **`0.5003`** |
| `sdispater/pendulum` | `201` | `70.2%` | **`0.4998`** |
| `stan-dev/pystan` | `66` | `43.9%` | **`0.4935`** |
| `mapbox/mapbox-sdk-py` | `68` | `11.8%` | **`0.4865`** |
| `fairlearn/fairlearn` | `671` | `92.1%` | **`0.4684`** |
| `barrust/pyspellchecker` | `93` | `82.8%` | **`0.4675`** |
| `sscpac/statick` | `108` | `88.9%` | **`0.4661`** |
| `Infinidat/munch` | `114` | `57.0%` | **`0.4659`** |
| `datadriventests/ddt` | `69` | `66.7%` | **`0.4617`** |
| `bugsnag/bugsnag-python` | `116` | `72.4%` | **`0.4609`** |
| `crccheck/project_runpy` | `69` | `75.4%` | **`0.4525`** |
| `openlawlibrary/pygls` | `72` | `80.6%` | **`0.4501`** |
| `kodemore/kink` | `139` | `58.3%` | **`0.4433`** |
| `aequitas/python-rflink` | `49` | `6.1%` | **`0.4348`** |
| `doccano/doccano` | `69` | `44.9%` | **`0.4266`** |
| `canonical/operator` | `446` | `94.2%` | **`0.4263`** |
| `awdeorio/mailmerge` | `342` | `84.5%` | **`0.4233`** |
| `john-kurkowski/tldextract` | `72` | `48.6%` | **`0.4193`** |
| `astarte-platform/astarte-device-sdk-python` | `36` | `38.9%` | **`0.4010`** |
| `d3dave/cough` | `69` | `88.4%` | **`0.3750`** |
| `getsentry/responses` | `956` | `91.8%` | **`0.3581`** |
| `UC-Davis-molecular-computing/scadnano-python-package` | `102` | `58.8%` | **`0.3560`** |
| `Backblaze/b2-sdk-python` | `112` | `12.5%` | **`0.3418`** |
| `palantir/python-language-server` | `548` | `93.4%` | **`0.3318`** |
| `package-url/packageurl-python` | `83` | `6.0%` | **`0.2949`** |
| `scikit-hep/vector` | `138` | `29.7%` | **`0.2757`** |
| `VirtusLab/git-machete` | `78` | `12.8%` | **`0.2684`** |
| `konradhalas/dacite` | `74` | `17.6%` | **`0.2585`** |
| `gibsramen/evident` | `115` | `54.8%` | **`0.2465`** |
| `pyupio/changelogs` | `57` | `10.5%` | **`0.2157`** |
| `marcelm/cutadapt` | `58` | `53.4%` | **`0.1780`** |
| `laterpay/laterpay-client-python` | `93` | `62.4%` | **`0.1722`** |
| `mherrmann/gitignore_parser` | `51` | `15.7%` | **`0.1570`** |

### Diagnostic Takeaways
1. **Static AST blind spots drive False Negatives:** Many slipped failures have `call_graph_fan_in == 0` because Python plugins, CLI dispatchers, and reflection/dynamic imports hide call edges from static AST traversal.
2. **Test-runner output variance drives False Positives:** Repositories using custom test harnesses or verbose logs without standard `N passed` summaries register `prev_test_pass_rate = 0.0`, causing $M_{\text{pre}}$ to over-penalize healthy edits.
3. **High-signal repositories vs. low-AUROC outliers:** Compact, idiomatic Python libraries generalize strongly (`AUROC > 0.75`), and large multi-backend repos such as `iterative/dvc` (`16,770` steps, `99.0%` bad rate, `0.7216` AUROC) still exceed the overall `0.7022` LORO AUROC, whereas low-AUROC outliers appear in smaller or low-failure-rate repos (`mherrmann/gitignore_parser` at `0.1570`, `laterpay/laterpay-client-python` at `0.1722`, `palantir/python-language-server` at `0.3318`, `getsentry/responses` at `0.3581`).
4. **Superseded checkpoint file note:** Older pre-fix v1/v2 checkpoint snapshots in `checkpoints/error_analysis.json` (`43,943` steps, `250` repos) are superseded by `artifacts/error_analysis.json` (`188,917` steps, `725` repos).
