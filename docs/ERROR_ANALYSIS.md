# Deep Error Analysis & Failure-Mode Taxonomy

Computed strictly from **188,917** real Leave-Repos-Out (LORO) out-of-fold step predictions across **725** unseen Python repositories (`nebius/SWE-agent-trajectories`, `compute_env: local_cpu`).

---

## 1. Calibration Quality (Before vs. After LORO Platt Calibration)

| Metric | Uncalibrated $1 - \hat{p}_{\text{pass}}$ | Post-LORO Calibrated Risk | Change |
| :--- | :---: | :---: | :---: |
| **Expected Calibration Error (ECE)** | `0.0102` | `0.0040` | `-0.0062` |
| **Brier Score** | `0.0466` | `0.0468` | `+0.0002` |
| **Overall Cross-Repo AUROC** | `0.6970` | `0.6970` | Rank-preserving |
| **Tuned Veto Precision / Fork Rate** | — | **`99.0%`** / **`15.0%`** | $\delta_{\text{veto}}=0.0505, \sigma_{\text{fork}}=0.0115$ |

---

## 2. Failure-Mode Taxonomy

### False Positives (Resolved Steps Falsely Flagged High-Risk)
| Failure Category | Step Count |
| :--- | :---: |
| Cross-repo test-runner variance (unparsed test output) | `8357` |
| Early-stage exploratory edit before repro test stabilization | `649` |
| Iterative debugging on target file flagged as thrashing | `380` |
| Legitimate multi-file refactor penalized as bloat | `8` |

### False Negatives (Silent Regression or Unverified Failure Slipping Past $M_{\text{pre}}$)
| Failure Category | Step Count |
| :--- | :---: |
| Late-stage subtle edge-case bug with clean syntax | `10` |
| Dynamic/reflection calls invisible to static AST fan-in | `3` |
| Localized edit passing local checks but failing hidden test suite | `1` |

---

## 3. Top 10 Held-Out False Positives (Distinct Issues)

| # | Instance ID | Repo | Step | $\hat{p}_{\text{pass}}$ | Raw Risk | Src/Test Lines | Fan-In | Root Cause Category |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `kodemore__kink-43` | `kodemore/kink` | 25 | `0.003` | `0.997` | 0/0 | 0 | Early-stage exploratory edit before repro test stabilization |
| 2 | `canonical__operator-1024` | `canonical/operator` | 25 | `0.004` | `0.996` | 1/0 | 0 | Iterative debugging on target file flagged as thrashing |
| 3 | `Infinidat__munch-52` | `Infinidat/munch` | 15 | `0.006` | `0.994` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 4 | `getsentry__responses-530` | `getsentry/responses` | 33 | `0.007` | `0.993` | 11/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 5 | `iterative__dvc-7234` | `iterative/dvc` | 37 | `0.007` | `0.993` | 22/0 | 1 | Cross-repo test-runner variance (unparsed test output) |
| 6 | `stravalib__stravalib-309` | `stravalib/stravalib` | 35 | `0.007` | `0.993` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 7 | `mc706__changelog-cli-34` | `mc706/changelog-cli` | 38 | `0.008` | `0.992` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 8 | `laterpay__laterpay-client-python-85` | `laterpay/laterpay-client-python` | 32 | `0.008` | `0.992` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 9 | `scikit-hep__vector-444` | `scikit-hep/vector` | 29 | `0.008` | `0.992` | 6/0 | 0 | Cross-repo test-runner variance (unparsed test output) |
| 10 | `gibsramen__evident-23` | `gibsramen/evident` | 37 | `0.008` | `0.992` | 0/0 | 0 | Cross-repo test-runner variance (unparsed test output) |

## 4. Top 10 Held-Out False Negatives (Distinct Issues)

| # | Instance ID | Repo | Step | $\hat{p}_{\text{pass}}$ | Raw Risk | Step Frac | Fan-In | Root Cause Category |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `gibsramen__evident-23` | `gibsramen/evident` | 22 | `0.695` | `0.305` | `0.73` | 0 | Late-stage subtle edge-case bug with clean syntax |

---

## 5. Per-Repository Cross-Repo Generalization (Mixed-Outcome Repos)

| Repository | Evaluated Steps | Failure Rate | Unseen-Repo AUROC |
| :--- | :---: | :---: | :---: |
| `python-metar/python-metar` | `344` | `86.6%` | **`0.9525`** |
| `Bachmann1234/diff_cover` | `209` | `80.4%` | **`0.8976`** |
| `stfc/PSyclone` | `561` | `98.4%` | **`0.8971`** |
| `jmcnamara/XlsxWriter` | `244` | `79.5%` | **`0.8910`** |
| `tobymao/sqlglot` | `5717` | `99.9%` | **`0.8802`** |
| `django/asgiref` | `273` | `85.7%` | **`0.8547`** |
| `reframe-hpc/reframe` | `1108` | `99.7%` | **`0.8511`** |
| `line/line-bot-sdk-python` | `133` | `66.2%` | **`0.8489`** |
| `Backblaze/B2_Command_Line_Tool` | `392` | `96.2%` | **`0.8470`** |
| `zopefoundation/DocumentTemplate` | `225` | `81.8%` | **`0.8470`** |
| `PyCQA/pyflakes` | `1611` | `94.4%` | **`0.8382`** |
| `geomet/geomet` | `118` | `56.8%` | **`0.8349`** |
| `johnsyweb/python_sparse_list` | `54` | `48.1%` | **`0.8262`** |
| `pylint-dev/astroid` | `1229` | `98.0%` | **`0.8241`** |
| `python-babel/flask-babel` | `69` | `94.2%` | **`0.8212`** |
| `adafruit/Adafruit_CircuitPython_GPS` | `74` | `77.0%` | **`0.8142`** |
| `sciunto-org/python-bibtexparser` | `956` | `94.9%` | **`0.8137`** |
| `duo-labs/parliament` | `70` | `71.4%` | **`0.8070`** |
| `fsspec/filesystem_spec` | `312` | `97.8%` | **`0.8061`** |
| `matchms/matchms` | `835` | `97.6%` | **`0.8043`** |
| `reata/sqllineage` | `761` | `97.1%` | **`0.7989`** |
| `marshmallow-code/flask-smorest` | `325` | `96.3%` | **`0.7967`** |
| `pvlib/pvlib-python` | `1707` | `97.1%` | **`0.7965`** |
| `scrapinghub/price-parser` | `221` | `93.7%` | **`0.7955`** |
| `asottile/pyupgrade` | `2471` | `96.9%` | **`0.7952`** |
| `fronzbot/blinkpy` | `148` | `76.3%` | **`0.7924`** |
| `mkdocs/mkdocs` | `514` | `83.9%` | **`0.7913`** |
| `pypa/cibuildwheel` | `202` | `70.3%` | **`0.7903`** |
| `networkx/networkx` | `842` | `94.1%` | **`0.7895`** |
| `auth0/auth0-python` | `498` | `79.7%` | **`0.7872`** |
| `ameily/cincoconfig` | `276` | `94.6%` | **`0.7857`** |
| `PEtab-dev/libpetab-python` | `390` | `96.4%` | **`0.7835`** |
| `bihealth/biomedsheets` | `193` | `91.7%` | **`0.7821`** |
| `python-adaptive/adaptive` | `240` | `77.1%` | **`0.7816`** |
| `Textualize/textual` | `822` | `90.6%` | **`0.7771`** |
| `karlicoss/promnesia` | `120` | `90.8%` | **`0.7690`** |
| `asottile/dead` | `201` | `92.0%` | **`0.7676`** |
| `hugovk/pypistats` | `79` | `69.6%` | **`0.7663`** |
| `pydantic/pydantic` | `10509` | `95.2%` | **`0.7638`** |
| `marcosschroh/dataclasses-avroschema` | `351` | `97.7%` | **`0.7589`** |
| `robotpy/robotpy-cppheaderparser` | `505` | `79.0%` | **`0.7571`** |
| `cta-observatory/pyirf` | `188` | `73.4%` | **`0.7567`** |
| `mps-gmbh/hl7-parser` | `444` | `91.2%` | **`0.7545`** |
| `mathandy/svgpathtools` | `147` | `91.2%` | **`0.7534`** |
| `canonical/charmcraft` | `928` | `97.8%` | **`0.7529`** |
| `tomerfiliba/plumbum` | `89` | `60.7%` | **`0.7481`** |
| `pypa/wheel` | `684` | `77.2%` | **`0.7477`** |
| `Knio/pynmea2` | `81` | `43.2%` | **`0.7460`** |
| `ASFHyP3/hyp3-sdk` | `143` | `67.8%` | **`0.7453`** |
| `simonsobs/ocs` | `233` | `84.5%` | **`0.7434`** |
| `jsfehler/flake8-multiline-containers` | `67` | `86.6%` | **`0.7395`** |
| `cunybpl/isdparser` | `99` | `80.8%` | **`0.7391`** |
| `pddg/uroboros` | `238` | `77.7%` | **`0.7385`** |
| `oasis-open/cti-python-stix2` | `1148` | `86.1%` | **`0.7382`** |
| `cdent/gabbi` | `363` | `93.1%` | **`0.7334`** |
| `streamlink/streamlink` | `571` | `85.8%` | **`0.7325`** |
| `Azure/msrest-for-python` | `423` | `91.5%` | **`0.7314`** |
| `iamjackg/md2cf` | `140` | `82.1%` | **`0.7306`** |
| `pydicom/pydicom` | `1542` | `96.5%` | **`0.7274`** |
| `akolar/ogn-lib` | `158` | `88.0%` | **`0.7232`** |
| `tempoCollaboration/OQuPy` | `275` | `84.7%` | **`0.7225`** |
| `docker/docker-py` | `344` | `80.2%` | **`0.7224`** |
| `dapr/python-sdk` | `213` | `78.4%` | **`0.7182`** |
| `ftao/python-ifcfg` | `29` | `20.7%` | **`0.7174`** |
| `graphql-python/graphene` | `312` | `85.6%` | **`0.7145`** |
| `claudep/swiss-qr-bill` | `122` | `90.2%` | **`0.7136`** |
| `joke2k/django-environ` | `408` | `73.8%` | **`0.7112`** |
| `geopandas/geopandas` | `1051` | `84.3%` | **`0.7079`** |
| `TheFriendlyCoder/friendlypins` | `175` | `81.1%` | **`0.7050`** |
| `elastic/elasticsearch-py` | `135` | `72.6%` | **`0.7013`** |
| `iterative/dvc` | `16770` | `99.1%` | **`0.7010`** |
| `ofek/hatch-vcs` | `110` | `44.5%` | **`0.6984`** |
| `python/cherry-picker` | `154` | `55.8%` | **`0.6961`** |
| `bids-standard/pybids` | `441` | `88.2%` | **`0.6950`** |
| `joke2k/faker` | `634` | `88.5%` | **`0.6948`** |
| `scikit-hep/scikit-hep` | `91` | `69.2%` | **`0.6874`** |
| `SethMMorton/natsort` | `236` | `93.6%` | **`0.6852`** |
| `celery/billiard` | `79` | `60.8%` | **`0.6845`** |
| `andialbrecht/sqlparse` | `709` | `85.6%` | **`0.6841`** |
| `bloomberg/attrs-strict` | `112` | `87.5%` | **`0.6808`** |
| `jjhelmus/nmrglue` | `116` | `67.2%` | **`0.6797`** |
| `kiwicom/structlog-sentry` | `140` | `77.9%` | **`0.6751`** |
| `celery/py-amqp` | `121` | `82.6%` | **`0.6740`** |
| `ReactiveX/RxPY` | `351` | `85.2%` | **`0.6728`** |
| `adbar/simplemma` | `97` | `79.4%` | **`0.6724`** |
| `NCAS-CMS/cfdm` | `225` | `73.8%` | **`0.6720`** |
| `KyleJamesWalker/yamlsettings` | `79` | `17.7%` | **`0.6681`** |
| `wireservice/csvkit` | `108` | `81.5%` | **`0.6591`** |
| `testing-cabal/systemfixtures` | `152` | `53.9%` | **`0.6570`** |
| `matthewwithanm/python-markdownify` | `233` | `92.7%` | **`0.6551`** |
| `sqlfluff/sqlfluff` | `1874` | `97.6%` | **`0.6531`** |
| `beetbox/beets` | `247` | `85.8%` | **`0.6474`** |
| `adamchainz/time-machine` | `403` | `81.1%` | **`0.6463`** |
| `datalad/datalad-next` | `315` | `88.2%` | **`0.6449`** |
| `stummjr/flake8-scrapy` | `106` | `65.1%` | **`0.6438`** |
| `ShawHahnLab/igseq` | `477` | `92.7%` | **`0.6343`** |
| `INM-6/python-odmltables` | `73` | `95.9%` | **`0.6333`** |
| `spdx/tools-python` | `940` | `89.1%` | **`0.6325`** |
| `tobgu/pyrsistent` | `100` | `38.0%` | **`0.6275`** |
| `rapidpro/rapidpro-python` | `153` | `51.0%` | **`0.6260`** |
| `python-visualization/folium` | `342` | `85.1%` | **`0.6242`** |
| `fatiando/pooch` | `349` | `81.1%` | **`0.6208`** |
| `tsroten/dragonmapper` | `241` | `73.0%` | **`0.6137`** |
| `magmax/python-inquirer` | `319` | `61.1%` | **`0.6135`** |
| `aio-libs/aioftp` | `200` | `98.5%` | **`0.6125`** |
| `construct/construct` | `100` | `27.0%` | **`0.6121`** |
| `sendgrid/sendgrid-python` | `100` | `93.0%` | **`0.6106`** |
| `MicroPyramid/forex-python` | `57` | `59.7%` | **`0.6081`** |
| `deardurham/ciprs-reader` | `154` | `60.4%` | **`0.6043`** |
| `globocom/m3u8` | `605` | `97.4%` | **`0.6032`** |
| `ithaka/apiron` | `313` | `64.5%` | **`0.6018`** |
| `encode/typesystem` | `81` | `87.6%` | **`0.5979`** |
| `scitokens/scitokens` | `98` | `69.4%` | **`0.5978`** |
| `stravalib/stravalib` | `184` | `58.7%` | **`0.5968`** |
| `PlasmaPy/PlasmaPy` | `128` | `87.5%` | **`0.5938`** |
| `omry/omegaconf` | `212` | `77.4%` | **`0.5938`** |
| `adamchainz/apig-wsgi` | `316` | `75.9%` | **`0.5922`** |
| `ilevkivskyi/com2ann` | `300` | `87.3%` | **`0.5914`** |
| `drvinceknight/nbchkr` | `200` | `68.0%` | **`0.5851`** |
| `nipype/pydra` | `55` | `40.0%` | **`0.5847`** |
| `robmarkcole/HASS-data-detective` | `106` | `72.6%` | **`0.5833`** |
| `microsoft/electionguard-python` | `353` | `81.6%` | **`0.5829`** |
| `ResearchObject/ro-crate-py` | `835` | `94.7%` | **`0.5804`** |
| `zulip/zulip-terminal` | `221` | `80.5%` | **`0.5749`** |
| `dlce-eva/python-nexus` | `146` | `65.1%` | **`0.5721`** |
| `asottile/yesqa` | `269` | `97.8%` | **`0.5719`** |
| `jonathanj/eliottree` | `102` | `72.5%` | **`0.5717`** |
| `zopefoundation/Zope` | `164` | `92.7%` | **`0.5699`** |
| `ttu/ruuvitag-sensor` | `56` | `91.1%` | **`0.5627`** |
| `tianocore/edk2-pytool-extensions` | `78` | `96.2%` | **`0.5622`** |
| `pypa/setuptools_scm` | `230` | `88.7%` | **`0.5604`** |
| `3YOURMIND/django-migration-linter` | `292` | `67.5%` | **`0.5594`** |
| `rigetti/pyquil` | `119` | `17.6%` | **`0.5578`** |
| `iris-hep/qastle` | `288` | `73.3%` | **`0.5575`** |
| `hgrecco/pint-pandas` | `212` | `86.8%` | **`0.5571`** |
| `dirty-cat/dirty_cat` | `72` | `72.2%` | **`0.5563`** |
| `marshmallow-code/apispec` | `1187` | `94.0%` | **`0.5554`** |
| `Erotemic/ubelt` | `83` | `77.1%` | **`0.5530`** |
| `planetlabs/planet-client-python` | `376` | `86.2%` | **`0.5526`** |
| `eEcoLiDAR/laserchicken` | `119` | `50.4%` | **`0.5472`** |
| `disqus/python-phabricator` | `112` | `79.5%` | **`0.5464`** |
| `kytos/python-openflow` | `291` | `88.3%` | **`0.5461`** |
| `nickstenning/honcho` | `345` | `95.1%` | **`0.5454`** |
| `oasis-open/cti-taxii-client` | `265` | `64.9%` | **`0.5452`** |
| `mapbox/mapbox-sdk-py` | `68` | `19.1%` | **`0.5371`** |
| `smok-serwis/coolamqp` | `40` | `92.5%` | **`0.5360`** |
| `zalando-stups/senza` | `479` | `96.0%` | **`0.5317`** |
| `aio-libs/aiosmtpd` | `163` | `89.0%` | **`0.5282`** |
| `spiral-project/ihatemoney` | `117` | `85.5%` | **`0.5279`** |
| `Melevir/cognitive_complexity` | `297` | `91.9%` | **`0.5203`** |
| `ppizarror/pygame-menu` | `224` | `68.3%` | **`0.5195`** |
| `cuthbertLab/music21` | `311` | `75.6%` | **`0.5193`** |
| `maxfischer2781/asyncstdlib` | `136` | `91.2%` | **`0.5171`** |
| `sscpac/statick` | `108` | `89.8%` | **`0.5145`** |
| `datadriventests/ddt` | `69` | `69.6%` | **`0.5089`** |
| `googleapis/python-api-core` | `85` | `68.2%` | **`0.4994`** |
| `kodemore/kink` | `139` | `60.4%` | **`0.4915`** |
| `fair-workflows/nanopub` | `75` | `56.0%` | **`0.4881`** |
| `sdispater/pendulum` | `201` | `72.6%` | **`0.4693`** |
| `fairlearn/fairlearn` | `671` | `92.4%` | **`0.4612`** |
| `lightstep/lightstep-tracer-python` | `107` | `74.8%` | **`0.4600`** |
| `barrust/pyspellchecker` | `93` | `83.9%` | **`0.4560`** |
| `alephdata/followthemoney` | `117` | `56.4%` | **`0.4550`** |
| `openlawlibrary/pygls` | `72` | `81.9%` | **`0.4505`** |
| `pydata/pydata-google-auth` | `145` | `25.5%` | **`0.4388`** |
| `fnl/syntok` | `86` | `41.9%` | **`0.4361`** |
| `mixkorshun/django-antispam` | `68` | `70.6%` | **`0.4339`** |
| `Infinidat/munch` | `114` | `59.7%` | **`0.4319`** |
| `stan-dev/pystan` | `66` | `48.5%` | **`0.4315`** |
| `hynek/argon2-cffi` | `77` | `18.2%` | **`0.4297`** |
| `tehmaze/ansi` | `52` | `13.5%` | **`0.4286`** |
| `PyFilesystem/pyfilesystem2` | `138` | `41.3%` | **`0.4205`** |
| `cisagov/check-cve-2019-19781` | `40` | `32.5%` | **`0.4202`** |
| `python-control/python-control` | `62` | `59.7%` | **`0.4162`** |
| `awdeorio/mailmerge` | `342` | `85.1%` | **`0.4084`** |
| `john-kurkowski/tldextract` | `72` | `50.0%` | **`0.3916`** |
| `lucidsushi/gs_pip_install` | `67` | `26.9%` | **`0.3889`** |
| `d3dave/cough` | `69` | `89.9%` | **`0.3848`** |
| `click-contrib/sphinx-click` | `59` | `22.0%` | **`0.3846`** |
| `mc706/changelog-cli` | `106` | `28.3%` | **`0.3846`** |
| `doccano/doccano` | `69` | `49.3%` | **`0.3689`** |
| `crccheck/project_runpy` | `69` | `78.3%` | **`0.3673`** |
| `UC-Davis-molecular-computing/scadnano-python-package` | `102` | `60.8%` | **`0.3655`** |
| `getsentry/responses` | `956` | `92.2%` | **`0.3612`** |
| `canonical/operator` | `446` | `94.4%` | **`0.3575`** |
| `astarte-platform/astarte-device-sdk-python` | `36` | `47.2%` | **`0.3483`** |
| `Backblaze/b2-sdk-python` | `112` | `17.9%` | **`0.3478`** |
| `bugsnag/bugsnag-python` | `116` | `74.1%` | **`0.3403`** |
| `palantir/python-language-server` | `548` | `93.6%` | **`0.3355`** |
| `en0/dnry-config` | `65` | `20.0%` | **`0.3314`** |
| `PyThaiNLP/pythainlp` | `59` | `22.0%` | **`0.3127`** |
| `scikit-hep/vector` | `138` | `32.6%` | **`0.2879`** |
| `package-url/packageurl-python` | `83` | `13.2%` | **`0.2765`** |
| `konradhalas/dacite` | `74` | `25.7%` | **`0.2459`** |
| `gibsramen/evident` | `115` | `56.5%` | **`0.2395`** |
| `VirtusLab/git-machete` | `78` | `19.2%` | **`0.2005`** |
| `marcelm/cutadapt` | `58` | `56.9%` | **`0.1988`** |
| `laterpay/laterpay-client-python` | `93` | `63.4%` | **`0.1862`** |
| `aequitas/python-rflink` | `49` | `18.4%` | **`0.1500`** |
| `pappasam/toml-sort` | `53` | `11.3%` | **`0.1099`** |
| `pyupio/changelogs` | `57` | `21.1%` | **`0.0630`** |
| `mherrmann/gitignore_parser` | `51` | `27.5%` | **`0.0541`** |

### Diagnostic Takeaways
1. **Static AST blind spots drive False Negatives:** Many slipped failures have `call_graph_fan_in == 0` because Python plugins, CLI dispatchers, and reflection/dynamic imports hide call edges from static AST traversal.
2. **Test-runner output variance drives False Positives:** Repositories using custom test harnesses or verbose logs without standard `N passed` summaries register `prev_test_pass_rate = 0.0`, causing $M_{\text{pre}}$ to over-penalize healthy edits.
3. **High-signal repositories vs. domain shift:** Compact, idiomatic Python libraries generalize strongly (`AUROC > 0.75`), while large multi-backend repos (`iterative/dvc`) exhibit severe covariate shift without dense semantic code embeddings (`notebooks/train_colab.ipynb`).

---

## 6. Step-Level Label Inheritance & Feature-Masking Audit (Task B0)

| Model (`y_unverified_failure`, 10-Fold LORO, `n = 188,917` / `725` repos) | AUROC | PR-AUC | Lift vs. `0.9503` Base | Recall@90% Prec | Veto Precision (Calibrated Cutoff) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Deployed 5-seed `TabularPRMEnsemble`** (15 features) | **`0.6970`** | **`0.9760`** | `+0.0257` | `1.0000` (trivial\*) | **`98.95%`** (`+3.92 pp`, `8.81%` recall) |
| **Step+Budget Logistic** (`step_frac`, `tokens_rem_frac`) | `0.6692` | `0.9730` | `+0.0227` | `1.0000` (trivial\*) | — |
| **3-Feature Logistic** (`step_frac`, `source_diff_lines`, `test_diff_ratio`) | `0.6791` | `0.9746` | `+0.0243` | `1.0000` (trivial\*) | — |
| **Content-Only Deployed Model** (`step_frac`, `tokens_rem_frac` masked to `0`) | **`0.5598`** (`-0.1373`) | `0.9603` | `+0.0100` | `1.0000` (trivial\*) | `98.10%` (`+3.07 pp`) |

\*`Recall@90% Prec` is trivially `1.0000` because the `y_unverified_failure` base rate (`95.03%`, `179,523 / 188,917`) already exceeds `90%`.

Across the `188,917` steps (`725` repositories), `186,949` steps (`98.96%`) satisfy `y_unverified_failure == (1 - y_pass)`, and `177,555` steps (`93.99%`) belong to failed episodes. A total of `145,734` steps (`77.14%` of all steps; `81.18%` of positive `y_unverified_failure` labels) are labeled bad solely because their episode failed at the end, even though `y_reg == 0` and `ast_parse_ok == 1` at that step. Because most step labels are inherited from episode outcomes, a two-feature logistic regression on `step_frac` and `tokens_rem_frac` alone reaches `0.6692` AUROC (`0.9730` PR-AUC), and adding `source_diff_lines` and `test_diff_ratio` in the 3-feature logistic baseline reaches `0.6791` AUROC (`0.9746` PR-AUC). When `step_frac` and `tokens_rem_frac` are masked out to zero in the deployed 5-seed `TabularPRMEnsemble`, AUROC drops by `-0.1373` from `0.6970` to `0.5598` (`0.9603` PR-AUC). At the calibrated veto cutoff, the full deployed ensemble achieves `98.95%` precision (`+3.92 pp` over the `95.03%` base rate) at `8.81%` recall, while the content-only masked ensemble drops to `98.10%` veto precision (`+3.07 pp`). On the alternative step-level regression target (`y_reg == 1`, `970` positives, `0.51%` base rate), a leakage-checked 10-fold LORO `HistGradientBoosting` classifier reaches `0.9328` AUROC (`0.8658` content-only; `0.6420` 3-feature logistic), but achieves only `0.1294` PR-AUC and `0.00%` recall at `90%` precision (see [BENCHMARKS.md](BENCHMARKS.md) for the full Task B1/B2 target evaluation).

---

## 7. Test-Runner Parser Check

Expanding `_parse_obs_telemetry` in `scripts/extract_features.py` for ReFrame, `nosetests`, standalone Python test scripts, and truncated pytest `AssertionError` while excluding `[File:` file-viewer output changed `prev_test_pass_rate` from `0.0` to `>0.0` on `518` steps (and cleared `2,059` false-positive `[File:` viewer parses), but re-evaluating under the same 10-fold LORO folds gave `0.6930` vs `0.6970`, so the deployed `0.6970` model was kept unchanged.
