# Data Sources & Provenance (v3.0)

## Primary Multi-Rollout Trajectory Source
- **Dataset ID:** `nebius/SWE-agent-trajectories` (Hugging Face Hub, `train` split, streamed with `streaming=True`)
- **Consistency Guarantee:** Single internally consistent multi-rollout Python SWE-agent trajectory source with natural prevalence preserved across all LORO folds.
- **Recorded v3.0 Snapshot (Post-Fix Clean):**
  - **Trajectories:** `8,570` real multi-rollout coding trajectories (up to 6 rollouts per issue)
  - **Issues:** `1,500` distinct GitHub issues
  - **Repositories:** `725` distinct Python repositories (`47` bare `.git` mirrors under `data/repo_mirrors/` with `--filter=blob:none`, and `50` cached AST call graphs under `data/ast_cache/`, including `iterative/dvc`, `pydantic/pydantic`, `tobymao/sqlglot`, `asottile/pyupgrade`, `pvlib/pvlib-python`, `sqlfluff/sqlfluff`, `pydicom/pydicom`, `PyCQA/flake8-bugbear`, `marshmallow-code/apispec`, `geopandas/geopandas`)
  - **Step Records:** `188,917` extracted prefix-invariant step feature rows (`data/step_features.parquet`, after fixing same-step leaks L1–L4 in `scripts/extract_features.py`; see `paper/evidence/leak_impact.md` and `docs/BENCHMARKS.md`)
  - **Natural Base Rollout Pass Rate:** `9.66%` (`828 / 8,570` resolved rollouts)
  - **Feature Coverage (v3.0 Post-Fix Clean):** `59,638` parsed edit steps (`edit`, `str_replace_editor`, heredocs, unified diffs), `11,653` total steps with non-zero import-qualified `call_graph_fan_in` (`6,406` edit steps = `10.74%` of `59,638` edits; `5,247` non-edit steps), `26,489` non-zero `ruff_new_errors` steps (`100%` coinciding with `ast_parse_ok == 0`; `0` lint-only hits on parseable Python), `11,254` `prev_tests_ran == 1` steps.
- **Non-Circular `y_hygiene` Coverage:** `extract_features.py --align-swebench` checks exact `instance_id` alignment against `princeton-nlp/SWE-bench_Lite` and `SWE-bench_Verified` for human `gold_patch` Jaccard + bloat scoring. Because the streamed `nebius/SWE-agent-trajectories` issues come from broader open-source repos disjoint from the 12 core `SWE-bench_Lite` repos, `y_hygiene` uses the non-circular episode-level post-execution quality score (`post_exec_outcome`: final resolved status minus regression and final-thrash penalties, never computed from `M_pre` inputs).
- **Split Discipline:** Strict repo-disjoint 10-fold Leave-Repos-Out (`GroupKFold` by `repo`) ensuring zero same-repo overlap between training and held-out evaluation folds.
- **Storage:** Local DuckDB (`data/foresight.duckdb`) + Parquet (`data/step_features.parquet`). Raw datasets and model checkpoints are excluded from Git and Vercel deployments; only compact read-only JSON summaries (`artifacts/`) and `artifacts/prm_weights.json` are served in production.

## Reproducibility
Explicit CLI flags below override smaller v1/v2 script defaults (e.g., `download_trajectories.py` defaults to `--max-issues 350`, `export_web_artifacts.py` defaults to `--data-tier local_smoke --max-issues 12`, and `BenchmarkConfig.target_issues` defaults to `50`). Add `--clone-missing` on a fresh clone where `data/repo_mirrors/` (`47` bare `.git` mirrors) is absent; `scripts/analyze_errors.py --out-md docs/ERROR_ANALYSIS.md` regenerates `docs/ERROR_ANALYSIS.md`.
```bash
python scripts/download_trajectories.py --max-issues 1500 --max-trajectories 9000 --max-rollouts-per-issue 6 --max-scan 120000
python scripts/extract_features.py --db-path data/foresight.duckdb --out-parquet data/step_features.parquet --mirrors-dir data/repo_mirrors --clone-missing --use-ruff --workers 4
python scripts/train_ensemble.py --features data/step_features.parquet --out-dir checkpoints --skip-neural --scaling-curve-out artifacts/exp0a/scaling_curve.json
python scripts/run_exp0b_benchmark.py --features data/step_features.parquet --out artifacts/exp0b_benchmark.json
python scripts/bootstrap_ci.py --in-json artifacts/exp0b_benchmark.json --out-json artifacts/bootstrap_ci.json --resamples 2000 --seed 42
python scripts/analyze_errors.py --features data/step_features.parquet --out-md docs/ERROR_ANALYSIS.md --out-json artifacts/error_analysis.json
python scripts/export_web_artifacts.py --data-tier production --max-issues 15
python scripts/generate_figures.py
python scripts/run_ablations_and_targets.py
```
