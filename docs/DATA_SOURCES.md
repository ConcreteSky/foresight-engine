# Data Sources & Provenance (v2.0)

## Primary Multi-Rollout Trajectory Source
- **Dataset ID:** `nebius/SWE-agent-trajectories` (Hugging Face Hub, `train` split, streamed with `streaming=True`)
- **Consistency Guarantee:** Single internally consistent multi-rollout Python SWE-agent trajectory source.
- **Verified v2.0 Snapshot:**
  - **Trajectories:** `2,027` real multi-rollout coding trajectories (up to 6 rollouts per issue)
  - **Issues:** `350` distinct GitHub issues
  - **Repositories:** `250` distinct Python repositories (top 20 bare-mirrored with `--filter=blob:none`, including `iterative/dvc`, `asottile/pyupgrade`, `tobymao/sqlglot`, `pydantic/pydantic`, `geopandas/geopandas`, `PyCQA/flake8-bugbear`, `joke2k/django-environ`, `PyCQA/pyflakes`, `docker/docker-py`, `sqlfluff/sqlfluff`)
  - **Step Records:** `43,943` extracted leak-free step feature rows (`data/step_features.parquet`)
  - **Feature Coverage (v2.0):** `14,586` parsed edit steps (`edit`, `str_replace_editor`, heredocs, unified diffs), `2,147` non-zero import-qualified `call_graph_fan_in` steps (`8.83%` of edit steps across all 250 repos), `7,299` non-zero `ruff_new_errors` steps (`--use-ruff`), `2,125` `prev_tests_ran` steps.
- **Non-Circular `y_hygiene` Coverage:** `extract_features.py --align-swebench` checks exact `instance_id` alignment against `princeton-nlp/SWE-bench_Lite` and `SWE-bench_Verified` for human `gold_patch` Jaccard + bloat scoring. Because the 350 streamed `nebius/SWE-agent-trajectories` issues come from broader open-source repos (`0/2,027` overlap with the 12 core `SWE-bench_Lite` repos), `y_hygiene` transparently uses the documented non-circular episode-level post-execution quality score (`post_exec_outcome`: final resolved status minus regression and final-thrash penalties, never computed from `M_pre` inputs).
- **Split Discipline:** Strict repo-disjoint 10-fold Leave-Repos-Out (`GroupKFold` by `repo`) ensuring zero same-repo overlap between training and held-out evaluation folds.
- **Storage:** Local DuckDB (`data/foresight.duckdb`) + Parquet (`data/step_features.parquet`). Raw datasets and model checkpoints are excluded from Git and Vercel deployments; only compact read-only JSON summaries (`artifacts/`) and `artifacts/prm_weights.json` are served in production.

## Reproducibility
```bash
# Stream real multi-rollout trajectories (CPU-only)
python scripts/download_trajectories.py --max-issues 350 --max-trajectories 2100 --max-rollouts-per-issue 6 --max-scan 25000
python scripts/extract_features.py --db-path data/foresight.duckdb --out-parquet data/step_features.parquet --mirrors-dir data/mirrors --align-swebench --use-ruff

# Train 5-model CPU tabular baseline + LORO calibration + real-token Exp 0B 4-way benchmark
python scripts/train_ensemble.py --features data/step_features.parquet --out-dir checkpoints --skip-neural
python scripts/run_exp0b_benchmark.py --features data/step_features.parquet --out artifacts/exp0b_benchmark.json
python scripts/analyze_errors.py --features data/step_features.parquet --out-md docs/ERROR_ANALYSIS.md --out-json artifacts/error_analysis.json
python scripts/export_web_artifacts.py --data-tier production --max-issues 15
python scripts/generate_figures.py
```
