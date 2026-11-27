# Data Sources & Provenance

## Primary Multi-Rollout Trajectory Source
- **Dataset ID:** `nebius/SWE-agent-trajectories` (Hugging Face Hub, `train` split, streamed with `streaming=True`)
- **Consistency Guarantee:** Single internally consistent multi-rollout Python SWE-agent trajectory source. Synthetic `SWE-smith` commits are **never** mixed with `SWE-bench_Lite` gold patches.
- **Verified Snapshot Exported:**
  - **Trajectories:** `684` real multi-rollout coding trajectories (up to 6 rollouts per issue)
  - **Issues:** `120` distinct GitHub issues
  - **Repositories:** `94` distinct Python repositories (e.g., `iterative/dvc`, `asottile/pyupgrade`, `pydantic/pydantic`, `tobymao/sqlglot`, `auth0/auth0-python`, `networkx/networkx`, `python-visualization/folium`, `PyCQA/pyflakes`, `docker/docker-py`, `pre-commit/pre-commit`)
  - **Step Records:** `15,357` extracted step feature rows (`data/step_features.parquet`)
  - **Base Rollout Pass Rate:** `12.72%`
- **Split Discipline:** Strict repo-disjoint 10-fold Leave-Repos-Out (`GroupKFold` by `repo`) ensuring zero same-repo overlap between training and held-out evaluation folds.
- **Storage:** Local DuckDB (`data/foresight.duckdb`) + Parquet (`data/step_features.parquet`). Raw datasets and model checkpoints are excluded from Git and Vercel deployments; only compact read-only JSON summaries (`artifacts/`) are served in production.

## Reproducibility
```bash
# Stream real multi-rollout trajectories (CPU-only)
python scripts/download_trajectories.py --max-issues 120 --max-trajectories 720 --max-rollouts-per-issue 6 --max-scan 8000
python scripts/extract_features.py --db-path data/foresight.duckdb --out-parquet data/step_features.parquet

# Train 5-model CPU tabular baseline + LORO calibration + Exp 0B 4-way benchmark
python scripts/train_ensemble.py --features data/step_features.parquet --out-dir checkpoints
python scripts/run_exp0b_benchmark.py --features data/step_features.parquet --out checkpoints/exp0b_benchmark.json
python scripts/export_web_artifacts.py --data-tier production --max-issues 15
```
