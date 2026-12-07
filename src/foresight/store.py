"""DuckDB + Parquet trajectory and feature store (local CPU / Colab GPU only).

Never imported by the Vercel FastAPI runtime.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq


class TrajectoryStore:
    """Local DuckDB + Parquet store for trajectories and extracted step features."""

    def __init__(self, db_path: Path | str = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(self.db_path)
        self._init_tables()

    def _init_tables(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS trajectories (
                rollout_id VARCHAR PRIMARY KEY,
                instance_id VARCHAR NOT NULL,
                repo VARCHAR NOT NULL,
                base_commit VARCHAR NOT NULL,
                resolved BOOLEAN NOT NULL,
                num_steps INTEGER NOT NULL,
                total_tokens DOUBLE NOT NULL,
                source_dataset VARCHAR NOT NULL,
                payload_json VARCHAR NOT NULL
            )
            """
        )

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "TrajectoryStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def upsert_trajectories(self, rows: Sequence[dict[str, Any]]) -> int:
        """Idempotently insert or replace raw trajectory metadata rows."""
        if not rows:
            return 0
        records = [
            (
                str(r["rollout_id"]),
                str(r["instance_id"]),
                str(r["repo"]),
                str(r["base_commit"]),
                bool(r["resolved"]),
                int(r.get("num_steps", len(r.get("steps", [])))),
                float(r.get("total_tokens", 0.0)),
                str(r.get("source_dataset", "unknown")),
                json.dumps(r),
            )
            for r in rows
        ]
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO trajectories (
                rollout_id, instance_id, repo, base_commit,
                resolved, num_steps, total_tokens, source_dataset, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )
        return len(records)

    def load_trajectories(self, limit: int | None = None) -> list[dict[str, Any]]:
        """Load stored trajectories as Python dicts."""
        query = "SELECT payload_json FROM trajectories ORDER BY repo, instance_id, rollout_id"
        if limit is not None:
            query += f" LIMIT {int(limit)}"
        rows = self.conn.execute(query).fetchall()
        return [json.loads(r[0]) for r in rows]

    def write_features_parquet(self, records: Sequence[dict[str, Any]], parquet_path: Path) -> Path:
        """Write extracted step feature records to Parquet and register a DuckDB view."""
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pylist(list(records))
        pq.write_table(table, parquet_path, compression="snappy")
        escaped = str(parquet_path).replace("'", "''")
        self.conn.execute(
            f"CREATE OR REPLACE VIEW step_features AS SELECT * FROM read_parquet('{escaped}')"
        )
        return parquet_path

    @staticmethod
    def read_features_parquet(parquet_path: Path) -> list[dict[str, Any]]:
        """Read step feature records from a Parquet file."""
        table = pq.read_table(parquet_path)
        return table.to_pylist()

    def summary_stats(self) -> dict[str, Any]:
        """Compute repository, issue, and rollout summary counts."""
        row = self.conn.execute(
            """
            SELECT
                COUNT(*) AS num_trajectories,
                COUNT(DISTINCT instance_id) AS num_issues,
                COUNT(DISTINCT repo) AS num_repos,
                AVG(CASE WHEN resolved THEN 1.0 ELSE 0.0 END) AS pass_rate,
                SUM(num_steps) AS total_steps
            FROM trajectories
            """
        ).fetchone()
        per_repo = self.conn.execute(
            """
            SELECT
                repo,
                COUNT(DISTINCT instance_id) AS issues,
                COUNT(*) AS rollouts,
                AVG(CASE WHEN resolved THEN 1.0 ELSE 0.0 END) AS pass_rate
            FROM trajectories
            GROUP BY repo
            ORDER BY rollouts DESC, repo ASC
            """
        ).fetchall()
        return {
            "num_trajectories": int(row[0] or 0),
            "num_issues": int(row[1] or 0),
            "num_repos": int(row[2] or 0),
            "pass_rate": round(float(row[3] or 0.0), 4),
            "total_steps": int(row[4] or 0),
            "per_repo": [
                {
                    "repo": r[0],
                    "issues": int(r[1]),
                    "rollouts": int(r[2]),
                    "pass_rate": round(float(r[3] or 0.0), 4),
                }
                for r in per_repo
            ],
        }
