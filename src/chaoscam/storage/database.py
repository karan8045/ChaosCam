"""SQLite experiment registry with safe parameterized queries."""

from __future__ import annotations

import datetime as _dt
import json
import sqlite3
from pathlib import Path
from typing import Any

from chaoscam.core.exceptions import StorageError
from chaoscam.storage.experiment import ExperimentRecord

DB_SCHEMA_VERSION = "1"

_ALLOWED_ORDER_COLUMNS = {
    "created_at",
    "updated_at",
    "title",
    "observation_count",
    "forecast_count",
    "lyapunov_exponent",
    "energy_relative_drift",
}


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


class ExperimentDatabase:
    """SQLite registry indexing reproducible ChaosCam experiments and forecasts."""

    def __init__(self, db_path: str | Path = ":memory:", *, auto_create: bool = True) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        try:
            self._conn = sqlite3.connect(self.db_path)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA foreign_keys = ON;")
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to open SQLite database {self.db_path}: {exc}") from exc
        if auto_create:
            self.create_schema()

    def __enter__(self) -> ExperimentDatabase:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None  # type: ignore[assignment]

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise StorageError("ExperimentDatabase connection is closed")
        return self._conn

    def create_schema(self) -> None:
        """Create registry tables and indices idempotently."""
        conn = self._require_conn()
        try:
            with conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS schema_meta (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS experiments (
                        id TEXT PRIMARY KEY,
                        title TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        is_synthetic INTEGER NOT NULL DEFAULT 0,
                        video_path TEXT,
                        bundle_path TEXT,
                        random_seed INTEGER,
                        notes TEXT NOT NULL DEFAULT '',
                        software_version TEXT NOT NULL,
                        params_json TEXT,
                        solver_config_json TEXT,
                        calibration_json TEXT,
                        lyapunov_status TEXT,
                        lyapunov_exponent REAL,
                        observation_count INTEGER NOT NULL DEFAULT 0,
                        estimated_state_count INTEGER NOT NULL DEFAULT 0,
                        forecast_count INTEGER NOT NULL DEFAULT 0,
                        energy_relative_drift REAL,
                        tags_json TEXT NOT NULL DEFAULT '[]',
                        metadata_json TEXT NOT NULL DEFAULT '{}'
                    );

                    CREATE TABLE IF NOT EXISTS experiment_forecasts (
                        forecast_id TEXT PRIMARY KEY,
                        experiment_id TEXT NOT NULL,
                        origin_time REAL NOT NULL,
                        horizon_seconds REAL NOT NULL,
                        is_retrospective INTEGER NOT NULL DEFAULT 0,
                        label TEXT NOT NULL DEFAULT '',
                        mae_m REAL,
                        rmse_m REAL,
                        max_error_m REAL,
                        observed_horizon_s REAL,
                        created_wall_time REAL,
                        FOREIGN KEY (experiment_id) REFERENCES experiments(id) ON DELETE CASCADE
                    );

                    CREATE TABLE IF NOT EXISTS experiment_tags (
                        experiment_id TEXT NOT NULL,
                        tag TEXT NOT NULL,
                        PRIMARY KEY (experiment_id, tag),
                        FOREIGN KEY (experiment_id) REFERENCES experiments(id) ON DELETE CASCADE
                    );

                    CREATE INDEX IF NOT EXISTS idx_experiments_created_at
                        ON experiments(created_at);
                    CREATE INDEX IF NOT EXISTS idx_experiments_is_synthetic
                        ON experiments(is_synthetic);
                    CREATE INDEX IF NOT EXISTS idx_experiments_lyapunov_status
                        ON experiments(lyapunov_status);
                    CREATE INDEX IF NOT EXISTS idx_experiment_tags_tag
                        ON experiment_tags(tag);
                    """
                )
                conn.execute(
                    """
                    INSERT INTO schema_meta(key, value) VALUES (?, ?)
                    ON CONFLICT(key) DO UPDATE SET value = excluded.value
                    """,
                    ("schema_version", DB_SCHEMA_VERSION),
                )
        except sqlite3.Error as exc:
            raise StorageError(f"Failed creating database schema: {exc}") from exc

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "title": row["title"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "is_synthetic": bool(row["is_synthetic"]),
            "video_path": row["video_path"],
            "bundle_path": row["bundle_path"],
            "random_seed": row["random_seed"],
            "notes": row["notes"],
            "software_version": row["software_version"],
            "params": json.loads(row["params_json"]) if row["params_json"] else None,
            "solver_config": json.loads(row["solver_config_json"])
            if row["solver_config_json"]
            else None,
            "calibration": json.loads(row["calibration_json"]) if row["calibration_json"] else None,
            "lyapunov_status": row["lyapunov_status"],
            "lyapunov_exponent": row["lyapunov_exponent"],
            "observation_count": row["observation_count"],
            "estimated_state_count": row["estimated_state_count"],
            "forecast_count": row["forecast_count"],
            "energy_relative_drift": row["energy_relative_drift"],
            "tags": json.loads(row["tags_json"]) if row["tags_json"] else [],
            "metadata": json.loads(row["metadata_json"]) if row["metadata_json"] else {},
        }

    def _record_values(
        self,
        record: ExperimentRecord,
        bundle_path: str | Path | None,
        updated_at: str,
    ) -> tuple[Any, ...]:
        s = record.summary_dict()
        return (
            s["id"],
            s["title"],
            s["created_at"],
            updated_at,
            int(s["is_synthetic"]),
            s["video_path"],
            None if bundle_path is None else str(Path(bundle_path)),
            s["random_seed"],
            s["notes"],
            s["software_version"],
            None if s["params"] is None else json.dumps(s["params"], sort_keys=True),
            None if s["solver_config"] is None else json.dumps(s["solver_config"], sort_keys=True),
            None if s["calibration"] is None else json.dumps(s["calibration"], sort_keys=True),
            s["lyapunov_status"],
            s["lyapunov_exponent"],
            s["observation_count"],
            s["estimated_state_count"],
            s["forecast_count"],
            s["energy_relative_drift"],
            json.dumps(s["tags"]),
            json.dumps(s["metadata"], sort_keys=True),
        )

    def _sync_children(self, conn: sqlite3.Connection, record: ExperimentRecord) -> None:
        conn.execute("DELETE FROM experiment_tags WHERE experiment_id = ?", (record.id,))
        unique_tags = sorted({t.strip() for t in record.tags if t.strip()})
        if unique_tags:
            conn.executemany(
                "INSERT INTO experiment_tags(experiment_id, tag) VALUES (?, ?)",
                [(record.id, tag) for tag in unique_tags],
            )

        conn.execute("DELETE FROM experiment_forecasts WHERE experiment_id = ?", (record.id,))
        error_by_id = {err.forecast_id: err for err in record.forecast_errors}
        for fc in record.forecasts:
            err = error_by_id.get(fc.forecast_id)
            conn.execute(
                """
                INSERT INTO experiment_forecasts(
                    forecast_id, experiment_id, origin_time, horizon_seconds,
                    is_retrospective, label, mae_m, rmse_m, max_error_m,
                    observed_horizon_s, created_wall_time
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fc.forecast_id,
                    record.id,
                    float(fc.origin_time),
                    float(fc.horizon_seconds),
                    int(fc.is_retrospective),
                    fc.label,
                    None if err is None else float(err.mae_m),
                    None if err is None else float(err.rmse_m),
                    None if err is None else float(err.max_error_m),
                    None
                    if err is None or err.observed_horizon_s is None
                    else float(err.observed_horizon_s),
                    float(fc.created_wall_time),
                ),
            )

    def insert(
        self,
        record: ExperimentRecord,
        bundle_path: str | Path | None = None,
    ) -> str:
        """Insert a new experiment record. Raises `StorageError` if ID already exists."""
        conn = self._require_conn()
        now = _utc_now_iso()
        vals = self._record_values(record, bundle_path, now)
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO experiments(
                        id, title, created_at, updated_at, is_synthetic, video_path,
                        bundle_path, random_seed, notes, software_version, params_json,
                        solver_config_json, calibration_json, lyapunov_status,
                        lyapunov_exponent, observation_count, estimated_state_count,
                        forecast_count, energy_relative_drift, tags_json, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    vals,
                )
                self._sync_children(conn, record)
        except sqlite3.IntegrityError as exc:
            raise StorageError(f"Experiment ID {record.id!r} already exists: {exc}") from exc
        except sqlite3.Error as exc:
            raise StorageError(f"Failed inserting experiment {record.id!r}: {exc}") from exc
        return record.id

    def update(
        self,
        record: ExperimentRecord,
        bundle_path: str | Path | None = None,
    ) -> bool:
        """Update an existing experiment record. Returns True if a row was updated."""
        conn = self._require_conn()
        now = _utc_now_iso()
        s = record.summary_dict()
        # Preserve existing bundle_path if caller passes None
        if bundle_path is None:
            existing = conn.execute(
                "SELECT bundle_path FROM experiments WHERE id = ?", (record.id,)
            ).fetchone()
            resolved_bundle = existing["bundle_path"] if existing is not None else None
        else:
            resolved_bundle = str(Path(bundle_path))
        try:
            with conn:
                cur = conn.execute(
                    """
                    UPDATE experiments SET
                        title = ?,
                        created_at = ?,
                        updated_at = ?,
                        is_synthetic = ?,
                        video_path = ?,
                        bundle_path = ?,
                        random_seed = ?,
                        notes = ?,
                        software_version = ?,
                        params_json = ?,
                        solver_config_json = ?,
                        calibration_json = ?,
                        lyapunov_status = ?,
                        lyapunov_exponent = ?,
                        observation_count = ?,
                        estimated_state_count = ?,
                        forecast_count = ?,
                        energy_relative_drift = ?,
                        tags_json = ?,
                        metadata_json = ?
                    WHERE id = ?
                    """,
                    (
                        s["title"],
                        s["created_at"],
                        now,
                        int(s["is_synthetic"]),
                        s["video_path"],
                        resolved_bundle,
                        s["random_seed"],
                        s["notes"],
                        s["software_version"],
                        None if s["params"] is None else json.dumps(s["params"], sort_keys=True),
                        None
                        if s["solver_config"] is None
                        else json.dumps(s["solver_config"], sort_keys=True),
                        None
                        if s["calibration"] is None
                        else json.dumps(s["calibration"], sort_keys=True),
                        s["lyapunov_status"],
                        s["lyapunov_exponent"],
                        s["observation_count"],
                        s["estimated_state_count"],
                        s["forecast_count"],
                        s["energy_relative_drift"],
                        json.dumps(s["tags"]),
                        json.dumps(s["metadata"], sort_keys=True),
                        s["id"],
                    ),
                )
                if cur.rowcount == 0:
                    return False
                self._sync_children(conn, record)
                return True
        except sqlite3.Error as exc:
            raise StorageError(f"Failed updating experiment {record.id!r}: {exc}") from exc

    def upsert(
        self,
        record: ExperimentRecord,
        bundle_path: str | Path | None = None,
    ) -> str:
        """Insert or update an experiment record."""
        if self.get(record.id) is None:
            return self.insert(record, bundle_path=bundle_path)
        self.update(record, bundle_path=bundle_path)
        return record.id

    def get(self, experiment_id: str) -> dict[str, Any] | None:
        """Fetch an experiment summary row by ID, or None if not found."""
        conn = self._require_conn()
        row = conn.execute(
            "SELECT * FROM experiments WHERE id = ?",
            (experiment_id,),
        ).fetchone()
        return None if row is None else self._row_to_dict(row)

    def get_forecasts(self, experiment_id: str) -> list[dict[str, Any]]:
        """Return indexed forecast summaries for an experiment."""
        conn = self._require_conn()
        rows = conn.execute(
            """
            SELECT * FROM experiment_forecasts
            WHERE experiment_id = ?
            ORDER BY origin_time ASC
            """,
            (experiment_id,),
        ).fetchall()
        return [
            {
                "forecast_id": r["forecast_id"],
                "experiment_id": r["experiment_id"],
                "origin_time": r["origin_time"],
                "horizon_seconds": r["horizon_seconds"],
                "is_retrospective": bool(r["is_retrospective"]),
                "label": r["label"],
                "mae_m": r["mae_m"],
                "rmse_m": r["rmse_m"],
                "max_error_m": r["max_error_m"],
                "observed_horizon_s": r["observed_horizon_s"],
                "created_wall_time": r["created_wall_time"],
            }
            for r in rows
        ]

    def list_experiments(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        is_synthetic: bool | None = None,
        order_by: str = "created_at",
        descending: bool = True,
    ) -> list[dict[str, Any]]:
        """List registered experiments with validated sorting and pagination."""
        if order_by not in _ALLOWED_ORDER_COLUMNS:
            raise StorageError(
                f"Invalid order_by column {order_by!r}; allowed: {sorted(_ALLOWED_ORDER_COLUMNS)}"
            )
        direction = "DESC" if descending else "ASC"
        clauses: list[str] = []
        params: list[Any] = []
        if is_synthetic is not None:
            clauses.append("is_synthetic = ?")
            params.append(int(is_synthetic))
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM experiments {where_sql} ORDER BY {order_by} {direction} LIMIT ? OFFSET ?"
        params.extend([int(limit), int(offset)])
        rows = self._require_conn().execute(sql, params).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def search(
        self,
        query: str = "",
        *,
        is_synthetic: bool | None = None,
        tag: str | None = None,
        lyapunov_status: str | None = None,
        min_forecasts: int | None = None,
        created_after: str | None = None,
        created_before: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Search experiments using safe parameterized SQL filters."""
        clauses: list[str] = []
        params: list[Any] = []
        joins: list[str] = []

        if query:
            like = f"%{query}%"
            clauses.append("(e.id LIKE ? OR e.title LIKE ? OR e.notes LIKE ? OR e.tags_json LIKE ?)")
            params.extend([like, like, like, like])
        if is_synthetic is not None:
            clauses.append("e.is_synthetic = ?")
            params.append(int(is_synthetic))
        if tag is not None:
            joins.append("INNER JOIN experiment_tags t ON t.experiment_id = e.id")
            clauses.append("t.tag = ?")
            params.append(tag)
        if lyapunov_status is not None:
            clauses.append("e.lyapunov_status = ?")
            params.append(lyapunov_status)
        if min_forecasts is not None:
            clauses.append("e.forecast_count >= ?")
            params.append(int(min_forecasts))
        if created_after is not None:
            clauses.append("e.created_at >= ?")
            params.append(created_after)
        if created_before is not None:
            clauses.append("e.created_at <= ?")
            params.append(created_before)

        join_sql = " ".join(joins)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT DISTINCT e.* FROM experiments e {join_sql} {where_sql} "
            f"ORDER BY e.created_at DESC LIMIT ?"
        )
        params.append(int(limit))
        rows = self._require_conn().execute(sql, params).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def delete(self, experiment_id: str) -> bool:
        """Delete an experiment record and its cascaded forecast/tag rows."""
        conn = self._require_conn()
        try:
            with conn:
                cur = conn.execute("DELETE FROM experiments WHERE id = ?", (experiment_id,))
                return cur.rowcount > 0
        except sqlite3.Error as exc:
            raise StorageError(f"Failed deleting experiment {experiment_id!r}: {exc}") from exc

    def count(self, *, is_synthetic: bool | None = None) -> int:
        """Return total number of registered experiments."""
        conn = self._require_conn()
        if is_synthetic is None:
            row = conn.execute("SELECT COUNT(*) AS n FROM experiments").fetchone()
        else:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM experiments WHERE is_synthetic = ?",
                (int(is_synthetic),),
            ).fetchone()
        return int(row["n"])

    def save_and_register(
        self,
        record: ExperimentRecord,
        bundles_root: str | Path,
        *,
        array_format: str = "npz",
    ) -> Path:
        """Save an experiment bundle under `bundles_root/<record.id>` and register it."""
        bundle_dir = Path(bundles_root) / record.id
        record.save_bundle(bundle_dir, array_format=array_format)
        self.upsert(record, bundle_path=bundle_dir)
        return bundle_dir

    def load_record(self, experiment_id: str, *, verify_checksums: bool = True) -> ExperimentRecord:
        """Load the full `ExperimentRecord` from the bundle registered for `experiment_id`."""
        row = self.get(experiment_id)
        if row is None:
            raise StorageError(f"Experiment {experiment_id!r} not found in registry")
        bundle_path = row.get("bundle_path")
        if not bundle_path:
            raise StorageError(f"Experiment {experiment_id!r} has no associated bundle_path")
        return ExperimentRecord.load_bundle(bundle_path, verify_checksums=verify_checksums)
