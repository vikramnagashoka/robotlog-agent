from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any


SCHEMA: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS robots (
      id TEXT PRIMARY KEY,
      name TEXT,
      site TEXT,
      hardware_version TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS policies (
      id TEXT PRIMARY KEY,
      name TEXT,
      version TEXT,
      created_at TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS episodes (
      id TEXT PRIMARY KEY,
      robot_id TEXT,
      policy_id TEXT,
      task_name TEXT,
      started_at TEXT,
      ended_at TEXT,
      outcome TEXT,
      failure_reason TEXT,
      source_path TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS events (
      id TEXT PRIMARY KEY,
      episode_id TEXT,
      timestamp TEXT,
      event_type TEXT,
      severity TEXT,
      message TEXT,
      source_path TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS metrics (
      id TEXT PRIMARY KEY,
      episode_id TEXT,
      metric_name TEXT,
      metric_value REAL,
      unit TEXT,
      source_path TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS telemetry (
      id TEXT PRIMARY KEY,
      timestamp TEXT,
      episode_id TEXT,
      subsystem TEXT,
      joint_name TEXT,
      position REAL,
      velocity REAL,
      torque REAL,
      force_x REAL,
      force_y REAL,
      force_z REAL,
      torque_x REAL,
      torque_y REAL,
      torque_z REAL,
      torque_limit REAL,
      temperature REAL,
      source_path TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS artifacts (
      id TEXT PRIMARY KEY,
      episode_id TEXT,
      artifact_type TEXT,
      storage_uri TEXT,
      source_path TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS indexed_sources (
      id TEXT PRIMARY KEY,
      source_path TEXT UNIQUE,
      source_type TEXT,
      checksum TEXT,
      status TEXT,
      indexed_at TEXT,
      message TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS investigations (
      id TEXT PRIMARY KEY,
      question TEXT,
      answer TEXT,
      sql_used TEXT,
      created_at TEXT,
      model_runtime TEXT,
      model_name TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS model_runs (
      id TEXT PRIMARY KEY,
      runtime TEXT,
      model TEXT,
      prompt_chars INTEGER,
      status TEXT,
      latency_ms INTEGER,
      created_at TEXT,
      error TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS investigation_plans (
      id TEXT PRIMARY KEY,
      question TEXT,
      plan_json TEXT,
      diagram_json TEXT,
      planner_json TEXT,
      status TEXT,
      created_at TEXT,
      updated_at TEXT,
      executed_at TEXT,
      answer TEXT,
      sql_used TEXT
    )
    """,
)


class LocalStore:
    def __init__(self, workspace: str | Path = ".robotlog") -> None:
        self.workspace = Path(workspace).expanduser().resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.db_path = self.workspace / "robotlog.sqlite"

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init(self) -> None:
        with self.connect() as conn:
            for statement in SCHEMA:
                conn.execute(statement)
            self._ensure_indexes(conn)

    def _ensure_indexes(self, conn: sqlite3.Connection) -> None:
        self._ensure_columns(conn)
        indexes = (
            "CREATE INDEX IF NOT EXISTS idx_events_episode ON events(episode_id)",
            "CREATE INDEX IF NOT EXISTS idx_events_type_time ON events(event_type, timestamp)",
            "CREATE INDEX IF NOT EXISTS idx_metrics_name ON metrics(metric_name)",
            "CREATE INDEX IF NOT EXISTS idx_telemetry_episode_time ON telemetry(episode_id, timestamp)",
            "CREATE INDEX IF NOT EXISTS idx_episodes_policy ON episodes(policy_id)",
        )
        for statement in indexes:
            conn.execute(statement)

    def _ensure_columns(self, conn: sqlite3.Connection) -> None:
        desired = {
            "telemetry": {
                "force_x": "REAL",
                "force_y": "REAL",
                "force_z": "REAL",
                "torque_x": "REAL",
                "torque_y": "REAL",
                "torque_z": "REAL",
            }
        }
        for table, columns in desired.items():
            existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
            for name, sql_type in columns.items():
                if name not in existing:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {sql_type}")

    def upsert_many(self, table: str, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        allowed = set(self.schema().get(table, []))
        clean_rows = []
        for row in rows:
            clean = {k: v for k, v in row.items() if k in allowed}
            if clean:
                clean_rows.append(clean)
        if not clean_rows:
            return 0
        columns = sorted({key for row in clean_rows for key in row})
        placeholders = ", ".join("?" for _ in columns)
        assignments = ", ".join(f"{col}=excluded.{col}" for col in columns if col != "id")
        sql = (
            f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholders}) "
            f"ON CONFLICT(id) DO UPDATE SET {assignments}"
        )
        values = [tuple(row.get(col) for col in columns) for row in clean_rows]
        with self.connect() as conn:
            conn.executemany(sql, values)
        return len(clean_rows)

    def query(self, sql: str, params: tuple[Any, ...] = (), limit: int = 200) -> list[dict[str, Any]]:
        limited_sql = sql.strip().rstrip(";")
        if " limit " not in f" {limited_sql.lower()} ":
            limited_sql = f"{limited_sql} LIMIT {int(limit)}"
        with self.connect() as conn:
            rows = conn.execute(limited_sql, params).fetchall()
        return [dict(row) for row in rows]

    def schema(self) -> dict[str, list[str]]:
        with self.connect() as conn:
            tables = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            ).fetchall()
            result: dict[str, list[str]] = {}
            for table in tables:
                name = table["name"]
                result[name] = [row["name"] for row in conn.execute(f"PRAGMA table_info({name})")]
            return result

    def counts(self) -> dict[str, int]:
        result = {}
        with self.connect() as conn:
            for table in self.schema():
                result[table] = conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()["n"]
        return result
