from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .storage import LocalStore


BLOCKED_SQL = re.compile(
    r"\b(insert|update|delete|drop|alter|truncate|attach|detach|pragma|vacuum|replace|create)\b",
    re.IGNORECASE,
)

ALLOWED_TABLES = {
    "robots",
    "policies",
    "episodes",
    "events",
    "metrics",
    "telemetry",
    "artifacts",
    "indexed_sources",
}


class QuerySafetyError(ValueError):
    pass


@dataclass
class QueryResult:
    sql: str
    rows: list[dict[str, Any]]
    row_count: int


class RobotLogTools:
    def __init__(self, store: LocalStore) -> None:
        self.store = store

    def list_schema(self) -> dict[str, list[str]]:
        return {
            table: columns
            for table, columns in self.store.schema().items()
            if table in ALLOWED_TABLES
        }

    def get_metric_definitions(self) -> list[dict[str, Any]]:
        sql = """
        SELECT metric_name, unit, COUNT(*) AS samples
        FROM metrics
        GROUP BY metric_name, unit
        ORDER BY metric_name
        """
        return self.store.query(sql, limit=200)

    def run_readonly_sql(self, sql: str, params: tuple[Any, ...] = (), limit: int = 200) -> QueryResult:
        safe_sql = validate_readonly_sql(sql, self.list_schema(), limit)
        rows = self.store.query(safe_sql, params=params, limit=limit)
        return QueryResult(sql=safe_sql, rows=rows, row_count=len(rows))

    def search_events(self, text: str = "", severity: str = "", limit: int = 100) -> QueryResult:
        filters = []
        params: list[Any] = []
        if text:
            filters.append("(event_type LIKE ? OR message LIKE ?)")
            params.extend([f"%{text}%", f"%{text}%"])
        if severity:
            filters.append("severity = ?")
            params.append(severity)
        where = f"WHERE {' AND '.join(filters)}" if filters else ""
        sql = f"""
        SELECT e.*, ep.task_name, ep.outcome
        FROM events e
        LEFT JOIN episodes ep ON ep.id = e.episode_id
        {where}
        ORDER BY e.timestamp DESC
        """
        return self.run_readonly_sql(sql, tuple(params), limit)

    def get_episode_timeline(self, episode_id: str) -> dict[str, Any]:
        episode = self.store.query("SELECT * FROM episodes WHERE id = ?", (episode_id,), limit=1)
        events = self.store.query(
            "SELECT * FROM events WHERE episode_id = ? ORDER BY timestamp",
            (episode_id,),
            limit=500,
        )
        metrics = self.store.query(
            "SELECT * FROM metrics WHERE episode_id = ? ORDER BY metric_name",
            (episode_id,),
            limit=500,
        )
        telemetry = self.store.query(
            """
            SELECT timestamp, subsystem, joint_name, torque, torque_limit, temperature
            FROM telemetry
            WHERE episode_id = ?
            ORDER BY timestamp
            """,
            (episode_id,),
            limit=500,
        )
        artifacts = self.store.query(
            "SELECT * FROM artifacts WHERE episode_id = ? OR episode_id IS NULL",
            (episode_id,),
            limit=100,
        )
        return {
            "episode": episode[0] if episode else None,
            "events": events,
            "metrics": metrics,
            "telemetry": telemetry,
            "artifacts": artifacts,
        }

    def compare_metric(self, metric_name: str, group_by: str = "policy", limit: int = 100) -> QueryResult:
        if group_by not in {"policy", "robot", "task"}:
            raise QuerySafetyError("group_by must be one of: policy, robot, task")
        group_expr = {
            "policy": "p.version",
            "robot": "r.name",
            "task": "e.task_name",
        }[group_by]
        sql = f"""
        SELECT {group_expr} AS group_name,
               AVG(m.metric_value) AS average_value,
               COUNT(*) AS samples
        FROM metrics m
        JOIN episodes e ON e.id = m.episode_id
        LEFT JOIN policies p ON p.id = e.policy_id
        LEFT JOIN robots r ON r.id = e.robot_id
        WHERE m.metric_name = ?
        GROUP BY {group_expr}
        ORDER BY group_name
        """
        return self.run_readonly_sql(sql, (metric_name,), limit)

    def get_artifact_reference(self, artifact_id: str) -> dict[str, Any] | None:
        rows = self.store.query("SELECT * FROM artifacts WHERE id = ?", (artifact_id,), limit=1)
        return rows[0] if rows else None


def validate_readonly_sql(sql: str, schema: dict[str, list[str]], limit: int = 200) -> str:
    stripped = sql.strip().rstrip(";")
    lowered = stripped.lower()
    if not lowered.startswith("select"):
        raise QuerySafetyError("Only SELECT queries are allowed")
    if ";" in stripped:
        raise QuerySafetyError("Multiple SQL statements are not allowed")
    if BLOCKED_SQL.search(stripped):
        raise QuerySafetyError("Query contains blocked SQL keywords")
    referenced = set(re.findall(r"\b(?:from|join)\s+([a-zA-Z_][\w]*)", lowered))
    unknown = referenced - set(schema)
    if unknown:
        raise QuerySafetyError(f"Query references unknown or disallowed tables: {', '.join(sorted(unknown))}")
    if " telemetry" in f" {lowered}" and " where " not in f" {lowered} ":
        raise QuerySafetyError("Telemetry queries must include a WHERE clause")
    if " limit " not in f" {lowered} ":
        stripped = f"{stripped} LIMIT {int(limit)}"
    return stripped
