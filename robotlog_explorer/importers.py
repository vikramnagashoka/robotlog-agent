from __future__ import annotations

import csv
import hashlib
import json
import random
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .storage import LocalStore


CANONICAL_TABLES = {
    "robots",
    "policies",
    "episodes",
    "events",
    "metrics",
    "telemetry",
    "artifacts",
}

ARTIFACT_SUFFIXES = {".bag", ".db3", ".mcap", ".mp4", ".mov", ".png", ".jpg", ".jpeg"}


def stable_id(*parts: object) -> str:
    raw = "|".join(str(part) for part in parts)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def checksum(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def index_path(store: LocalStore, path: str | Path) -> dict[str, int]:
    root = Path(path).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(root)
    store.init()
    files = [root] if root.is_file() else [p for p in root.rglob("*") if p.is_file()]
    totals = {table: 0 for table in CANONICAL_TABLES}
    for file_path in files:
        imported = import_file(store, file_path)
        for key, value in imported.items():
            totals[key] = totals.get(key, 0) + value
    return {k: v for k, v in totals.items() if v}


def import_file(store: LocalStore, path: Path) -> dict[str, int]:
    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            counts = import_csv(store, path)
        elif suffix in {".jsonl", ".ndjson"}:
            counts = import_jsonl(store, path)
        elif suffix == ".json":
            counts = import_json(store, path)
        elif suffix in ARTIFACT_SUFFIXES:
            counts = register_artifact(store, path)
        else:
            counts = {}
        record_source(store, path, suffix.lstrip(".") or "unknown", "indexed", "")
        return counts
    except Exception as exc:
        record_source(store, path, suffix.lstrip(".") or "unknown", "failed", str(exc))
        raise


def record_source(store: LocalStore, path: Path, source_type: str, status: str, message: str) -> None:
    now = datetime.now(timezone.utc).isoformat()
    size_sig = f"{path.stat().st_size}:{path.stat().st_mtime_ns}" if path.exists() else "missing"
    store.upsert_many(
        "indexed_sources",
        [
            {
                "id": stable_id(path),
                "source_path": str(path),
                "source_type": source_type,
                "checksum": stable_id(path, size_sig),
                "status": status,
                "indexed_at": now,
                "message": message,
            }
        ],
    )


def table_from_file(path: Path, rows: list[dict[str, Any]]) -> str | None:
    stem = path.stem.lower()
    if stem in CANONICAL_TABLES:
        return stem
    keys = set(rows[0]) if rows else set()
    if {"episode_id", "timestamp", "event_type"} <= keys:
        return "events"
    if {"episode_id", "metric_name", "metric_value"} <= keys:
        return "metrics"
    if {"episode_id", "timestamp", "torque"} <= keys:
        return "telemetry"
    if {"started_at", "ended_at", "outcome"} & keys and "episode_id" not in keys:
        return "episodes"
    return None


def normalize_rows(table: str, rows: list[dict[str, Any]], source: Path) -> list[dict[str, Any]]:
    normalized = []
    for i, row in enumerate(rows):
        clean = {str(k).strip(): value for k, value in row.items()}
        if "id" not in clean or not clean["id"]:
            clean["id"] = stable_id(source, table, i, clean)
        if table == "episodes":
            clean.setdefault("source_path", str(source))
        elif table in {"events", "metrics", "telemetry", "artifacts"}:
            clean.setdefault("source_path", str(source))
        if table == "metrics" and "metric_value" in clean:
            clean["metric_value"] = to_float(clean["metric_value"])
        if table == "telemetry":
            for key in (
                "position",
                "velocity",
                "torque",
                "force_x",
                "force_y",
                "force_z",
                "torque_x",
                "torque_y",
                "torque_z",
                "torque_limit",
                "temperature",
            ):
                if key in clean:
                    clean[key] = to_float(clean[key])
        normalized.append(clean)
    return normalized


def to_float(value: Any) -> float | None:
    if value in ("", None):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def import_csv(store: LocalStore, path: Path) -> dict[str, int]:
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {}
    table = table_from_file(path, rows)
    if not table:
        return register_artifact(store, path)
    clean = normalize_rows(table, rows, path)
    return {table: store.upsert_many(table, clean)}


def import_jsonl(store: LocalStore, path: Path) -> dict[str, int]:
    rows = []
    with path.open() as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        return {}
    table = table_from_file(path, rows)
    if not table:
        return register_artifact(store, path)
    clean = normalize_rows(table, rows, path)
    return {table: store.upsert_many(table, clean)}


def import_json(store: LocalStore, path: Path) -> dict[str, int]:
    raw = json.loads(path.read_text())
    totals: dict[str, int] = {}
    if isinstance(raw, dict):
        for table, rows in raw.items():
            if table in CANONICAL_TABLES and isinstance(rows, list):
                totals[table] = store.upsert_many(table, normalize_rows(table, rows, path))
    return totals or register_artifact(store, path)


def register_artifact(store: LocalStore, path: Path, episode_id: str | None = None) -> dict[str, int]:
    artifact_type = path.suffix.lower().lstrip(".") or "file"
    row = {
        "id": stable_id("artifact", path),
        "episode_id": episode_id,
        "artifact_type": artifact_type,
        "storage_uri": str(path),
        "source_path": str(path),
    }
    return {"artifacts": store.upsert_many("artifacts", [row])}


def generate_synthetic_dataset(output_dir: str | Path, episodes: int = 80) -> Path:
    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    random.seed(7)
    now = datetime.now(timezone.utc).replace(microsecond=0)
    robots = [
        {"id": "robot-a", "name": "Atlas Cell A", "site": "lab-west", "hardware_version": "arm-v4"},
        {"id": "robot-b", "name": "Atlas Cell B", "site": "lab-west", "hardware_version": "arm-v4"},
    ]
    policies = [
        {"id": "policy-v2-1", "name": "bin-pick", "version": "v2.1", "created_at": (now - timedelta(days=20)).isoformat()},
        {"id": "policy-v2-3", "name": "bin-pick", "version": "v2.3", "created_at": (now - timedelta(days=5)).isoformat()},
    ]
    episode_rows = []
    event_rows = []
    metric_rows = []
    telemetry_rows = []
    for n in range(episodes):
        policy = policies[n % len(policies)]
        robot = robots[n % len(robots)]
        started = now - timedelta(hours=n * 2)
        ep_id = f"ep-{n:04d}"
        success_bias = 0.68 if policy["version"] == "v2.1" else 0.82
        grasp_success = 1.0 if random.random() < success_bias else 0.0
        torque_limit = 42.0
        spike = n % 9 == 0
        outcome = "success" if grasp_success and not spike else "failed"
        failure = "" if outcome == "success" else ("left_arm_torque_limit" if spike else "object_drop")
        episode_rows.append(
            {
                "id": ep_id,
                "robot_id": robot["id"],
                "policy_id": policy["id"],
                "task_name": "bin_pick",
                "started_at": started.isoformat(),
                "ended_at": (started + timedelta(minutes=6)).isoformat(),
                "outcome": outcome,
                "failure_reason": failure,
                "source_path": str(root),
            }
        )
        event_rows.append(
            {
                "id": f"event-{ep_id}-start",
                "episode_id": ep_id,
                "timestamp": started.isoformat(),
                "event_type": "GRASP_ATTEMPT_STARTED",
                "severity": "info",
                "message": "grasp attempt started",
                "source_path": str(root),
            }
        )
        if spike:
            event_rows.append(
                {
                    "id": f"event-{ep_id}-torque",
                    "episode_id": ep_id,
                    "timestamp": (started + timedelta(minutes=2)).isoformat(),
                    "event_type": "LEFT_ARM_TORQUE_LIMIT_EXCEEDED",
                    "severity": "error",
                    "message": "measured left arm torque exceeded configured limit",
                    "source_path": str(root),
                }
            )
        metric_rows.extend(
            [
                {
                    "id": f"metric-{ep_id}-grasp",
                    "episode_id": ep_id,
                    "metric_name": "grasp_success",
                    "metric_value": grasp_success,
                    "unit": "bool",
                    "source_path": str(root),
                },
                {
                    "id": f"metric-{ep_id}-max-torque",
                    "episode_id": ep_id,
                    "metric_name": "max_left_arm_torque",
                    "metric_value": 48.0 if spike else random.uniform(20.0, 39.0),
                    "unit": "Nm",
                    "source_path": str(root),
                },
            ]
        )
        for t in range(6):
            torque = random.uniform(18, 37)
            if spike and t == 2:
                torque = random.uniform(43, 51)
            telemetry_rows.append(
                {
                    "id": f"tel-{ep_id}-{t}",
                    "timestamp": (started + timedelta(minutes=t)).isoformat(),
                    "episode_id": ep_id,
                    "subsystem": "left_arm",
                    "joint_name": "left_wrist_roll",
                    "position": random.uniform(-1.0, 1.0),
                    "velocity": random.uniform(0.0, 2.0),
                    "torque": torque,
                    "torque_limit": torque_limit,
                    "temperature": random.uniform(34, 51),
                    "source_path": str(root),
                }
            )
    write_csv(root / "robots.csv", robots)
    write_csv(root / "policies.csv", policies)
    write_csv(root / "episodes.csv", episode_rows)
    write_csv(root / "events.csv", event_rows)
    write_csv(root / "metrics.csv", metric_rows)
    write_csv(root / "telemetry.csv", telemetry_rows)
    return root


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
