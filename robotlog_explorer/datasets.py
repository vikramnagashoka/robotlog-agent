from __future__ import annotations

import json
import os
import re
import tarfile
import urllib.request
import urllib.parse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .importers import stable_id, write_csv


UCI_ROBOT_FAILURE_FILES = {
    "lp1": {
        "url": "https://kdd.ics.uci.edu/databases/robotfailure/lp1.data",
        "task": "approach_to_grasp_position",
        "description": "failures in approach to grasp position",
    },
    "lp2": {
        "url": "https://kdd.ics.uci.edu/databases/robotfailure/lp2.data",
        "task": "transfer_of_part",
        "description": "failures in transfer of a part",
    },
    "lp3": {
        "url": "https://kdd.ics.uci.edu/databases/robotfailure/lp3.data",
        "task": "part_position_after_transfer_failure",
        "description": "position of part after a transfer failure",
    },
    "lp4": {
        "url": "https://kdd.ics.uci.edu/databases/robotfailure/lp4.data",
        "task": "approach_to_ungrasp_position",
        "description": "failures in approach to ungrasp position",
    },
    "lp5": {
        "url": "https://kdd.ics.uci.edu/databases/robotfailure/lp5.data",
        "task": "motion_with_part",
        "description": "failures in motion with part",
    },
}


DATASET_CITATION = {
    "name": "Robot Execution Failures",
    "source": "UCI KDD Archive",
    "url": "https://kdd.ics.uci.edu/databases/robotfailure/robotfailure.html",
    "doi": "10.24432/C5M89N",
    "license": "CC BY 4.0 per UCI Machine Learning Repository metadata",
}

GUARDIAN_UR5_DATASET = {
    "name": "Guardian UR5 Failure Detection Validation Dataset",
    "dataset": "paulpacaud/ur5fail_val_dataset",
    "config": "metadata_execution",
    "split": "train",
    "url": "https://huggingface.co/datasets/paulpacaud/ur5fail_val_dataset",
    "license": "apache-2.0",
}


def fetch_uci_robot_failures(output_dir: str | Path, problems: list[str] | None = None) -> Path:
    root = Path(output_dir).expanduser().resolve()
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    selected = problems or list(UCI_ROBOT_FAILURE_FILES)

    for problem in selected:
        if problem not in UCI_ROBOT_FAILURE_FILES:
            raise ValueError(f"Unknown UCI robot failure problem: {problem}")
        target = raw_dir / f"{problem}.data"
        if not target.exists():
            download(UCI_ROBOT_FAILURE_FILES[problem]["url"], target)

    convert_uci_robot_failures(root, selected)
    (root / "dataset_citation.json").write_text(json.dumps(DATASET_CITATION, indent=2) + "\n")
    return root


def fetch_guardian_ur5_failures(
    output_dir: str | Path,
    max_rows: int = 30,
    download_images: bool = True,
) -> Path:
    root = Path(output_dir).expanduser().resolve()
    raw_dir = root / "raw"
    image_dir = root / "images"
    clip_dir = root / "clips"
    raw_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    clip_dir.mkdir(parents=True, exist_ok=True)

    rows = fetch_hf_rows(
        GUARDIAN_UR5_DATASET["dataset"],
        GUARDIAN_UR5_DATASET["config"],
        GUARDIAN_UR5_DATASET["split"],
        max_rows,
    )
    (raw_dir / "metadata_execution_rows.json").write_text(json.dumps(rows, indent=2) + "\n")
    records_root = root
    if download_images:
        ensure_guardian_records(root)

    robots = [
        {
            "id": "guardian-ur5",
            "name": "Guardian UR5 manipulation setup",
            "site": "Guardian failure detection dataset",
            "hardware_version": "ur5_multiview",
        }
    ]
    policies = [
        {
            "id": "guardian-reference-policy",
            "name": "guardian_failure_validation",
            "version": "metadata_execution",
            "created_at": "2025-01-01T00:00:00+00:00",
        }
    ]
    episodes: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    artifacts: list[dict[str, Any]] = []
    base = datetime(2025, 1, 1, tzinfo=timezone.utc)

    for row_index, item in enumerate(rows):
        row = item["row"]
        episode_id = f"guardian-ur5-{row_index:04d}"
        started = base + timedelta(minutes=row_index)
        success = int(row.get("execution_reward") or 0) == 1
        failure_mode = normalize_label(row.get("failure_mode") or "unknown")
        reason = row.get("failure_reason") or row.get("detailed_subtask_name") or failure_mode
        task_instruction = row.get("task_instruction") or row.get("taskvar") or "robot manipulation task"
        episodes.append(
            {
                "id": episode_id,
                "robot_id": "guardian-ur5",
                "policy_id": "guardian-reference-policy",
                "task_name": task_instruction,
                "started_at": started.isoformat(),
                "ended_at": (started + timedelta(seconds=12)).isoformat(),
                "outcome": "success" if success else "failed",
                "failure_reason": "" if success else failure_mode,
                "source_path": str(raw_dir / "metadata_execution_rows.json"),
            }
        )
        events.append(
            {
                "id": f"event-{episode_id}-failure",
                "episode_id": episode_id,
                "timestamp": started.isoformat(),
                "event_type": "GROUND_TRUTH_SUCCESS" if success else "ANNOTATED_FAILURE",
                "severity": "info" if success else "error",
                "message": f"{row.get('failure_mode')}: {reason}",
                "source_path": str(raw_dir / "metadata_execution_rows.json"),
            }
        )
        plan = row.get("plan") or []
        for step_index, step in enumerate(plan):
            events.append(
                {
                    "id": f"event-{episode_id}-plan-{step_index}",
                    "episode_id": episode_id,
                    "timestamp": (started + timedelta(seconds=step_index + 1)).isoformat(),
                    "event_type": "TASK_PLAN_STEP",
                    "severity": "info",
                    "message": str(step),
                    "source_path": str(raw_dir / "metadata_execution_rows.json"),
                }
            )
        for metric_name in ("reward", "execution_reward", "planning_reward"):
            metrics.append(
                {
                    "id": f"metric-{episode_id}-{metric_name}",
                    "episode_id": episode_id,
                    "metric_name": metric_name,
                    "metric_value": float(row.get(metric_name) or 0),
                    "unit": "bool",
                    "source_path": str(raw_dir / "metadata_execution_rows.json"),
                }
            )
        metrics.extend(
            [
                {
                    "id": f"metric-{episode_id}-image_count",
                    "episode_id": episode_id,
                    "metric_name": "image_count",
                    "metric_value": float(len(row.get("images") or [])),
                    "unit": "frames",
                    "source_path": str(raw_dir / "metadata_execution_rows.json"),
                },
                {
                    "id": f"metric-{episode_id}-plan_steps",
                    "episode_id": episode_id,
                    "metric_name": "plan_steps",
                    "metric_value": float(len(plan)),
                    "unit": "steps",
                    "source_path": str(raw_dir / "metadata_execution_rows.json"),
                },
            ]
        )

        local_images = []
        for image_index, image_path in enumerate(row.get("images") or []):
            local_path = records_root / image_path
            if download_images and not local_path.exists():
                local_path = image_dir / image_path
                if not local_path.exists():
                    local_path.parent.mkdir(parents=True, exist_ok=True)
                    image_url = hf_resolve_url(GUARDIAN_UR5_DATASET["dataset"], image_path)
                    download(image_url, local_path)
            uri = str(local_path if download_images else hf_resolve_url(GUARDIAN_UR5_DATASET["dataset"], image_path))
            local_images.append(uri)
            artifacts.append(
                {
                    "id": f"artifact-{episode_id}-image-{image_index:02d}",
                    "episode_id": episode_id,
                    "artifact_type": "image",
                    "storage_uri": uri,
                    "source_path": str(raw_dir / "metadata_execution_rows.json"),
                }
            )
        clip_path = clip_dir / f"{episode_id}.html"
        write_flipbook_clip(clip_path, episode_id, task_instruction, row.get("failure_mode") or "", reason, local_images)
        artifacts.append(
            {
                "id": f"artifact-{episode_id}-clip",
                "episode_id": episode_id,
                "artifact_type": "html_clip",
                "storage_uri": str(clip_path),
                "source_path": str(raw_dir / "metadata_execution_rows.json"),
            }
        )

    write_csv(root / "robots.csv", robots)
    write_csv(root / "policies.csv", policies)
    write_csv(root / "episodes.csv", episodes)
    write_csv(root / "events.csv", events)
    write_csv(root / "metrics.csv", metrics)
    write_csv(root / "artifacts.csv", artifacts)
    (root / "dataset_citation.json").write_text(json.dumps(GUARDIAN_UR5_DATASET, indent=2) + "\n")
    return root


def ensure_guardian_records(root: Path) -> None:
    marker = root / "records"
    if marker.exists():
        return
    archive = root / "raw" / "records.tar.gz"
    if not archive.exists():
        download(hf_resolve_url(GUARDIAN_UR5_DATASET["dataset"], "records.tar.gz"), archive)
    with tarfile.open(archive, "r:gz") as tar:
        safe_extract(tar, root)


def safe_extract(tar: tarfile.TarFile, target: Path) -> None:
    target = target.resolve()
    for member in tar.getmembers():
        member_path = (target / member.name).resolve()
        if not str(member_path).startswith(str(target)):
            raise ValueError(f"Unsafe archive member: {member.name}")
    tar.extractall(target)


def fetch_hf_rows(dataset: str, config: str, split: str, length: int) -> list[dict[str, Any]]:
    params = urllib.parse.urlencode(
        {
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": 0,
            "length": length,
        }
    )
    url = f"https://datasets-server.huggingface.co/rows?{params}"
    target = json.loads(read_url(url).decode("utf-8"))
    return target["rows"][:length]


def read_url(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "robotlog-explorer/0.1"})
    with urllib.request.urlopen(req, timeout=45) as response:
        return response.read()


def hf_resolve_url(dataset: str, repo_path: str) -> str:
    quoted = "/".join(urllib.parse.quote(part) for part in repo_path.split("/"))
    return f"https://huggingface.co/datasets/{dataset}/resolve/main/{quoted}"


def download(url: str, target: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "robotlog-explorer/0.1"})
    with urllib.request.urlopen(req, timeout=30) as response:
        target.write_bytes(response.read())


def write_flipbook_clip(
    path: Path,
    episode_id: str,
    task_instruction: str,
    failure_mode: str,
    failure_reason: str,
    images: list[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rel_images = [
        os.path.relpath(Path(image).resolve(), path.parent.resolve())
        if Path(image).exists()
        else image
        for image in images
    ]
    frames = "\n".join(
        f'<img src="{html_escape(src)}" alt="frame {i}" />'
        for i, src in enumerate(rel_images)
    )
    path.write_text(
        f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{html_escape(episode_id)} failure clip</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 18px; background: #101417; color: #f5f7f8; }}
    h1 {{ font-size: 18px; margin: 0 0 6px; }}
    p {{ margin: 4px 0; color: #c9d4d9; }}
    .strip {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; margin-top: 16px; }}
    img {{ width: 100%; border: 1px solid #36454d; border-radius: 6px; background: #000; }}
  </style>
</head>
<body>
  <h1>{html_escape(episode_id)}</h1>
  <p>{html_escape(task_instruction)}</p>
  <p>{html_escape(failure_mode)} {html_escape(failure_reason)}</p>
  <div class="strip">{frames}</div>
</body>
</html>
""",
        encoding="utf-8",
    )


def html_escape(value: object) -> str:
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def convert_uci_robot_failures(root: Path, problems: list[str]) -> dict[str, int]:
    robots = [
        {
            "id": "uci-assembly-robot",
            "name": "UCI assembly robot",
            "site": "UCI Robot Execution Failures",
            "hardware_version": "force_torque_sensor_dataset",
        }
    ]
    policies = [
        {
            "id": "uci-supervised-execution",
            "name": "supervised_assembly_execution",
            "version": "uci-1999",
            "created_at": "1999-04-23T00:00:00+00:00",
        }
    ]
    episodes: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    telemetry: list[dict[str, Any]] = []
    artifacts: list[dict[str, Any]] = []
    base = datetime(1999, 4, 23, tzinfo=timezone.utc)

    for problem_index, problem in enumerate(problems):
        meta = UCI_ROBOT_FAILURE_FILES[problem]
        source = root / "raw" / f"{problem}.data"
        records = parse_uci_robot_failure_file(source)
        artifacts.append(
            {
                "id": stable_id("uci-raw", source),
                "episode_id": "",
                "artifact_type": "uci_robot_failure_raw",
                "storage_uri": str(source),
                "source_path": str(source),
            }
        )
        for sample_index, record in enumerate(records, start=1):
            label = record["label"]
            failure_reason = normalize_label(label)
            is_success = label in {"normal", "ok"}
            episode_id = f"uci-{problem}-{sample_index:04d}"
            started = base + timedelta(days=problem_index, seconds=sample_index)
            ended = started + timedelta(milliseconds=315)
            rows = record["samples"]
            max_abs_force = max(max(abs(row[i]) for i in range(3)) for row in rows)
            max_abs_torque = max(max(abs(row[i]) for i in range(3, 6)) for row in rows)
            mean_abs_force = sum(sum(abs(row[i]) for i in range(3)) for row in rows) / (len(rows) * 3)
            mean_abs_torque = sum(sum(abs(row[i]) for i in range(3, 6)) for row in rows) / (len(rows) * 3)

            episodes.append(
                {
                    "id": episode_id,
                    "robot_id": "uci-assembly-robot",
                    "policy_id": "uci-supervised-execution",
                    "task_name": meta["task"],
                    "started_at": started.isoformat(),
                    "ended_at": ended.isoformat(),
                    "outcome": "success" if is_success else "failed",
                    "failure_reason": "" if is_success else failure_reason,
                    "source_path": str(source),
                }
            )
            events.append(
                {
                    "id": f"event-{episode_id}-label",
                    "episode_id": episode_id,
                    "timestamp": started.isoformat(),
                    "event_type": "ROBOT_EXECUTION_NORMAL" if is_success else "ROBOT_EXECUTION_FAILURE",
                    "severity": "info" if is_success else "error",
                    "message": f"{problem.upper()} {meta['description']}: {label}",
                    "source_path": str(source),
                }
            )
            for metric_name, value, unit in (
                ("failure_detected", 0.0 if is_success else 1.0, "bool"),
                ("max_abs_force", max_abs_force, "sensor_units"),
                ("max_abs_torque", max_abs_torque, "sensor_units"),
                ("mean_abs_force", mean_abs_force, "sensor_units"),
                ("mean_abs_torque", mean_abs_torque, "sensor_units"),
            ):
                metrics.append(
                    {
                        "id": f"metric-{episode_id}-{metric_name}",
                        "episode_id": episode_id,
                        "metric_name": metric_name,
                        "metric_value": value,
                        "unit": unit,
                        "source_path": str(source),
                    }
                )
            for t, values in enumerate(rows):
                timestamp = started + timedelta(milliseconds=21 * t)
                fx, fy, fz, tx, ty, tz = values
                telemetry.append(
                    {
                        "id": f"tel-{episode_id}-{t:02d}",
                        "timestamp": timestamp.isoformat(),
                        "episode_id": episode_id,
                        "subsystem": "force_torque_sensor",
                        "joint_name": "wrist_ft_sensor",
                        "position": "",
                        "velocity": "",
                        "torque": max(abs(tx), abs(ty), abs(tz)),
                        "force_x": fx,
                        "force_y": fy,
                        "force_z": fz,
                        "torque_x": tx,
                        "torque_y": ty,
                        "torque_z": tz,
                        "torque_limit": "",
                        "temperature": "",
                        "source_path": str(source),
                    }
                )

    write_csv(root / "robots.csv", robots)
    write_csv(root / "policies.csv", policies)
    write_csv(root / "episodes.csv", episodes)
    write_csv(root / "events.csv", events)
    write_csv(root / "metrics.csv", metrics)
    write_csv(root / "telemetry.csv", telemetry)
    write_csv(root / "artifacts.csv", artifacts)
    return {
        "robots": len(robots),
        "policies": len(policies),
        "episodes": len(episodes),
        "events": len(events),
        "metrics": len(metrics),
        "telemetry": len(telemetry),
        "artifacts": len(artifacts),
    }


def parse_uci_robot_failure_file(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for raw_line in path.read_text(errors="replace").splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            continue
        if not raw_line.startswith(("\t", " ")):
            if current is not None:
                validate_record(current, path)
                records.append(current)
            current = {"label": line.strip(), "samples": []}
            continue
        if current is None:
            continue
        values = [int(part) for part in line.split()]
        if len(values) != 6:
            raise ValueError(f"Expected 6 force/torque values in {path}, got {len(values)}")
        current["samples"].append(values)
    if current is not None:
        validate_record(current, path)
        records.append(current)
    return records


def validate_record(record: dict[str, Any], path: Path) -> None:
    if len(record["samples"]) != 15:
        raise ValueError(f"Expected 15 samples for {record['label']} in {path}, got {len(record['samples'])}")


def normalize_label(label: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
    return cleaned or "unknown"
