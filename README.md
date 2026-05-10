# RobotLog Agent

Local-first LLM robot log explorer for robotics engineers. It indexes logs from user-owned storage, keeps derived state in a local workspace, and lets engineers query episodes, events, metrics, and telemetry through a CLI plus browser UI.

This implementation is intentionally runnable with the Python standard library. The architecture keeps hooks for DuckDB, FastAPI, Next.js, Ollama, llama.cpp, and vLLM, but the MVP works without downloading dependencies.

## What Is Implemented

- `robotlog init` creates a local workspace with model runtime config.
- `robotlog demo-data` generates synthetic robot CSV logs.
- `robotlog fetch-dataset uci-robot-failures` downloads and normalizes a real open robot failure dataset.
- `robotlog index /path/to/logs` scans CSV, JSONL, JSON, ROS bag-like artifacts, videos, and images.
- `robotlog ask "..."` answers common local analytics questions from the terminal.
- `robotlog serve` starts a local browser UI at `http://127.0.0.1:8765`.
- `robotlog models` checks the configured local LLM endpoint.
- Local runtime adapter supports Ollama plus OpenAI-compatible llama.cpp/vLLM endpoints.
- SQL safety blocks mutation, multi-statement SQL, and unbounded telemetry scans.

## Quick Start

```bash
python3 -m robotlog_explorer.cli --workspace .robotlog init
python3 -m robotlog_explorer.cli demo-data --output examples/synthetic_logs --episodes 80
python3 -m robotlog_explorer.cli --workspace .robotlog index examples/synthetic_logs
python3 -m robotlog_explorer.cli --workspace .robotlog ask "Compare grasp success rates between policy v2.1 and v2.3"
python3 -m robotlog_explorer.cli --workspace .robotlog serve
```

Open `http://127.0.0.1:8765`.

## Real Open Dataset

The easiest real dataset for exercising the explorer is UCI's Robot Execution Failures dataset. It contains robot force/torque measurements after failure detection, with 15 samples per failure instance across five learning problems.

For richer recent failure analysis, use the Guardian UR5 validation split. It includes task instructions, failure modes, subtask names, reward labels, plans, and multi-view image sequences. The importer downloads the images and creates local HTML flipbook clips per episode.

```bash
python3 -m robotlog_explorer.cli --workspace .robotlog fetch-dataset guardian-ur5-failures \
  --output examples/guardian_ur5_failures \
  --index
```

Useful test questions:

```bash
python3 -m robotlog_explorer.cli --workspace .robotlog ask "What are the most common failure reasons?"
python3 -m robotlog_explorer.cli --workspace .robotlog ask "Compare execution_reward by task"
```

Dataset source: Hugging Face `paulpacaud/ur5fail_val_dataset`, Guardian Failure Detection Dataset, https://huggingface.co/datasets/paulpacaud/ur5fail_val_dataset.

Fetch, normalize, and index all five files:

```bash
python3 -m robotlog_explorer.cli --workspace .robotlog fetch-dataset uci-robot-failures \
  --output examples/uci_robot_failures \
  --index
```

Fetch only LP1:

```bash
python3 -m robotlog_explorer.cli fetch-dataset uci-robot-failures \
  --output examples/uci_robot_failures_lp1 \
  --problems lp1
```

The converter maps each failure instance to an episode, creates one event with the class label, stores the 15 force/torque samples as telemetry, and derives metrics such as `failure_detected`, `max_abs_force`, `max_abs_torque`, `mean_abs_force`, and `mean_abs_torque`.

Useful test questions:

```bash
python3 -m robotlog_explorer.cli --workspace .robotlog ask "What are the most common failure reasons?"
python3 -m robotlog_explorer.cli --workspace .robotlog ask "Show recent failed robot episodes"
python3 -m robotlog_explorer.cli --workspace .robotlog ask "Compare failure_detected by task"
```

Dataset source: UCI KDD Archive, Robot Execution Failures, https://kdd.ics.uci.edu/databases/robotfailure/robotfailure.html. UCI lists the dataset DOI as `10.24432/C5M89N` and license as CC BY 4.0.

## Local LLM Configuration

Default config uses Ollama:

```json
{
  "runtime": "ollama",
  "base_url": "http://localhost:11434",
  "model": "gpt-oss:20b"
}
```

For vLLM or llama.cpp, initialize with an OpenAI-compatible endpoint:

```bash
python3 -m robotlog_explorer.cli init \
  --runtime vllm \
  --base-url http://localhost:8000 \
  --model gpt-oss-120b
```

If the local model is unavailable, the agent falls back to deterministic planners for the included torque, failure, episode, and grasp-success questions.

## Data Model

The canonical local schema includes:

- `robots`
- `policies`
- `episodes`
- `events`
- `metrics`
- `telemetry`
- `artifacts`
- `indexed_sources`
- `investigations`
- `model_runs`

CSV files named after these tables import directly. Generic CSV/JSONL files are mapped by their columns when possible. Unknown files, ROS bags, MCAPs, SQLite ROS bags, videos, and images are registered as raw artifacts.

## LAN Mode

The app binds to localhost by default. LAN mode is explicit:

```bash
python3 -m robotlog_explorer.cli --workspace .robotlog serve --host 0.0.0.0 --port 8765
```

No hosted model fallback or external telemetry is used by default.

## Tests

```bash
python3 -m unittest discover -s tests
```

## Production Upgrade Path

The current MVP uses SQLite for both metadata and analytics so it runs anywhere. To move closer to the original architecture:

- Swap analytics execution to DuckDB over Parquet caches.
- Replace the standard-library HTTP server with FastAPI.
- Replace the static UI with Next.js.
- Add authenticated LAN users and artifact permission checks.
- Add ROS-specific importers using local ROS tooling when available.
