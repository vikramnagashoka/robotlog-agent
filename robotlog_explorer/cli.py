from __future__ import annotations

import argparse
import json
from pathlib import Path

from .agent import RobotLogAgent
from .config import ModelConfig, WorkspaceConfig, load_config, save_config, workspace_dir
from .datasets import UCI_ROBOT_FAILURE_FILES, fetch_guardian_ur5_failures, fetch_uci_robot_failures
from .importers import generate_synthetic_dataset, index_path
from .llm import LocalLLMAdapter
from .server import serve
from .storage import LocalStore


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="robotlog", description="Local-first robot log explorer")
    parser.add_argument("--workspace", default=".robotlog", help="workspace directory")
    sub = parser.add_subparsers(dest="command", required=True)

    init_p = sub.add_parser("init", help="create local workspace config")
    init_p.add_argument("--runtime", default="ollama", choices=["ollama", "llama.cpp", "vllm"])
    init_p.add_argument("--base-url", default="http://localhost:11434")
    init_p.add_argument("--model", default="gpt-oss:20b")

    index_p = sub.add_parser("index", help="index robot logs")
    index_p.add_argument("path")

    serve_p = sub.add_parser("serve", help="start local web UI")
    serve_p.add_argument("--host", default=None)
    serve_p.add_argument("--port", type=int, default=None)
    serve_p.add_argument("--lan", action="store_true", help="bind to 0.0.0.0 for LAN access")

    ask_p = sub.add_parser("ask", help="ask a question from the CLI")
    ask_p.add_argument("question")

    models_p = sub.add_parser("models", help="check configured local model runtime")
    models_p.add_argument("--json", action="store_true")

    demo_p = sub.add_parser("demo-data", help="generate synthetic robot logs")
    demo_p.add_argument("--output", default="examples/synthetic_logs")
    demo_p.add_argument("--episodes", type=int, default=80)

    fetch_p = sub.add_parser("fetch-dataset", help="fetch and normalize an open robotics dataset")
    fetch_p.add_argument(
        "dataset",
        choices=["uci-robot-failures", "guardian-ur5-failures"],
        help="dataset to fetch",
    )
    fetch_p.add_argument("--output", default="examples/uci_robot_failures")
    fetch_p.add_argument(
        "--problems",
        default="all",
        help=f"comma-separated UCI problem ids or all; available: {', '.join(UCI_ROBOT_FAILURE_FILES)}",
    )
    fetch_p.add_argument("--index", action="store_true", help="index the normalized dataset after fetching")
    fetch_p.add_argument("--max-rows", type=int, default=30, help="maximum rows for compact hosted samples")
    fetch_p.add_argument("--skip-images", action="store_true", help="store remote image URLs instead of downloading images")

    eval_p = sub.add_parser("eval", help="run built-in smoke benchmark")
    eval_p.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    workspace = workspace_dir(args.workspace)

    if args.command == "init":
        config = WorkspaceConfig(
            model=ModelConfig(runtime=args.runtime, base_url=args.base_url, model=args.model)
        )
        path = save_config(config, workspace)
        LocalStore(workspace).init()
        print(f"Initialized local workspace at {workspace}")
        print(f"Config: {path}")
        return 0

    if args.command == "demo-data":
        output = generate_synthetic_dataset(args.output, args.episodes)
        print(f"Generated synthetic robot logs at {output}")
        return 0

    if args.command == "fetch-dataset":
        if args.dataset == "uci-robot-failures":
            problems = None if args.problems == "all" else [item.strip() for item in args.problems.split(",") if item.strip()]
            output = fetch_uci_robot_failures(args.output, problems=problems)
            print(f"Fetched and normalized UCI Robot Execution Failures at {output}")
        else:
            output = fetch_guardian_ur5_failures(
                args.output,
                max_rows=args.max_rows,
                download_images=not args.skip_images,
            )
            print(f"Fetched and normalized Guardian UR5 failures at {output}")
        if args.index:
            store = LocalStore(workspace)
            store.init()
            counts = index_path(store, output)
            print(json.dumps({"indexed": counts, "workspace": str(workspace)}, indent=2))
        return 0

    store = LocalStore(workspace)
    store.init()

    if args.command == "index":
        counts = index_path(store, args.path)
        print(json.dumps({"indexed": counts, "workspace": str(workspace)}, indent=2))
        return 0

    if args.command == "serve":
        config = load_config(workspace)
        host = args.host or ("0.0.0.0" if args.lan else config.host)
        port = args.port or config.port
        if args.lan:
            config.lan_enabled = True
            config.host = host
            save_config(config, workspace)
        serve(workspace, host=host, port=port)
        return 0

    config = load_config(workspace)
    llm = LocalLLMAdapter(
        runtime=config.model.runtime,
        base_url=config.model.base_url,
        model=config.model.model,
        timeout_seconds=config.model.timeout_seconds,
    )

    if args.command == "models":
        health = llm.health()
        if args.json:
            print(json.dumps(health, indent=2))
        else:
            print(f"{health['runtime']}: {health['status']}")
            print(health["detail"])
        return 0

    if args.command == "ask":
        result = RobotLogAgent(store, llm).ask(args.question)
        print(result["answer"])
        if result.get("sql"):
            print("\nSQL:")
            print(result["sql"])
        if result.get("rows"):
            print("\nRows:")
            print(json.dumps(result["rows"][:10], indent=2))
        return 0

    if args.command == "eval":
        questions = [
            "Show episodes where the left arm exceeded torque limits",
            "Compare grasp success rates between policy v2.1 and v2.3",
            "What are the most common failure reasons?",
        ]
        agent = RobotLogAgent(store, llm)
        results = [agent.ask(q) for q in questions]
        if args.json:
            print(json.dumps(results, indent=2))
        else:
            for result in results:
                print(f"Q: {result['question']}")
                print(f"A: {result['answer']}\n")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
