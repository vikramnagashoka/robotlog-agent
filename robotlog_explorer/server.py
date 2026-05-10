from __future__ import annotations

import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .agent import RobotLogAgent
from .config import load_config
from .importers import index_path
from .llm import LocalLLMAdapter
from .storage import LocalStore
from .tools import RobotLogTools


WEB_ROOT = Path(__file__).resolve().parent.parent / "web"


class RobotLogHTTPServer(ThreadingHTTPServer):
    def __init__(self, server_address, handler_cls, workspace: str | Path):
        super().__init__(server_address, handler_cls)
        self.workspace = Path(workspace).expanduser().resolve()
        self.store = LocalStore(self.workspace)
        self.store.init()
        self.config = load_config(self.workspace)
        self.llm = LocalLLMAdapter(
            runtime=self.config.model.runtime,
            base_url=self.config.model.base_url,
            model=self.config.model.model,
            timeout_seconds=self.config.model.timeout_seconds,
        )
        self.agent = RobotLogAgent(self.store, self.llm)
        self.tools = RobotLogTools(self.store)


class Handler(BaseHTTPRequestHandler):
    server: RobotLogHTTPServer

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/status":
            self.json(
                {
                    "ok": True,
                    "workspace": str(self.server.workspace),
                    "counts": self.server.store.counts(),
                    "model": self.server.llm.health(),
                    "lan_enabled": self.server.config.lan_enabled,
                }
            )
            return
        if parsed.path == "/api/schema":
            self.json(self.server.tools.list_schema())
            return
        if parsed.path == "/api/episodes":
            rows = self.server.store.query(
                """
                SELECT e.id, e.task_name, e.started_at, e.outcome, e.failure_reason,
                       r.name AS robot, p.version AS policy_version
                FROM episodes e
                LEFT JOIN robots r ON r.id = e.robot_id
                LEFT JOIN policies p ON p.id = e.policy_id
                ORDER BY CASE WHEN EXISTS (
                         SELECT 1 FROM artifacts a WHERE a.episode_id = e.id
                       ) THEN 0 ELSE 1 END,
                       e.started_at DESC
                """,
                limit=200,
            )
            self.json({"rows": rows})
            return
        if parsed.path.startswith("/api/episodes/"):
            episode_id = parsed.path.rsplit("/", 1)[-1]
            self.json(self.server.tools.get_episode_timeline(episode_id))
            return
        if parsed.path.startswith("/api/artifacts/") and parsed.path.endswith("/content"):
            artifact_id = parsed.path.split("/")[-2]
            self.artifact_content(artifact_id)
            return
        self.static(parsed.path)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        body = self.read_json()
        if parsed.path == "/api/chat":
            question = str(body.get("question", "")).strip()
            if not question:
                self.json({"error": "question is required"}, status=400)
                return
            self.json(self.server.agent.ask(question))
            return
        if parsed.path == "/api/plan":
            question = str(body.get("question", "")).strip()
            if not question:
                self.json({"error": "question is required"}, status=400)
                return
            self.json(self.server.agent.create_plan(question))
            return
        if parsed.path == "/api/run-plan":
            plan_id = str(body.get("plan_id", "")).strip()
            if not plan_id:
                self.json({"error": "plan_id is required"}, status=400)
                return
            result = self.server.agent.run_plan(plan_id, body.get("plan"))
            self.json(result, status=400 if result.get("error") else 200)
            return
        if parsed.path == "/api/stop-plan":
            plan_id = str(body.get("plan_id", "")).strip()
            if not plan_id:
                self.json({"error": "plan_id is required"}, status=400)
                return
            result = self.server.agent.stop_plan(plan_id)
            self.json(result, status=400 if result.get("error") else 200)
            return
        if parsed.path == "/api/index":
            path = body.get("path")
            if not path:
                self.json({"error": "path is required"}, status=400)
                return
            try:
                counts = index_path(self.server.store, path)
                self.json({"indexed": counts})
            except Exception as exc:
                self.json({"error": str(exc)}, status=400)
            return
        if parsed.path == "/api/sql":
            sql = str(body.get("sql", ""))
            try:
                result = self.server.tools.run_readonly_sql(sql, limit=int(body.get("limit", 200)))
                self.json({"sql": result.sql, "rows": result.rows, "row_count": result.row_count})
            except Exception as exc:
                self.json({"error": str(exc)}, status=400)
            return
        self.json({"error": "not found"}, status=404)

    def read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length == 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw or "{}")

    def json(self, payload: dict, status: int = 200) -> None:
        data = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def static(self, path: str) -> None:
        if path in {"", "/"}:
            path = "/index.html"
        target = (WEB_ROOT / path.lstrip("/")).resolve()
        if not str(target).startswith(str(WEB_ROOT.resolve())) or not target.exists():
            self.send_error(404)
            return
        data = target.read_bytes()
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def artifact_content(self, artifact_id: str) -> None:
        artifact = self.server.tools.get_artifact_reference(artifact_id)
        if not artifact:
            self.send_error(404)
            return
        uri = str(artifact.get("storage_uri") or "")
        if uri.startswith("http://") or uri.startswith("https://"):
            self.send_response(302)
            self.send_header("Location", uri)
            self.end_headers()
            return
        target = Path(uri).expanduser().resolve()
        if not target.exists() or not target.is_file():
            self.send_error(404)
            return
        data = target.read_bytes()
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args) -> None:
        return


def serve(workspace: str | Path = ".robotlog", host: str = "127.0.0.1", port: int = 8765) -> None:
    httpd = RobotLogHTTPServer((host, port), Handler, workspace)
    print(f"RobotLog Explorer running at http://{host}:{port}")
    print(f"Workspace: {Path(workspace).expanduser().resolve()}")
    httpd.serve_forever()
