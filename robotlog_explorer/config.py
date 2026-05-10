from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class ModelConfig:
    runtime: str = "ollama"
    base_url: str = "http://localhost:11434"
    model: str = "gpt-oss:20b"
    timeout_seconds: int = 30


@dataclass
class WorkspaceConfig:
    name: str = "robotlog-local"
    lan_enabled: bool = False
    host: str = "127.0.0.1"
    port: int = 8765
    model: ModelConfig = field(default_factory=ModelConfig)


def workspace_dir(base: str | Path | None = None) -> Path:
    return Path(base or ".robotlog").expanduser().resolve()


def config_path(base: str | Path | None = None) -> Path:
    return workspace_dir(base) / "config.json"


def load_config(base: str | Path | None = None) -> WorkspaceConfig:
    path = config_path(base)
    if not path.exists():
        return WorkspaceConfig()
    raw = json.loads(path.read_text())
    model = ModelConfig(**raw.get("model", {}))
    raw["model"] = model
    return WorkspaceConfig(**raw)


def save_config(config: WorkspaceConfig, base: str | Path | None = None) -> Path:
    root = workspace_dir(base)
    root.mkdir(parents=True, exist_ok=True)
    path = config_path(root)
    path.write_text(json.dumps(asdict(config), indent=2) + "\n")
    return path
