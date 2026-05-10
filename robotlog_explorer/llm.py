from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from urllib.parse import urlparse


@dataclass
class LLMResponse:
    text: str
    runtime: str
    model: str
    latency_ms: int
    status: str
    error: str = ""


class LocalLLMAdapter:
    def __init__(
        self,
        runtime: str = "ollama",
        base_url: str = "http://localhost:11434",
        model: str = "gpt-oss:20b",
        timeout_seconds: int = 30,
    ) -> None:
        self.runtime = runtime
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self._validate_local_url()

    def _validate_local_url(self) -> None:
        parsed = urlparse(self.base_url)
        host = parsed.hostname or ""
        allowed = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}
        if host not in allowed and not host.endswith(".local"):
            raise ValueError("Model runtime must be local or LAN-only; hosted endpoints are disabled")

    def complete(self, messages: list[dict[str, str]]) -> LLMResponse:
        start = time.monotonic()
        try:
            if self.runtime == "ollama":
                text = self._ollama(messages)
            else:
                text = self._openai_compatible(messages)
            return LLMResponse(
                text=text,
                runtime=self.runtime,
                model=self.model,
                latency_ms=int((time.monotonic() - start) * 1000),
                status="ok",
            )
        except Exception as exc:
            return LLMResponse(
                text="",
                runtime=self.runtime,
                model=self.model,
                latency_ms=int((time.monotonic() - start) * 1000),
                status="error",
                error=str(exc),
            )

    def health(self) -> dict[str, str]:
        try:
            if self.runtime == "ollama":
                req = urllib.request.Request(f"{self.base_url}/api/tags")
            else:
                req = urllib.request.Request(f"{self.base_url}/v1/models")
            with urllib.request.urlopen(req, timeout=3) as resp:
                return {"runtime": self.runtime, "status": "ok", "detail": resp.read(200).decode("utf-8", "ignore")}
        except Exception as exc:
            return {"runtime": self.runtime, "status": "unavailable", "detail": str(exc)}

    def _ollama(self, messages: list[dict[str, str]]) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0
            },
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        return raw.get("message", {}).get("content", "")

    def _openai_compatible(self, messages: list[dict[str, str]]) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        return raw.get("choices", [{}])[0].get("message", {}).get("content", "")
