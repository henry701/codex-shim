"""Tiny threaded stand-in for llama.cpp ``llama-server`` serving recorded payloads."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

FIXTURES = Path(__file__).parent / "fixtures" / "llama_server"


def load_fixture(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text())


@dataclass
class FakeLlamaState:
    models: Any = field(default_factory=lambda: load_fixture("inkling2-mini-models.json"))
    props: Any = field(default_factory=lambda: load_fixture("inkling2-mini-props.json"))
    health_status: int = 200
    props_status: int = 200
    chat_requests: list[dict[str, Any]] = field(default_factory=list)
    hits: list[str] = field(default_factory=list)


class FakeLlamaServer:
    def __init__(self, state: FakeLlamaState | None = None) -> None:
        self.state = state or FakeLlamaState()
        state_ref = self.state

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                return

            def _send(self, status: int, payload: Any) -> None:
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                state_ref.hits.append(self.path)
                if self.path == "/health":
                    if state_ref.health_status == 200:
                        self._send(200, {"status": "ok"})
                    else:
                        self._send(state_ref.health_status, {"error": {"message": "Loading model"}})
                elif self.path == "/v1/models":
                    self._send(200, state_ref.models)
                elif self.path == "/props":
                    self._send(state_ref.props_status, state_ref.props)
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                state_ref.chat_requests.append(body)
                self._send(
                    200,
                    {
                        "id": "chatcmpl-local",
                        "object": "chat.completion",
                        "model": body.get("model"),
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "stop",
                                "message": {
                                    "role": "assistant",
                                    "content": "Hi there!",
                                    "reasoning_content": "Greeting.",
                                },
                            }
                        ],
                        "usage": {"prompt_tokens": 3, "completion_tokens": 3, "total_tokens": 6},
                    },
                )

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def __enter__(self) -> FakeLlamaServer:
        self._thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.stop()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


def closed_port_url() -> str:
    """Base URL on a port that was free a moment ago (connection refused)."""
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}/v1"
