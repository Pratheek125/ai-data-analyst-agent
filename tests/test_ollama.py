"""Ollama (local models) through the OpenAI-compatible adapter.

A real Ollama needs a multi-GB model download, so these tests run a tiny
stand-in server that speaks the same OpenAI-style API Ollama serves at
/v1/chat/completions. They check what the client sends and how it reads the
replies, including Ollama's "model not found" error.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.config import Settings
from app.llm.base import ChatMessage, LLMError
from app.llm.factory import MIN_LOCAL_TIMEOUT_SECONDS, create_llm_client
from app.llm.providers import OpenAIClient
from tests.conftest import SMALL_CSV

KNOWN_MODEL = "qwen2.5-coder:7b"
REPLY = "```python\nresult = df['sales'].sum()\n```"


class FakeOllama(BaseHTTPRequestHandler):
    requests: list[dict] = []

    def do_POST(self):  # noqa: N802 (http.server API)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.requests.append({"path": self.path, "body": body})
        if body["model"] != KNOWN_MODEL:
            # What Ollama answers for a model that hasn't been pulled.
            self._send(404, {"error": {"message": f'model "{body["model"]}" not found, '
                                       "try pulling it first", "type": "api_error"}})  # fmt: skip
            return
        self._send(
            200,
            {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": KNOWN_MODEL,
                "system_fingerprint": "fp_ollama",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": REPLY},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 42, "completion_tokens": 7, "total_tokens": 49},
            },
        )

    def _send(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):  # keep test output quiet
        pass


@pytest.fixture
def ollama_url():
    FakeOllama.requests = []
    server = HTTPServer(("127.0.0.1", 0), FakeOllama)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()


def ollama_settings(url: str, **extra) -> Settings:
    return Settings(_env_file=None, llm_provider="ollama", ollama_base_url=url, **extra)


def test_factory_needs_no_key_and_uses_a_long_timeout(ollama_url) -> None:
    client = create_llm_client(ollama_settings(ollama_url, llm_timeout_seconds=60))
    assert isinstance(client, OpenAIClient)
    assert client.provider == "ollama" and client.model == KNOWN_MODEL
    assert client._client.timeout >= MIN_LOCAL_TIMEOUT_SECONDS


def test_request_and_reply(ollama_url) -> None:
    client = create_llm_client(ollama_settings(ollama_url))
    reply = client.complete("system prompt", [ChatMessage(role="user", content="question")])

    assert reply.text == REPLY
    assert (reply.input_tokens, reply.output_tokens) == (42, 7)
    [request] = FakeOllama.requests
    assert request["path"] == "/v1/chat/completions"
    body = request["body"]
    assert body["model"] == KNOWN_MODEL
    assert body["messages"][0] == {"role": "system", "content": "system prompt"}
    assert "max_tokens" in body and "max_completion_tokens" not in body


def test_missing_model_error_says_how_to_download_it(ollama_url) -> None:
    client = create_llm_client(ollama_settings(ollama_url, llm_model="not-pulled:1b"))
    with pytest.raises(LLMError, match="ollama pull not-pulled:1b"):
        client.complete("s", [ChatMessage(role="user", content="q")])


def test_ollama_not_running_error_says_so() -> None:
    client = create_llm_client(ollama_settings("http://127.0.0.1:9/v1"))  # nothing listens
    client._client = client._client.with_options(max_retries=0, timeout=5)
    with pytest.raises(LLMError, match="Is Ollama running"):
        client.complete("s", [ChatMessage(role="user", content="q")])


def test_whole_app_answers_with_a_local_model(ollama_url, tmp_path) -> None:
    settings = ollama_settings(ollama_url, upload_dir=tmp_path, exec_backend="subprocess")
    client = TestClient(create_app(settings=settings))
    assert client.get("/health").json()["llm_provider"] == "ollama"

    dataset_id = client.post("/datasets", files={"file": ("c.csv", SMALL_CSV, "text/csv")}).json()[
        "dataset_id"
    ]
    answer = client.post("/ask", json={"dataset_id": dataset_id, "question": "Total sales?"})
    assert answer.status_code == 200
    step = answer.json()["steps"][0]
    assert step["attempts"][0]["execution"]["result"] == {"kind": "scalar", "value": 1000}
