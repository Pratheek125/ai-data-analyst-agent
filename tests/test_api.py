"""HTTP-level tests using FastAPI's TestClient (no real server, no real LLM)."""

from app.llm.base import LLMError
from app.llm.providers import FakeLLMClient
from tests.conftest import SMALL_CSV, code_reply


def upload(client, content: bytes = SMALL_CSV, filename: str = "cities.csv"):
    return client.post("/datasets", files={"file": (filename, content, "text/csv")})


def test_health(make_client) -> None:
    resp = make_client(FakeLLMClient()).get("/health")
    assert resp.status_code == 200
    assert resp.json()["llm_provider"] == "fake"


def test_upload_then_ask(make_client) -> None:
    client = make_client(FakeLLMClient(responder=code_reply("result = df['sales'].mean()")))

    up = upload(client)
    assert up.status_code == 201
    dataset_id = up.json()["dataset_id"]
    assert client.get(f"/datasets/{dataset_id}").json()["n_rows"] == 5

    resp = client.post("/ask", json={"dataset_id": dataset_id, "question": "Average sales?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["execution"]["success"] is True
    assert body["execution"]["result"] == {"kind": "scalar", "value": 200.0}


def test_rejects_non_csv_upload(make_client) -> None:
    resp = upload(make_client(FakeLLMClient()), filename="data.xlsx")
    assert resp.status_code == 400


def test_rejects_invalid_csv(make_client) -> None:
    resp = upload(make_client(FakeLLMClient()), content=b"")
    assert resp.status_code == 400


def test_rejects_oversized_upload(make_client, settings) -> None:
    settings.max_upload_mb = 1
    resp = upload(make_client(FakeLLMClient()), content=b"a\n" + b"1\n" * 600_000)
    assert resp.status_code == 413


def test_unknown_dataset_is_404(make_client) -> None:
    client = make_client(FakeLLMClient())
    assert client.get("/datasets/" + "0" * 32).status_code == 404
    resp = client.post("/ask", json={"dataset_id": "0" * 32, "question": "Hi?"})
    assert resp.status_code == 404


def test_empty_question_is_422(make_client) -> None:
    client = make_client(FakeLLMClient())
    dataset_id = upload(client).json()["dataset_id"]
    resp = client.post("/ask", json={"dataset_id": dataset_id, "question": ""})
    assert resp.status_code == 422  # rejected by Pydantic validation


def test_llm_failure_is_502(make_client) -> None:
    def broken(system, messages):
        raise LLMError("provider down")

    client = make_client(FakeLLMClient(responder=broken))
    dataset_id = upload(client).json()["dataset_id"]
    resp = client.post("/ask", json={"dataset_id": dataset_id, "question": "Hi?"})
    assert resp.status_code == 502
