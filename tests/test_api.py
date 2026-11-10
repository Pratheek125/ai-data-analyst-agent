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

    resp = client.post("/ask/single", json={"dataset_id": dataset_id, "question": "Average sales?"})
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
    resp = client.post("/ask/single", json={"dataset_id": "0" * 32, "question": "Hi?"})
    assert resp.status_code == 404


def test_empty_question_is_422(make_client) -> None:
    client = make_client(FakeLLMClient())
    dataset_id = upload(client).json()["dataset_id"]
    resp = client.post("/ask/single", json={"dataset_id": dataset_id, "question": ""})
    assert resp.status_code == 422  # rejected by Pydantic validation


def test_llm_failure_is_502(make_client) -> None:
    def broken(system, messages):
        raise LLMError("provider down")

    client = make_client(FakeLLMClient(responder=broken))
    dataset_id = upload(client).json()["dataset_id"]
    resp = client.post("/ask/single", json={"dataset_id": dataset_id, "question": "Hi?"})
    assert resp.status_code == 502


# --- Phase 2: agent endpoint and conversations ---------------------------------


def agent_script(*replies: str) -> FakeLLMClient:
    return FakeLLMClient.scripted(list(replies))


PLAN = '{"steps": [{"goal": "Average sales", "needs_chart": false}]}'
CODE = "```python\nresult = df['sales'].mean()\n```"


def test_agent_ask_returns_trace_and_conversation(make_client) -> None:
    client = make_client(agent_script(PLAN, CODE, "Average is 200.", PLAN, CODE, "Still 200."))
    dataset_id = upload(client).json()["dataset_id"]

    first = client.post("/ask", json={"dataset_id": dataset_id, "question": "Average sales?"})
    assert first.status_code == 200
    body = first.json()
    assert body["summary"] == "Average is 200."
    assert body["plan"] == [{"goal": "Average sales", "needs_chart": False}]
    step = body["steps"][0]
    assert step["status"] == "succeeded"
    assert step["attempts"][0]["execution"]["result"] == {"kind": "scalar", "value": 200.0}

    conv_id = body["conversation_id"]
    follow_up = client.post(
        "/ask",
        json={"dataset_id": dataset_id, "question": "And again?", "conversation_id": conv_id},
    )
    assert follow_up.json()["conversation_id"] == conv_id

    view = client.get(f"/conversations/{conv_id}").json()
    assert [t["question"] for t in view["turns"]] == ["Average sales?", "And again?"]


def test_unknown_conversation_is_404(make_client) -> None:
    client = make_client(FakeLLMClient())
    dataset_id = upload(client).json()["dataset_id"]
    resp = client.post(
        "/ask", json={"dataset_id": dataset_id, "question": "Q?", "conversation_id": "0" * 32}
    )
    assert resp.status_code == 404
    assert client.get("/conversations/" + "0" * 32).status_code == 404


def test_conversation_cannot_be_reused_with_another_dataset(make_client) -> None:
    client = make_client(FakeLLMClient())
    first_ds = upload(client).json()["dataset_id"]
    second_ds = upload(client).json()["dataset_id"]
    conv_id = client.post("/ask", json={"dataset_id": first_ds, "question": "Q?"}).json()[
        "conversation_id"
    ]
    resp = client.post(
        "/ask", json={"dataset_id": second_ds, "question": "Q?", "conversation_id": conv_id}
    )
    assert resp.status_code == 404


def test_delete_conversation_removes_saved_results(make_client, settings) -> None:
    client = make_client(FakeLLMClient())  # demo mode saves r1
    dataset_id = upload(client).json()["dataset_id"]
    conv_id = client.post("/ask", json={"dataset_id": dataset_id, "question": "Q?"}).json()[
        "conversation_id"
    ]
    conv_dir = settings.upload_dir / dataset_id / "conversations" / conv_id
    assert (conv_dir / "r1.parquet").exists()

    assert client.delete(f"/conversations/{conv_id}").status_code == 204
    assert not conv_dir.exists()
    assert client.get(f"/conversations/{conv_id}").status_code == 404
