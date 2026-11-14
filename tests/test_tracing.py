"""Tracing: the agent emits the right observations, Langfuse receives them,
and content capture can be switched off."""

import json
import uuid
from contextlib import contextmanager

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.agent.artifacts import ArtifactStore
from app.agent.loop import AgentConfig, AgentService
from app.agent.memory import ConversationStore
from app.llm.providers import FakeLLMClient
from app.observability.tracing import LangfuseTracer, NoopTracer, Observation, Tracer, create_tracer


class RecordingTracer(Tracer):
    """Records (kind, name, details) events in order, for assertions."""

    name = "recording"

    def __init__(self) -> None:
        self.events: list[tuple[str, str, dict]] = []

    def _record(self, kind, name, details):
        tracer = self

        class Obs(Observation):
            def update(self, **fields):
                tracer.events.append((f"{kind}.update", name, fields))

        self.events.append((kind, name, details))
        return Obs()

    @contextmanager
    def trace(self, name, *, session_id=None, input=None, **meta):
        yield self._record("trace", name, {"session_id": session_id, "input": input, **meta})

    @contextmanager
    def generation(self, name, *, model, input=None):
        yield self._record("generation", name, {"model": model})

    @contextmanager
    def span(self, name, *, input=None):
        yield self._record("span", name, {"input": input})


def code(src: str) -> str:
    return f"```python\n{src}\n```"


def test_agent_emits_trace_generations_and_spans(store, executor, small_dataset) -> None:
    tracer = RecordingTracer()
    llm = FakeLLMClient.scripted(
        [
            json.dumps({"steps": [{"goal": "Total sales", "needs_chart": False}]}),
            code("result = df['Sales'].sum()"),  # fails → fix
            code("result = df['sales'].sum()"),
            "Total is 1000.",
        ]
    )
    agent = AgentService(
        llm=llm,
        store=store,
        executor=executor,
        conversations=ConversationStore(),
        artifacts=ArtifactStore(store.base_dir),
        config=AgentConfig(),
        tracer=tracer,
    )
    resp = agent.ask(small_dataset.dataset_id, "Total sales?")

    opened = [(kind, name) for kind, name, _ in tracer.events if "." not in kind]
    assert opened == [
        ("trace", "agent.ask"),
        ("generation", "plan"),
        ("generation", "code"),
        ("span", "execute"),
        ("generation", "fix"),
        ("span", "execute"),
        ("generation", "summary"),
    ]
    trace_details = tracer.events[0][2]
    assert trace_details["session_id"] == resp.conversation_id
    assert trace_details["input"] == "Total sales?"

    span_updates = [d for k, n, d in tracer.events if k == "span.update"]
    assert span_updates[0]["level"] == "ERROR" and "KeyError" in span_updates[0]["status_message"]
    assert span_updates[1]["output"]["success"] is True
    final = [d for k, n, d in tracer.events if k == "trace.update"][-1]
    assert final["output"] == "Total is 1000." and final["metadata"]["llm_calls"] == 4


# --- the real Langfuse client, offline (spans go to memory, not the network) ----------


@pytest.fixture
def langfuse_parts():
    from langfuse import Langfuse

    exporter = InMemorySpanExporter()
    client = Langfuse(
        # Unique key per test: the SDK reuses one client per public key in a
        # process, so a shared key would send spans to the first test's exporter.
        public_key=f"pk-lf-{uuid.uuid4().hex}",
        secret_key="sk-lf-test",
        base_url="http://127.0.0.1:9",  # never contacted: spans go to the exporter
        span_exporter=exporter,
        tracer_provider=TracerProvider(),
        flush_at=1,
    )
    return client, exporter


def run_sample_trace(tracer: Tracer) -> None:
    with tracer.trace("agent.ask", session_id="conv-1", input="secret question") as obs:
        with tracer.generation("plan", model="m", input=[{"content": "secret prompt"}]) as gen:
            gen.update(output="secret reply", usage_details={"input": 10, "output": 5})
        with tracer.span("execute", input="secret code") as span:
            span.update(
                output={"success": False, "result_kind": None},
                level="ERROR",
                status_message="KeyError: 'secret cell'",
            )
        obs.update(output="secret summary")
    tracer.flush()


def spans_by_name(exporter):
    return {s.name: dict(s.attributes) for s in exporter.get_finished_spans()}


def test_langfuse_receives_nested_observations(langfuse_parts) -> None:
    client, exporter = langfuse_parts
    run_sample_trace(LangfuseTracer(client, capture_content=True))
    spans = spans_by_name(exporter)
    assert set(spans) == {"agent.ask", "plan", "execute"}
    assert all(s["session.id"] == "conv-1" for s in spans.values())
    assert spans["plan"]["langfuse.observation.type"] == "generation"
    assert json.loads(spans["plan"]["langfuse.observation.usage_details"]) == {
        "input": 10,
        "output": 5,
    }
    assert spans["execute"]["langfuse.observation.level"] == "ERROR"
    assert "secret prompt" in json.dumps(spans["plan"])


def test_content_capture_off_sends_no_user_content(langfuse_parts) -> None:
    client, exporter = langfuse_parts
    run_sample_trace(LangfuseTracer(client, capture_content=False))
    spans = spans_by_name(exporter)
    assert set(spans) == {"agent.ask", "plan", "execute"}  # spans did arrive...
    everything = json.dumps(spans)
    assert "secret" not in everything  # no question, prompt, reply, code, cell or summary
    assert '"input\\": 10' in everything  # but token counts still arrive


def test_no_keys_means_no_tracing() -> None:
    assert isinstance(create_tracer(None, None, "https://x"), NoopTracer)
    assert isinstance(create_tracer("pk", None, "https://x"), NoopTracer)
