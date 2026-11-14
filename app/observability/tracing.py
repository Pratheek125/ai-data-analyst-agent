"""Tracing: what happened inside each question, viewable in Langfuse.

    trace "agent.ask"          one per question; session = conversation id
      generation "plan"        one per LLM call: prompt, reply, tokens, latency
      generation "code"
      span "execute"           one per sandbox run: code, success/blocked/error
      generation "fix"         (if the code failed)
      span "execute"
      generation "summary"

Why an interface instead of calling Langfuse directly? Same reason as the LLM
layer: the agent depends on a tiny `Tracer`, so tracing is optional (no keys →
`NoopTracer`, zero overhead), tests use a recording tracer, and switching to
another backend (e.g. plain OpenTelemetry) is one new class.

Privacy: prompts contain samples of the user's data. With
LANGFUSE_CAPTURE_CONTENT=false, only metadata (names, sizes, tokens, timings,
success) is sent, never prompt or result text.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

logger = logging.getLogger(__name__)


class Observation:
    """Handle for an open trace/span/generation; `update()` adds output, usage, etc."""

    def update(self, **fields: Any) -> None:  # pragma: no cover - interface
        pass


class Tracer:
    """Base class = the no-op tracer. Subclasses send observations somewhere."""

    name = "none"

    @contextmanager
    def trace(
        self, name: str, *, session_id: str | None = None, input: Any = None, **meta: Any
    ) -> Iterator[Observation]:
        yield Observation()

    @contextmanager
    def generation(self, name: str, *, model: str, input: Any = None) -> Iterator[Observation]:
        yield Observation()

    @contextmanager
    def span(self, name: str, *, input: Any = None) -> Iterator[Observation]:
        yield Observation()

    def flush(self) -> None:
        pass


NoopTracer = Tracer


class _LangfuseObservation(Observation):
    def __init__(self, inner: Any, capture_content: bool) -> None:
        self._inner = inner
        self._capture = capture_content

    def update(self, **fields: Any) -> None:
        if not self._capture:
            fields.pop("input", None)
            if "output" in fields:
                fields["output"] = _shape(fields["output"])
            if fields.get("status_message"):
                # Error text can echo data values (e.g. KeyError: '<cell text>').
                fields["status_message"] = "error (content capture disabled)"
        self._inner.update(**fields)


def _shape(value: Any) -> Any:
    """Content-free description of a value, for LANGFUSE_CAPTURE_CONTENT=false."""
    if isinstance(value, str):
        return f"<{len(value)} chars>"
    if isinstance(value, dict):
        return {k: v for k, v in value.items() if isinstance(v, (bool, int, float))}
    return None


class LangfuseTracer(Tracer):
    name = "langfuse"

    def __init__(self, client: Any, capture_content: bool = True) -> None:
        self.client = client
        self.capture_content = capture_content

    def _input(self, value: Any) -> Any:
        return value if self.capture_content else None

    @contextmanager
    def trace(self, name, *, session_id=None, input=None, **meta):
        from langfuse import propagate_attributes

        # propagate_attributes puts the session id on this observation and every
        # observation nested inside it, so a conversation's questions group together.
        with propagate_attributes(session_id=session_id, trace_name=name):
            with self.client.start_as_current_observation(
                name=name, as_type="agent", input=self._input(input), metadata=meta or None
            ) as obs:
                yield _LangfuseObservation(obs, self.capture_content)

    @contextmanager
    def generation(self, name, *, model, input=None):
        with self.client.start_as_current_observation(
            name=name, as_type="generation", model=model, input=self._input(input)
        ) as obs:
            yield _LangfuseObservation(obs, self.capture_content)

    @contextmanager
    def span(self, name, *, input=None):
        with self.client.start_as_current_observation(
            name=name, as_type="tool", input=self._input(input)
        ) as obs:
            yield _LangfuseObservation(obs, self.capture_content)

    def flush(self) -> None:
        self.client.flush()


def create_tracer(
    public_key: str | None,
    secret_key: str | None,
    host: str,
    capture_content: bool = True,
    environment: str | None = None,
) -> Tracer:
    """Langfuse if both keys are set, otherwise the no-op tracer."""
    if not (public_key and secret_key):
        return NoopTracer()
    from langfuse import Langfuse  # lazy: only needed when tracing is on

    client = Langfuse(
        public_key=public_key, secret_key=secret_key, base_url=host, environment=environment
    )
    logger.info("Langfuse tracing enabled (%s, capture_content=%s)", host, capture_content)
    return LangfuseTracer(client, capture_content)
