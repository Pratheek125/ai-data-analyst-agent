"""AnalystService: answers one question about one dataset (Phase 1 pipeline).

    dataset metadata ──► prompt ──► LLM ──► extract code ──► sandbox ──► AskResponse

This is the "service layer": the business logic, independent of HTTP. The API
route is a thin wrapper around `ask()`, and the Phase 4 evaluation script can
call `ask()` directly without running a web server.

The service receives its collaborators (LLM client, store, executor) through
the constructor ("dependency injection"). It never creates them itself, so
tests can pass a FakeLLMClient and a temporary store.

Phase 2 will replace this single pass with an agent loop (plan → code →
execute → on error, feed the traceback back to the LLM and retry).
"""

from __future__ import annotations

import time

from app.data.store import DatasetStore
from app.executor.code_extractor import CodeExtractionError, extract_code
from app.executor.sandbox import CodeExecutor
from app.llm.base import ChatMessage, LLMClient
from app.models import AskResponse, ExecutionResult, TokenUsage
from app.prompts.code_generation import SYSTEM_PROMPT, build_user_prompt


class AnalystService:
    def __init__(self, llm: LLMClient, store: DatasetStore, executor: CodeExecutor) -> None:
        self.llm = llm
        self.store = store
        self.executor = executor

    def ask(self, dataset_id: str, question: str) -> AskResponse:
        """Answer `question` about the dataset.

        Raises DatasetNotFoundError (unknown id) or LLMError (provider failure).
        Code that fails to run is NOT an exception: it comes back in
        `response.execution` with success=False, so the UI can show it and
        Phase 2 can retry using the error message.
        """
        total_start = time.perf_counter()

        info = self.store.get(dataset_id)
        data_path = self.store.data_path(dataset_id)

        messages = [ChatMessage(role="user", content=build_user_prompt(info, question))]
        llm_start = time.perf_counter()
        llm_response = self.llm.complete(SYSTEM_PROMPT, messages)
        llm_latency_ms = (time.perf_counter() - llm_start) * 1000

        try:
            code = extract_code(llm_response.text)
            execution = self.executor.run(code, data_path)
        except CodeExtractionError as exc:
            code = llm_response.text
            execution = ExecutionResult(success=False, error=str(exc), duration_ms=0.0)

        return AskResponse(
            question=question,
            code=code,
            execution=execution,
            provider=self.llm.provider,
            model=llm_response.model,
            usage=TokenUsage(
                input_tokens=llm_response.input_tokens,
                output_tokens=llm_response.output_tokens,
            ),
            llm_latency_ms=round(llm_latency_ms, 1),
            total_latency_ms=round((time.perf_counter() - total_start) * 1000, 1),
        )
