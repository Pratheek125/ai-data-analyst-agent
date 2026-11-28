"""AgentService: the Phase 2 agent loop.

    question
      → PLAN       1–N steps (or 1 step if planning is off / the plan is unusable)
      → for each step:
            CODE → EXECUTE → check ──ok──► save result as r<k>
                               │
                               └─problem─► FIX (previous code + trimmed error) → EXECUTE → ...
                                           at most `max_attempts` tries
      → SUMMARY    plain-language answer from the step results
      → remember the turn (summary, final code, saved results) for follow-ups

Why a plain Python loop instead of LangGraph or provider tool calling?
Our code owns the control flow, so every loop is bounded (max steps × max
attempts), each stage has a small focused prompt, the behaviour is identical
across OpenAI / Anthropic / Gemini, and tests can script every LLM reply with
FakeLLMClient. The "graph" here is a straight line with one retry loop; a
framework would add concepts without adding capability.

Two kinds of problems trigger a retry:
- "error": the code crashed (or the reply had no code). We send back the
  trimmed traceback, plus the real column names for KeyError-style mistakes.
- "soft": the code ran but the result looks wrong: no `result`, an empty
  table, or no chart when the plan asked for one. If the last attempt is
  still "soft", we accept it (an empty result can be the correct answer).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from app.agent.artifacts import ArtifactStore
from app.agent.grounding import feedback as grounding_feedback
from app.agent.grounding import numbers_in_values, result_numbers, ungrounded_numbers
from app.agent.memory import (
    ArtifactRef,
    Conversation,
    ConversationStore,
    StepRecord,
    Turn,
    render_history,
    render_saved_results,
)
from app.agent.planner import make_plan
from app.agent.prompts import (
    CODE_SYSTEM,
    SOFT_EMPTY,
    SOFT_NO_CHART,
    SOFT_NO_RESULT,
    SUMMARY_SYSTEM,
    build_code_prompt,
    build_summary_prompt,
    error_feedback,
    render_result_preview,
    soft_feedback,
    trim_error,
)
from app.config import Settings
from app.data.store import DatasetStore
from app.executor.code_extractor import CodeExtractionError, extract_code
from app.executor.sandbox import CodeExecutor
from app.llm.base import ChatMessage, LLMClient
from app.models import (
    AgentResponse,
    Attempt,
    DatasetInfo,
    ExecutionResult,
    PlanStep,
    StepTrace,
    TableResult,
    TokenUsage,
)
from app.observability.tracing import NoopTracer, Tracer
from app.prompts.code_generation import describe_dataset
from app.security.injection import strip_markdown_images, wrap_untrusted


@dataclass(frozen=True)
class AgentConfig:
    enable_planning: bool = True
    max_steps: int = 4
    max_attempts: int = 3
    memory_full_turns: int = 4
    memory_token_budget: int = 3000
    max_artifacts: int = 8
    verify_summary: bool = True  # check summary numbers against the results

    @classmethod
    def from_settings(cls, s: Settings) -> AgentConfig:
        return cls(
            enable_planning=s.agent_enable_planning,
            max_steps=s.agent_max_steps,
            max_attempts=s.agent_max_attempts,
            memory_full_turns=s.agent_memory_full_turns,
            memory_token_budget=s.agent_memory_token_budget,
            max_artifacts=s.agent_max_artifacts,
            verify_summary=s.agent_verify_summary,
        )


class _UsageTracker:
    """Counts calls, tokens and time across every LLM call in one question."""

    def __init__(self) -> None:
        self.calls = 0
        self.input_tokens: int | None = None
        self.output_tokens: int | None = None
        self.latency_ms = 0.0
        self.model = ""

    def add(self, input_tokens: int | None, output_tokens: int | None, ms: float, model: str):
        self.calls += 1
        self.latency_ms += ms
        self.model = model
        if input_tokens is not None:
            self.input_tokens = (self.input_tokens or 0) + input_tokens
        if output_tokens is not None:
            self.output_tokens = (self.output_tokens or 0) + output_tokens


@dataclass
class _Context:
    """Everything one question's steps share, bundled to keep signatures short."""

    info: DatasetInfo
    data_path: Path
    conversation: Conversation
    dataset_text: str
    memory_text: str
    question: str
    plan: list[PlanStep]
    plan_status: list[str]
    tracker: _UsageTracker


class AgentService:
    def __init__(
        self,
        llm: LLMClient,
        store: DatasetStore,
        executor: CodeExecutor,
        conversations: ConversationStore,
        artifacts: ArtifactStore,
        config: AgentConfig | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        self.llm = llm
        self.store = store
        self.executor = executor
        self.conversations = conversations
        self.artifacts = artifacts
        self.config = config or AgentConfig()
        self.tracer = tracer or NoopTracer()  # Langfuse when configured (Phase 5)

    # ----------------------------------------------------------------- public

    def ask(
        self, dataset_id: str, question: str, conversation_id: str | None = None
    ) -> AgentResponse:
        """Answer `question`, continuing `conversation_id` if given.

        Raises DatasetNotFoundError, ConversationNotFoundError, or LLMError
        (provider failure). Code failures are reported in the trace instead.
        """
        start = time.perf_counter()
        info = self.store.get(dataset_id)
        conversation = (
            self.conversations.get(conversation_id, dataset_id)
            if conversation_id
            else self.conversations.create(dataset_id)
        )
        # One trace per question; the conversation id groups follow-ups into a session.
        with self.tracer.trace(
            "agent.ask",
            session_id=conversation.id,
            input=question,
            dataset=info.filename,
            planning=self.config.enable_planning,
            max_attempts=self.config.max_attempts,
        ) as obs:
            response = self._answer(start, info, conversation, question)
            obs.update(
                output=response.summary,
                metadata={
                    "success": response.success,
                    "steps": len(response.steps),
                    "llm_calls": response.llm_calls,
                },
            )
        return response

    def _answer(
        self, start: float, info: DatasetInfo, conversation: Conversation, question: str
    ) -> AgentResponse:
        dataset_id = info.dataset_id
        tracker = _UsageTracker()
        dataset_text = describe_dataset(info)
        memory_text = self._memory_text(conversation)

        plan, plan_source = make_plan(
            self._caller(tracker),
            dataset_text=dataset_text,
            memory_text=memory_text,
            question=question,
            max_steps=self.config.max_steps,
            enabled=self.config.enable_planning,
        )
        ctx = _Context(
            info=info,
            data_path=self.store.data_path(dataset_id),
            conversation=conversation,
            dataset_text=dataset_text,
            memory_text=memory_text,
            question=question,
            plan=plan,
            plan_status=[""] * len(plan),
            tracker=tracker,
        )

        try:
            steps = [self._run_step(ctx, index) for index in range(1, len(plan) + 1)]
        finally:
            self.artifacts.discard_pending(dataset_id, conversation.id)

        summary, summary_warning = self._summarise(ctx, steps)
        self._remember(ctx, steps, summary)

        return AgentResponse(
            conversation_id=conversation.id,
            question=question,
            plan=plan,
            plan_source=plan_source,
            steps=steps,
            summary=summary,
            summary_warning=summary_warning,
            success=any(s.status == "succeeded" for s in steps),
            provider=self.llm.provider,
            model=tracker.model or self.llm.model,
            usage=TokenUsage(
                input_tokens=tracker.input_tokens, output_tokens=tracker.output_tokens
            ),
            llm_calls=tracker.calls,
            llm_latency_ms=round(tracker.latency_ms, 1),
            total_latency_ms=round((time.perf_counter() - start) * 1000, 1),
        )

    # ------------------------------------------------------------- LLM calls

    def _caller(self, tracker: _UsageTracker):
        """An LLM call function that records usage. Every call goes through it."""

        def call(system: str, messages: list[ChatMessage], purpose: str) -> str:
            prompt = [{"role": "system", "content": system}, *(m.model_dump() for m in messages)]
            with self.tracer.generation(purpose, model=self.llm.model, input=prompt) as gen:
                t0 = time.perf_counter()
                response = self.llm.complete(system, messages, purpose=purpose)
                tracker.add(
                    response.input_tokens,
                    response.output_tokens,
                    (time.perf_counter() - t0) * 1000,
                    response.model,
                )
                usage = {"input": response.input_tokens, "output": response.output_tokens}
                gen.update(
                    output=response.text,
                    model=response.model,
                    usage_details={k: v for k, v in usage.items() if v is not None},
                )
            return response.text

        return call

    # ------------------------------------------------------------------ steps

    def _run_step(self, ctx: _Context, index: int) -> StepTrace:
        step = ctx.plan[index - 1]
        conv = ctx.conversation
        dataset_id = ctx.info.dataset_id
        available = {
            name: self.artifacts.path(dataset_id, conv.id, name) for name in conv.artifacts
        }
        call = self._caller(ctx.tracker)

        prompt = build_code_prompt(
            dataset_text=ctx.dataset_text,
            memory_text=ctx.memory_text,
            saved_results_text=render_saved_results(conv),
            question=ctx.question,
            plan=ctx.plan,
            plan_status=ctx.plan_status,
            step_index=index,
        )
        messages = [ChatMessage(role="user", content=prompt)]
        attempts: list[Attempt] = []

        for number in range(1, self.config.max_attempts + 1):
            reply = call(CODE_SYSTEM, messages, "code" if number == 1 else "fix")
            try:
                code = extract_code(reply)
            except CodeExtractionError as exc:
                code = reply
                execution = ExecutionResult(success=False, error=str(exc), duration_ms=0.0)
            else:
                with self.tracer.span("execute", input=code) as span:
                    execution = self.executor.run(
                        code,
                        ctx.data_path,
                        artifacts=available,
                        save_result_to=self.artifacts.pending_path(
                            dataset_id, conv.id, index, number
                        ),
                    )
                    span.update(
                        output={
                            "success": execution.success,
                            "blocked": execution.blocked,
                            "result_kind": execution.result.kind if execution.result else None,
                            "duration_ms": execution.duration_ms,
                        },
                        level="DEFAULT" if execution.success else "ERROR",
                        status_message=(execution.error or "")[:500] or None,
                    )

            problem, feedback = self._check(execution, step, ctx.info, list(available))
            attempt = Attempt(number=number, code=code, execution=execution, problem=problem)
            attempts.append(attempt)
            if problem is None:
                break
            if number < self.config.max_attempts:
                # Self-correction: show the model its own code and what went wrong.
                attempt.feedback = feedback
                messages = [
                    *messages,
                    ChatMessage(role="assistant", content=f"```python\n{code}\n```"),
                    ChatMessage(role="user", content=feedback),
                ]

        return self._finish_step(ctx, index, step, attempts)

    @staticmethod
    def _check(
        execution: ExecutionResult, step: PlanStep, info: DatasetInfo, artifact_names: list[str]
    ) -> tuple[str | None, str]:
        """Classify an attempt: (None, "") if fine, else ("error"|"soft", feedback)."""
        if not execution.success:
            columns = [c.name for c in info.columns]
            return "error", error_feedback(execution.error or "", columns, artifact_names)
        result = execution.result
        if (result is None or result.kind == "empty") and not execution.chart_json:
            return "soft", soft_feedback(SOFT_NO_RESULT)
        if isinstance(result, TableResult) and result.total_rows == 0:
            return "soft", soft_feedback(SOFT_EMPTY)
        if step.needs_chart and not execution.chart_json:
            return "soft", soft_feedback(SOFT_NO_CHART)
        return None, ""

    def _finish_step(
        self, ctx: _Context, index: int, step: PlanStep, attempts: list[Attempt]
    ) -> StepTrace:
        """Pick the attempt to keep, save its result as r<k>, update the plan status."""
        # Prefer an attempt with no problem; otherwise the latest one that at least
        # ran (a "soft" result); otherwise the step failed.
        ran = [a for a in attempts if a.execution.success]
        clean = [a for a in ran if a.problem is None]
        chosen = (clean or ran or [None])[-1]

        if chosen is None:
            ctx.plan_status[index - 1] = "failed"
            return StepTrace(
                index=index,
                goal=step.goal,
                needs_chart=step.needs_chart,
                status="failed",
                attempts=attempts,
            )

        artifact_name = None
        result = chosen.execution.result
        if chosen.execution.result_saved and isinstance(result, TableResult):
            conv = ctx.conversation
            artifact_name = conv.new_artifact_name()
            pending = self.artifacts.pending_path(
                ctx.info.dataset_id, conv.id, index, chosen.number
            )
            self.artifacts.finalize(pending, ctx.info.dataset_id, conv.id, artifact_name)
            conv.artifacts[artifact_name] = ArtifactRef(
                name=artifact_name,
                source=f"turn {len(conv.turns) + 1}, step {index}: {step.goal[:100]}",
                columns=result.columns,
                dtypes=result.dtypes,
                n_rows=result.total_rows,
                preview_rows=result.rows[:3],
            )

        if artifact_name:
            ctx.plan_status[index - 1] = f"done → saved as {artifact_name}"
        else:
            first_line = render_result_preview(result, max_rows=0).splitlines()[0]
            ctx.plan_status[index - 1] = "done → " + first_line[:200]

        return StepTrace(
            index=index,
            goal=step.goal,
            needs_chart=step.needs_chart,
            status="succeeded",
            attempts=attempts,
            chosen_attempt=chosen.number,
            artifact=artifact_name,
        )

    # ---------------------------------------------------------------- summary

    def _summarise(self, ctx: _Context, steps: list[StepTrace]) -> tuple[str, str | None]:
        """Write the summary; returns (summary, warning or None)."""
        succeeded = [s for s in steps if s.status == "succeeded"]
        if not succeeded:
            # No LLM call: there's nothing true to summarise, so don't invite invention.
            last_error = steps[-1].attempts[-1].execution.error or "unknown error"
            return (
                "I couldn't answer this question: the generated code kept failing "
                f"after {len(steps[-1].attempts)} attempt(s). Last error:\n\n"
                f"```\n{trim_error(last_error)}\n```\n\nTry rephrasing the question "
                "or naming the columns to use."
            ), None

        blocks = []
        for s in steps:
            header = f"### Step {s.index}: {s.goal}"
            if s.status == "failed":
                blocks.append(f"{header}\nStatus: failed (no result)")
                continue
            execution = s.attempts[s.chosen_attempt - 1].execution  # type: ignore[operator]
            chart = "yes" if execution.chart_json else "no"
            preview = render_result_preview(execution.result, max_rows=15)
            blocks.append(
                f"{header}\nStatus: succeeded\nChart shown to the user: {chart}\n"
                f"Result:\n{wrap_untrusted(preview)}"
            )
        prompt = build_summary_prompt(ctx.question, blocks)
        messages = [ChatMessage(role="user", content=prompt)]
        call = self._caller(ctx.tracker)
        reply = call(SUMMARY_SYSTEM, messages, "summary").strip()

        warning = None
        if self.config.verify_summary:
            # Every number in the summary must come from the results (or the
            # question / dataset size). One rewrite with feedback, then a warning.
            known = self._known_numbers(ctx, succeeded)
            bad = ungrounded_numbers(reply, known)
            if bad:
                messages = [
                    *messages,
                    ChatMessage(role="assistant", content=reply),
                    ChatMessage(role="user", content=grounding_feedback(bad)),
                ]
                reply = call(SUMMARY_SYSTEM, messages, "summary").strip()
                bad = ungrounded_numbers(reply, known)
            if bad:
                warning = (
                    "This summary mentions numbers that aren't in the computed results ("
                    + ", ".join(bad[:8])
                    + "). Check the results below and the trace."
                )

        # Images in model-written Markdown can leak data via their URL when displayed.
        summary = strip_markdown_images(reply) or "The analysis finished; see the results below."
        return summary, warning

    @staticmethod
    def _known_numbers(ctx: _Context, succeeded: list[StepTrace]) -> set[float]:
        """Numbers a summary may legitimately mention."""
        known: set[float] = set()
        for step in succeeded:
            execution = step.attempts[step.chosen_attempt - 1].execution  # type: ignore[operator]
            known |= result_numbers(execution.result)
        known |= numbers_in_values([ctx.question])  # "top 5", "in 2015"
        known |= {
            float(len(ctx.plan)),  # "a 2-step analysis"
            float(ctx.info.n_rows),
            float(ctx.info.n_columns),
        }
        return known

    # ----------------------------------------------------------------- memory

    def _memory_text(self, conversation: Conversation) -> str:
        return render_history(
            conversation, self.config.memory_full_turns, self.config.memory_token_budget
        )

    def _remember(self, ctx: _Context, steps: list[StepTrace], summary: str) -> None:
        records = []
        for s in steps:
            if s.status != "succeeded":
                continue
            chosen = s.attempts[s.chosen_attempt - 1]  # type: ignore[operator]
            records.append(
                StepRecord(
                    goal=s.goal,
                    code=chosen.code,
                    artifact=s.artifact,
                    result_text=render_result_preview(chosen.execution.result, max_rows=3),
                )
            )
        conv = ctx.conversation
        conv.turns.append(Turn(question=ctx.question, summary=summary, steps=records))

        # Keep only the newest saved results on disk; memory marks evicted ones.
        while len(conv.artifacts) > self.config.max_artifacts:
            oldest = next(iter(conv.artifacts))
            del conv.artifacts[oldest]
            self.artifacts.delete(ctx.info.dataset_id, conv.id, oldest)

        self.conversations.save(conv)
