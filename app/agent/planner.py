"""Planner: ask the LLM to split a question into steps, and parse its JSON.

LLMs don't always return clean JSON: they wrap it in ```json fences, add a
sentence before it, or return a bare list. `parse_plan` tolerates all of
these. If the reply is unusable, `make_plan` falls back to a single step
whose goal is the question itself. A bad plan must never stop the user
from getting an answer, so the agent then behaves like Phase 1 plus retries.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any, Literal

from pydantic import ValidationError

from app.agent.prompts import build_plan_prompt, plan_system_prompt
from app.llm.base import ChatMessage
from app.models import PlanStep

# (system, messages, purpose) -> reply text. The loop passes its own wrapper so
# every LLM call is counted and timed in one place.
LLMCall = Callable[[str, list[ChatMessage], str], str]
PlanSource = Literal["llm", "fallback", "disabled"]


class PlanParseError(ValueError):
    pass


def parse_plan(text: str, max_steps: int) -> list[PlanStep]:
    """Extract a list of PlanSteps from an LLM reply, or raise PlanParseError."""
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    # Take the outermost JSON object or array, ignoring any prose around it.
    starts = [i for i in (cleaned.find("{"), cleaned.find("[")) if i != -1]
    if not starts:
        raise PlanParseError("No JSON found in the plan reply.")
    start = min(starts)
    end = max(cleaned.rfind("}"), cleaned.rfind("]"))
    try:
        data: Any = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise PlanParseError(f"Invalid JSON in plan: {exc}") from exc

    raw_steps = data.get("steps") if isinstance(data, dict) else data
    if not isinstance(raw_steps, list):
        raise PlanParseError("Plan JSON has no 'steps' list.")

    steps: list[PlanStep] = []
    for raw in raw_steps:
        try:
            steps.append(PlanStep.model_validate(raw))
        except ValidationError:
            continue  # skip a malformed step rather than failing the whole plan
    if not steps:
        raise PlanParseError("Plan contains no valid steps.")
    return steps[:max_steps]


def make_plan(
    call: LLMCall,
    *,
    dataset_text: str,
    memory_text: str,
    question: str,
    max_steps: int,
    enabled: bool = True,
) -> tuple[list[PlanStep], PlanSource]:
    """Return (plan, where it came from). Never raises for a bad plan reply."""
    single_step = [PlanStep(goal=question.strip()[:500], needs_chart=False)]
    if not enabled or max_steps == 1:
        return single_step, "disabled"

    prompt = build_plan_prompt(dataset_text, memory_text, question)
    reply = call(plan_system_prompt(max_steps), [ChatMessage(role="user", content=prompt)], "plan")
    try:
        return parse_plan(reply, max_steps), "llm"
    except PlanParseError:
        return single_step, "fallback"
