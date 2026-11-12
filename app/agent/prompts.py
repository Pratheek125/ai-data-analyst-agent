"""Prompt templates for the Phase 2 agent: PLAN, CODE, FIX and SUMMARY.

Each LLM call in the loop has one narrow job and its own prompt:

    PLAN     question → JSON list of steps            (no code)
    CODE     one step → one ```python block           (sees schema, memory, plan, saved results)
    FIX      failed code + trimmed error → corrected code  (sent as follow-up chat turns)
    SUMMARY  step results → plain-language answer     (no code, numbers only from results)

Narrow prompts are easier to get right, test and improve than one giant
"do everything" prompt, and Phase 4 can evaluate each stage separately.

Rendering helpers (`render_result_preview`, `trim_error`) live here too, so
everything that decides "what text the LLM sees" is in one file.
"""

from __future__ import annotations

import json
from typing import Any

from app.models import PlanStep, ResultPayload, TableResult
from app.security.injection import UNTRUSTED_DATA_RULE, wrap_untrusted

PROMPT_VERSION = "agent-v2"  # v2: untrusted-data wrapping + safety policy rule

# ---------------------------------------------------------------------------
# PLAN
# ---------------------------------------------------------------------------

_PLAN_SYSTEM = """\
You plan data analyses. You get a dataset description, the conversation so \
far, and a new question. Break the work into a short list of analysis steps. \
Another assistant will write pandas code for each step, in order, and each \
step can use the results of earlier steps.

Rules:
- Use as FEW steps as possible. A question answered by one number, one table \
or one chart is ONE step.
- Use several steps only when later work depends on an earlier result, e.g. \
"compare regions, then drill into the worst one": step 1 compares regions, \
step 2 analyses the region found in step 1.
- At most {max_steps} steps.
- Each goal is one specific sentence naming the columns, filters and \
aggregations to use (use exact column names and values from the schema).
- Set "needs_chart" to true when a chart makes that step clearer: trends over \
time, comparisons across categories, distributions, relationships. Usually at \
most one step needs a chart. If the user asks for a chart, one step must have it.
- For follow-up questions, use the conversation so far to resolve references \
like "it", "that region" or "the same, but monthly".
- If the question cannot be answered from this data, return one step whose \
goal explains what is missing.

Reply with JSON only, no prose and no code fences, in exactly this shape:
{{"steps": [{{"goal": "...", "needs_chart": false}}]}}"""


def plan_system_prompt(max_steps: int) -> str:
    return _PLAN_SYSTEM.format(max_steps=max_steps) + "\n\n" + UNTRUSTED_DATA_RULE


def build_plan_prompt(dataset_text: str, memory_text: str, question: str) -> str:
    parts = [dataset_text]
    if memory_text:
        parts.append(memory_text)
    parts.append(f"## New question\n{question.strip()}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# CODE
# ---------------------------------------------------------------------------

CODE_SYSTEM = (
    """\
You are an expert data analyst who writes Python pandas code for ONE step of \
an analysis plan.

Execution environment:
- A pandas DataFrame named `df` is ALREADY loaded with the full dataset. Never \
read files, and never create or mock data.
- Results saved by earlier steps are ALREADY loaded as DataFrames named r1, r2, \
... (listed under "Saved results"). Use them when the step builds on them.
- Already imported: pandas as pd, numpy as np, plotly.express as px, \
plotly.graph_objects as go. Do not import other libraries. No network or files.

Rules:
1. Store the step's answer in `result`: a DataFrame or Series for tables \
(sorted sensibly, clear column names), a number or short string for single \
values. Set `result` even when you also make a chart.
2. Use only listed columns; names are case-sensitive. When filtering text \
columns, use the exact values listed in the schema.
3. Dates: DATE/TIMESTAMP columns are datetime64. Filter with \
pd.Timestamp("2024-03-01"). For monthly data use \
df[col].dt.to_period("M").astype(str); for month names use .dt.month_name().
4. Missing values: aggregations skip NaN; say so if many values are missing.
5. Charts (assign ONE Plotly figure to `fig` when the step requires a chart, \
or when it clearly helps): line chart for trends over time, bar chart for \
comparing categories (sorted), histogram for distributions, scatter for two \
numeric columns. Avoid pie charts. Always set a title and readable axis labels.
6. If the step cannot be done with this data, set `result` to a short string \
explaining why.
7. Keep the code short and readable. Do not use print().
8. Safety policy (violations are rejected without running): no file, network \
or system access, no eval/exec/open, no __dunder__ attributes, no reading or \
writing files (read_csv, to_csv, ...). Use boolean indexing instead of \
df.query()/df.eval().

Reply with exactly one ```python code block and nothing else.

"""
    + UNTRUSTED_DATA_RULE
)


def build_code_prompt(
    *,
    dataset_text: str,
    memory_text: str,
    saved_results_text: str,
    question: str,
    plan: list[PlanStep],
    plan_status: list[str],
    step_index: int,
) -> str:
    """The first message for a step. `plan_status[i]` is e.g. "done → r4" or ""."""
    step = plan[step_index - 1]
    plan_lines = []
    for i, (s, status) in enumerate(zip(plan, plan_status, strict=True), start=1):
        marker = "  ← current step" if i == step_index else (f"  [{status}]" if status else "")
        plan_lines.append(f"{i}. {s.goal}{marker}")

    chart_rule = (
        "required: create a Plotly figure named `fig`"
        if step.needs_chart
        else "optional: only if it clearly helps"
    )
    parts = [dataset_text]
    if memory_text:
        parts.append(memory_text)
    if saved_results_text:
        parts.append(saved_results_text)
    parts += [
        f"## Current question\n{question.strip()}",
        "## Plan\n" + "\n".join(plan_lines),
        f"## Current step ({step_index} of {len(plan)})\nGoal: {step.goal}\nChart: {chart_rule}",
    ]
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# FIX (feedback after a failed attempt)
# ---------------------------------------------------------------------------

MAX_ERROR_LINES = 20
MAX_ERROR_CHARS = 1500


def trim_error(error: str) -> str:
    """Keep the END of a traceback (where the actual error is), bounded in size."""
    lines = error.strip().splitlines()[-MAX_ERROR_LINES:]
    text = "\n".join(lines)
    return text if len(text) <= MAX_ERROR_CHARS else "…" + text[-MAX_ERROR_CHARS:]


_FIX_SUFFIX = "Fix the code. Reply with the complete corrected code in one ```python block."


def error_feedback(error: str, column_names: list[str], artifact_names: list[str]) -> str:
    """Feedback for code that crashed, was blocked, or for a reply with no code."""
    if error.startswith("SafetyPolicyError"):
        # Our own policy message (it contains real instructions): not wrapped.
        parts = [f"That code was rejected:\n```\n{error}\n```"]
    else:
        # Tracebacks can echo data values (e.g. KeyError: '<cell text>'), so wrap them.
        parts = ["That code failed with this error:\n" + wrap_untrusted(trim_error(error))]
    # Column-name mistakes are the most common failure: remind the model of the real names.
    if any(marker in error for marker in ("KeyError", "not in index", "has no attribute")):
        parts.append("Available columns in `df`: " + ", ".join(column_names) + ".")
        if artifact_names:
            parts.append("Saved results available: " + ", ".join(artifact_names) + ".")
    parts.append(_FIX_SUFFIX)
    return "\n\n".join(parts)


SOFT_EMPTY = (
    "The code ran, but `result` is empty (0 rows). Check that filter values match "
    "the exact values listed in the schema (case-sensitive) and that date ranges "
    "fall inside the data. If an empty result is genuinely the correct answer, set "
    "`result` to a short string saying so."
)
SOFT_NO_RESULT = "The code ran but did not set `result`. Assign the step's answer to `result`."
SOFT_NO_CHART = "This step requires a chart, but no Plotly figure was assigned to `fig`."


def soft_feedback(hint: str) -> str:
    return f"{hint}\n\n{_FIX_SUFFIX}"


# ---------------------------------------------------------------------------
# SUMMARY
# ---------------------------------------------------------------------------

SUMMARY_SYSTEM = (
    """\
You explain data analysis results to a non-technical user.

Answer the user's question using ONLY the step results provided.
- Start with a direct answer in one or two sentences.
- Then 2 to 5 bullet points with the key numbers and what they mean.
- Use only numbers that appear in the results. Round sensibly. Never invent \
values. If a table was cut off, describe only the rows shown.
- If a step failed, say briefly what could not be determined.
- Do not mention code, variable names (like r1) or the internal steps.
- Use Markdown. Do not include images or HTML. Stay under 200 words.

"""
    + UNTRUSTED_DATA_RULE
)


def build_summary_prompt(question: str, step_blocks: list[str]) -> str:
    return f"## Question\n{question.strip()}\n\n## Step results\n" + "\n\n".join(step_blocks)


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------


def _cell(value: Any, limit: int = 40) -> Any:
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, str) and len(value) > limit:
        return value[: limit - 1] + "…"
    return value


def render_result_preview(result: ResultPayload | None, max_rows: int = 10) -> str:
    """Compact text version of a step result for prompts (tables: first rows as JSON)."""
    if result is None or result.kind == "empty":
        return "(no result)"
    if result.kind == "scalar":
        return f"value: {json.dumps(result.value, default=str)}"
    if result.kind == "text":
        return f"text: {result.value[:500]}"
    assert isinstance(result, TableResult)
    lines = [
        f"table, {result.total_rows} rows × {len(result.columns)} columns: "
        + ", ".join(result.columns)
    ]
    for row in result.rows[:max_rows]:
        lines.append(json.dumps([_cell(v) for v in row], default=str))
    if result.total_rows > max_rows:
        lines.append(f"… ({result.total_rows - max_rows} more rows not shown)")
    return "\n".join(lines)
