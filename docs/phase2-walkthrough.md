# Phase 2 walkthrough: the agent loop

Read this alongside the code, like `phase1-walkthrough.md`. Each section covers
**what it does**, **why it's designed this way**, and **questions an interviewer
might ask**.

Phase 1 was one shot: question → code → run. Phase 2 makes it an **agent**:

```
question
  → PLAN       1–4 steps as JSON              (planner.py)
  → for each step:
        CODE → EXECUTE → check               (loop.py)
          ok?  ──► save result as r<k>        (artifacts.py)
          no   ──► FIX: previous code + trimmed error / hint → EXECUTE → …
                   at most 3 attempts
  → SUMMARY    plain-language answer from the step results only
  → remember the turn for follow-up questions (memory.py)
```

---

## The big decision: a plain Python loop (no LangGraph, no tool calling)

**What:** `AgentService` (`app/agent/loop.py`) is ordinary Python: a `for`
loop over plan steps with an inner retry loop. The LLM is called with plain
text prompts; our code decides what happens next.

**Why:**
- **Bounded by construction:** at most 1 plan + 4 steps × 3 attempts + 1 summary
  = 14 LLM calls. A free-running "let the model call tools until it's done"
  agent needs extra guards against loops and runaway cost.
- **Same behaviour on every provider.** Tool calling has a different format for
  OpenAI, Anthropic and Gemini; plain text needs nothing provider-specific.
- **Testable:** `FakeLLMClient.scripted([...])` spells out every reply, so tests
  check exact sequences like "code fails → fix call sees the error → succeeds".
- **Explainable:** the "graph" is a straight line with one retry loop. LangGraph
  pays off for branching graphs, parallel branches, checkpoint/resume or
  human-in-the-loop pauses. We have none of those, so it would add concepts
  without adding capability.

**Interview Qs:**
- *Isn't this just a pipeline, not an agent?* → It's a *controlled* agent: the
  model decides the plan, the code and how to fix errors; our code decides the
  control flow and the limits. Fully autonomous tool-calling agents are less
  predictable, and predictability matters when you're running generated code.
- *When would you switch to tool calling?* → If the model needs to choose among
  many actions (query SQL, fetch a web page, ask the user). Phase 4 can compare
  both strategies on the same benchmark.

---

## `app/agent/prompts.py`: four focused prompts

| Prompt | Input | Output |
|---|---|---|
| PLAN | schema, memory, question | JSON `{"steps": [{"goal", "needs_chart"}]}` |
| CODE | schema, memory, saved results, plan with status, current step | one ```python block |
| FIX | (follow-up chat turns) previous code + trimmed error or hint | corrected code |
| SUMMARY | question + each step's result preview | Markdown answer |

**Why:**
- **One job per prompt.** Small prompts are easier to get right, and Phase 4 can
  measure each stage separately (e.g. "planning made it worse on simple questions").
- **FIX is a continuation of the CODE chat**: `[user: step prompt, assistant: its
  code, user: "that failed with …"]`. The model sees its own mistake in context,
  which works better than a fresh prompt.
- **`trim_error`** keeps the *last* 20 lines (max 1500 chars) of the traceback,
  because that's where the actual error is. The harness already strips library
  frames (Phase 1), so errors are short and point at the generated code.
- **Column-name hint:** on `KeyError` / "not in index" / "has no attribute",
  the feedback repeats the real column names. Column mistakes are the most
  common failure, and this turns most of them into one-retry fixes.
- **Summary only sees results.** It gets result previews (≤15 rows), not the
  code, and is told to use only numbers from them. That makes hallucinated
  numbers much less likely (it doesn't make them impossible; Phase 4 measures it).
- **CODE rules encode known pitfalls:** exact category values, date filtering
  with `pd.Timestamp`, `.dt.to_period("M").astype(str)` for monthly charts,
  and chart-type guidance (line = trend, bar = categories, histogram =
  distribution, scatter = relationship, avoid pies).

---

## `app/agent/planner.py`: tolerant JSON parsing with a fallback

**What:** `make_plan()` calls the LLM with `purpose="plan"` and parses the
reply with `parse_plan()`, which accepts clean JSON, ```json fences, prose
around the JSON, or a bare list. Malformed steps are skipped, extra steps cut.

**Why:** LLM output is unreliable text, so parse it defensively. If the plan
is unusable, the question runs as **one step**, i.e. Phase 1 plus retries. A bad
plan must never stop the user from getting an answer. `plan_source`
(`llm` / `fallback` / `disabled`) is returned so the UI and Phase 4 can see
how often this happens.

**Interview Q:** *Why not JSON mode / structured outputs?* → Each provider
exposes it differently; tolerant parsing + fallback works everywhere and is
tested. Provider structured outputs would be a good optimisation later.

---

## `app/agent/loop.py`: the controller

**What:** `AgentService.ask(dataset_id, question, conversation_id)`.

Key pieces:
- **`_caller`**: every LLM call goes through one function that records calls,
  tokens and latency (`_UsageTracker`). The response reports `llm_calls`,
  total tokens and time: the raw material for Phase 4's cost table.
- **`_check`**: classifies each attempt:
  - `"error"`: code crashed, or the reply had no code → retry with the error.
  - `"soft"`: code ran but the result looks wrong: no `result`, a 0-row table,
    or no chart when the plan asked for one → retry with a hint.
  - If the **last** attempt is still soft, accept it: "no students scored
    over 100" can be a correct empty answer.
- **`_finish_step`**: chooses which attempt to keep: the last clean one, else
  the last one that ran, else the step failed. Then it promotes that attempt's
  pending Parquet file to `r<k>`.
- **A failed step doesn't stop later steps**; the summary is told which failed.
  If *every* step fails, no summary LLM call is made: a fixed message with the
  last error is returned, so the model can't invent an answer from nothing.
- **Strategy switches** for Phase 4: `AGENT_ENABLE_PLANNING=false` (single
  step) and `AGENT_MAX_ATTEMPTS=1` (no self-correction).

**Interview Qs:**
- *How do you stop infinite loops/cost blow-ups?* → Hard limits on steps and
  attempts, a timeout per execution, and no free-running tool loop.
- *What counts as success?* → The code ran and the result passed the soft
  checks. Correctness is Phase 4's job (benchmark with known answers).

---

## `app/agent/artifacts.py` + harness changes: saved results (`r1`, `r2`, …)

**What:** When a step's result is a table, the harness also writes the full
table to Parquet. The chosen file becomes `r<k>.parquet` in
`uploads/<dataset>/conversations/<conversation>/`. Later code (later steps
*or later questions*) gets it preloaded as a DataFrame named `r<k>`.

**Why:**
- **Multi-step analysis** ("compare regions, then drill into the worst one"):
  step 2 does `worst = r1.iloc[0]["region"]` instead of recomputing step 1.
- **Each run is still a fresh process** (Phase 1's isolation is kept); state
  passes between runs only as data files, never as live Python objects.
- **Parquet, not pickle:** unpickling can execute code and breaks across
  library versions. Parquet is typed (dates stay dates) and safe to load.
- **Pending files per attempt**, renamed only for the chosen attempt, so the
  saved file always matches what the trace says was used.
- The saved table is produced by the same `to_table()` used for display, so
  `r1` has exactly the columns the model saw in the preview.

---

## `app/agent/memory.py`: conversation memory

**What carries between turns, and why:**

| Kept | Why |
|---|---|
| question + final summary | resolves "it", "that region", "the same but monthly" |
| final code of each successful step | lets the model adapt previous code instead of starting over |
| saved-result handles `r<k>` (columns, dtypes, 3-row preview) | follow-ups can reuse results without recomputing |

| Not kept | Why |
|---|---|
| failed attempts and tracebacks | noise; models tend to repeat mistakes they see |
| full result tables | too big for prompts; code loads them as `r<k>` instead |

**Keeping it within the context window** (`render_history`):
1. The last 4 turns are rendered in full; older turns get one line each
   ("Q: … → A: first sentence").
2. If over `AGENT_MEMORY_TOKEN_BUDGET` (default 3000, estimated as
   characters ÷ 4), show fewer turns in full, down to just the latest.
3. Then drop the oldest condensed lines. The latest turn is always kept.

Summaries (600 chars) and code (800 chars) are clipped, and only the newest
8 saved results stay on disk; evicted ones show as "result no longer saved".

**Storage:** `ConversationStore` is an in-memory dict with a lock. `get()`
returns a copy, so a request that fails halfway can't leave partial state.
Its methods map onto PostgreSQL tables later. Limitation: memory is lost on
restart.

**Interview Qs:**
- *Why not send the whole chat history?* → Cost and accuracy: long contexts
  are expensive and models get distracted by irrelevant old turns.
- *Why estimate tokens instead of counting?* → Exact counts need each
  provider's tokenizer; a 4-chars-per-token estimate is enough for a safety
  budget and works for all three providers.
- *Summarising old turns with an LLM?* → Possible, but it costs an extra call
  per turn. Truncating to the first sentence is free and deterministic.

---

## API and UI changes

- `POST /ask` → the agent; takes optional `conversation_id`, returns the full
  trace (`plan`, `steps[].attempts[]`, `summary`, usage).
- `POST /ask/single` → Phase 1 pipeline, kept as the baseline for Phase 4.
- `GET /conversations/{id}` (questions + summaries) and `DELETE` (also deletes
  saved results). A conversation can only be used with its own dataset (404 otherwise).
- UI: summary, main result and charts on top; **"How I got this answer"**
  shows the plan and a tab per attempt (✅ / ⚠️ soft / ❌ error) with code,
  error or result, and the exact feedback sent to the model. "New conversation"
  forgets the memory.

---

## Failure → fix map

The real failure list from manual testing wasn't available when this phase
was built, so these are **assumed** common failures. Replace this table with
the real list and re-check each one.

| # | Failure | Fix |
|---|---|---|
| F1 | Wrong/miscased column → KeyError | retry with traceback + real column names |
| F2 | Filter value mismatch → empty result | exact values of low-cardinality text columns in the schema; empty result = soft retry |
| F3 | Date handling mistakes | CODE prompt date rules; retry on error |
| F4 | Any runtime error ends the answer | up to 3 attempts with trimmed traceback |
| F5 | Follow-ups fail | conversation memory + saved results `r<k>` |
| F6 | Multi-part questions half-answered | planner splits into steps |
| F7 | Missing/wrong/unnecessary chart | `needs_chart` in plan, chart rules, soft retry when a required chart is missing |
| F8 | Raw table, no explanation | SUMMARY step |
| F9 | Reply has no code | counts as a failed attempt and is retried |
| F10 | Invented numbers in explanations | summary sees only result previews; no summary call if nothing succeeded; **every number in the summary is checked against the results** (`app/agent/grounding.py`): one rewrite with feedback, then a visible warning |

---

## Summary number check (`app/agent/grounding.py`), added after real testing

**What happened:** with a local 7B model (Ollama) on Kaggle IPL data, the code
was right (`df['winner'].value_counts().idxmax()` → "Mumbai Indians"), but the
summary added "10 wins, 9 wins, 8 wins…": numbers that appear nowhere in the
results (the real counts are well over 100). The prompt rule "use only numbers
from the results" wasn't enough for a small model.

**The fix turns the rule into a check:** every number written in the summary
must match a number in the step results, the question, or the dataset's size,
within the summary's own rounding (and percentages match fractions: 94.2% ↔
0.942). If any don't, the model gets one rewrite with feedback naming the
unsupported numbers; if it still invents, the answer shows a warning.
`AGENT_VERIFY_SUMMARY=false` turns it off.

**Limits (say them):** it can't catch an invented number that happens to equal
a number in the results, and it flags legitimate derived numbers (a difference
of two results), which then get rewritten or warned about.

**Interview Q:** *Why not just trust a better prompt?* → Prompts reduce errors;
checks catch the ones that remain. The same idea ("verify, don't trust") runs
through the project: code policy before execution, sandbox during, scorer and
grounding after.

## `tests/` (Phase 2 additions)

| File | Covers |
|---|---|
| `test_fake_llm.py` | scripted replies in order, demo routing by purpose |
| `test_planner.py` | JSON/fenced/prose/bare-list plans, truncation, malformed → fallback, planning off, error trimming, column hints |
| `test_agent_loop.py` | success, retry after error (fix sees code + error), give up after 3, max_attempts=1, soft retries (empty, missing chart), soft accepted on last attempt, keep earlier soft attempt over later crash, multi-step drill-down via `r1`, failed step + later step, no-code reply, planning off, bad plan, demo mode, pending files cleaned |
| `test_memory.py` | follow-up sees summary/code/`r1` and reuses it, failed attempts not remembered, eviction, full vs condensed turns, budget respected, latest turn kept, store scoping and copies |
| `test_executor.py` (+) | artifact save/reload, dates survive, scalars not saved, mixed-type tables saved |
| `test_store.py` (+) | exact top values, high-cardinality skipped, values shown in prompt |
| `test_api.py` (+) | trace + conversation round trip, 404s, cross-dataset reuse rejected, delete removes files |
