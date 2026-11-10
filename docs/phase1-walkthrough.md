# Phase 1 walkthrough: what each file does and why

Read this alongside the code. Each section answers **what it does**, **why it's
designed this way**, and **questions an interviewer might ask**.

---

## `app/config.py`: settings

**What:** One `Settings` class (pydantic-settings) that reads every config value
from environment variables or `.env`, with types, defaults and validation.

**Why:**
- A single source of truth: no `os.getenv("...")` scattered through the code.
- Wrong values fail at startup (`EXEC_TIMEOUT_SECONDS=abc` → validation error).
- API keys are `SecretStr`, so `print(settings)` shows `**********`.
- Relative `UPLOAD_DIR` is anchored to the project root, so behaviour doesn't
  depend on which folder you launch from.

**Interview Qs:** *How do you manage secrets?* → `.env` (git-ignored) locally,
platform secret store in production; `SecretStr` prevents accidental logging;
the code-execution child process never receives them.

---

## `app/models.py`: the data contract

**What:** Pydantic models for everything crossing a boundary: dataset profiles,
execution results, `/ask` request/response.

**Why:**
- FastAPI validates requests and generates OpenAPI docs from these automatically.
- Results are a **discriminated union** (`kind: "table" | "scalar" | "text" | "empty"`):
  one field tells the client which shape it has, so the UI can switch on it
  and Pydantic validates the right shape.
- `AskResponse` includes latency and token usage now, because Phase 4
  (evaluation) needs them, and adding them later would mean touching every layer.

---

## `app/llm/`: provider-agnostic LLM client

| File | Role |
|---|---|
| `base.py` | `LLMClient` abstract base class + `ChatMessage`, `LLMResponse`, `LLMError` |
| `providers.py` | One adapter per provider (OpenAI, Anthropic, Gemini) + `FakeLLMClient` |
| `factory.py` | `create_llm_client(settings)` picks the adapter and checks the API key |

**Why:**
- **Adapter pattern:** the rest of the app only knows `llm.complete(system, messages)`.
  Each provider's quirks stay inside its adapter: OpenAI puts the system prompt
  in the message list, Anthropic and Gemini take it as a separate parameter,
  Gemini calls the assistant role `"model"`, and token-usage fields have
  different names.
- **Factory:** one place maps config → class. Adding a provider (e.g. Ollama for
  local models) means one new adapter and one dict entry.
- **Error normalisation:** every SDK exception becomes `LLMError`, which the
  API maps to HTTP 502 (the upstream service failed, not us).
- **Lazy SDK imports** inside constructors: fast startup, and an SDK problem only
  matters if you choose that provider.
- **`FakeLLMClient`:** deterministic tests with no network or cost, and a demo
  mode without a key. It records `calls` so tests can assert on the prompt.

**Interview Qs:** *Why not LangChain?* → For one call, a 30-line adapter is simpler,
easier to debug, and shows I understand the APIs. I'd adopt LangGraph in Phase 2
only if the agent's control flow becomes complex enough to need it.

---

## `app/prompts/code_generation.py`: prompt templates

**What:** The system prompt (the contract with the executor) and a function
that renders the dataset profile + question into the user message.

**Why:**
- The system prompt is precise about the contract: `df` already exists,
  set `result`, optionally set `fig`, which libraries are available, and reply
  with one code block. Vague instructions give un-runnable code.
- **Schema, not data:** we send column types, null %, distinct counts, min/max
  and 5 sample rows. The LLM writes code; the computer computes. Cost stays
  constant regardless of file size, and less data goes to the provider.
- `PROMPT_VERSION` lets Phase 4 compare prompt versions.
- Long cell values are truncated: fewer tokens and a smaller surface for prompt
  injection hidden in the data (a real defence comes in Phase 3).

---

## `app/data/store.py`: dataset ingestion

**What:** `save_csv()` parses the upload with DuckDB, saves it as Parquet,
profiles it with `SUMMARIZE`, and writes `meta.json`. `get()` and `data_path()`
read it back.

**Why:**
- **DuckDB** sniffs delimiters, headers and types (dates become `DATE`, not
  strings) and computes per-column stats in one SQL statement, fast even on big
  files. It's also the natural path to SQL databases in Phase 5.
- **Parquet** keeps those types, so the `df` the code receives matches the schema
  the LLM was shown, and it loads much faster than re-parsing CSV per question.
- **Path-traversal protection:** IDs are server-generated UUIDs and are checked
  against `^[0-9a-f]{32}$` before touching the filesystem, so
  `../../etc/passwd` can't escape the uploads folder.
- Failed uploads clean up their half-written folder.

**Interview Qs:** *Why not keep everything in memory?* → Multiple workers or a
restart would lose it; the disk layout maps directly to object storage (S3)
later. *Why a file per dataset rather than one DuckDB database?* → Simple, no
locking between concurrent requests, and easy to delete when uploads expire (Phase 3).

---

## `app/executor/`: running generated code

| File | Runs in | Role |
|---|---|---|
| `code_extractor.py` | API process | Pull Python out of the LLM's Markdown reply |
| `sandbox.py` | API process | Launch the child process, enforce timeout, parse output |
| `harness.py` | **child process** | Apply limits, load `df`, `exec` the code, serialise `result`/`fig` |

**Why a separate process (not `exec()` in the server)?**
- **Isolation:** a crash, infinite loop or memory blow-up kills the child, not the API.
- **Killable:** you can always kill a process; you can't safely kill a Python thread.
- **Limits:** `resource.setrlimit` caps memory (`RLIMIT_AS`) and CPU time;
  soft = hard, so the code can't raise them back.
- **No secrets:** the child gets a minimal environment (PATH, HOME, thread
  settings), so `os.environ["OPENAI_API_KEY"]` isn't there. A test checks this.
- **Fresh state:** each run starts clean.
- `python -I` (isolated mode) ignores `PYTHON*` env vars and user site-packages.

**Design details worth explaining:**
- Results go to an **output file**, not stdout, so `print()` in generated code can't
  corrupt the JSON. stdout is captured separately for debugging.
- Tracebacks are **filtered to frames from the generated code** (filename
  `<analysis>`, source registered in `linecache`). Phase 2 feeds these errors
  back to the LLM, and shorter, focused errors fix better.
- Table results reset a *meaningful* index (groupby keys) into a column but drop
  plain row numbers; they're capped at `EXEC_MAX_RESULT_ROWS` with
  `truncated`/`total_rows` reported.
- `pyarrow` (not DuckDB) loads the data in the child: DuckDB's engine reserves a
  lot of virtual memory up front and crashed under the memory limit. We found
  this by testing, which is a good story for an interview.
- Execution errors are **returned, not raised**: they are an expected outcome.

**Honest limitation:** this is not a security boundary yet. Code can import
`os`, read files and use the network. Phase 3 adds a container with no network
and static checks. Say this proactively in reviews; it shows you understand
the threat model.

---

## `app/services/analyst.py`: the pipeline

**What:** `AnalystService.ask(dataset_id, question)`: load profile → build prompt →
call LLM → extract code → execute → assemble `AskResponse` with timings.

**Why:**
- **Service layer:** business logic independent of HTTP. The Phase 4 benchmark
  script will call `ask()` directly, without a server.
- **Dependency injection:** the LLM, store and executor are passed in, never
  created inside. Tests inject `FakeLLMClient`; Phase 2 can wrap or replace this
  with an agent loop without touching the API.

---

## `app/api/`: HTTP layer

| File | Role |
|---|---|
| `main.py` | `create_app()` factory: builds shared objects once, stores them on `app.state` |
| `deps.py` | `StoreDep`, `AnalystDep`, ...: `Annotated[T, Depends(fn)]` aliases |
| `routes.py` | Thin endpoints: validate → call service → map exceptions to status codes |

**Why:**
- **App factory** (`uvicorn ... --factory`): tests build isolated apps with a temp
  upload dir and a fake LLM; importing the module has no side effects.
- **Fail fast:** a misconfigured provider/key errors at startup, not on the first user request.
- **Status codes:** 400 bad file, 404 unknown dataset, 413 too large, 422 invalid
  body (automatic), 502 LLM provider failed. Code that fails to run → 200 with
  `success: false`.
- **Sync handlers:** the work is blocking (DuckDB, subprocess, SDK calls);
  FastAPI runs `def` handlers in a threadpool so the event loop stays free.
- Upload size is checked by reading at most `limit + 1` bytes.

---

## `ui/streamlit_app.py`: front end

**What:** Sidebar to upload or load a sample; dataset preview and profile; chat-style
Q&A showing table/metric/text, Plotly chart, generated code, timings and tokens.

**Why:**
- **Talks to the API only over HTTP** and never imports `app`, so it can be replaced
  by React without backend changes.
- Streamlit reruns the script on every interaction, so state (active dataset,
  history) lives in `st.session_state`, and a file is uploaded once per distinct file.
- Mixed-type result columns (e.g. `describe()`) are converted to strings because
  Streamlit's Arrow conversion needs one type per column.
- History is display-only in Phase 1. The LLM doesn't see earlier turns yet (Phase 2).

---

## `tests/`

| File | Covers |
|---|---|
| `test_code_extractor.py` | fences, multiple blocks, no fences, cut-off replies, empty replies |
| `test_store.py` | type inference, null %, preview, path traversal, bad uploads + cleanup |
| `test_executor.py` | tables/scalars/text/charts, truncation, dates, stdout, tracebacks, timeout, memory limit, secret isolation |
| `test_analyst_service.py` | full pipeline with fake LLM, prompt content, failure handling |
| `test_api.py` | upload → ask over HTTP, 400/404/413/422/502 paths |
| `test_llm_factory.py` | provider selection, missing-key errors, secret masking, path config |

Tests ignore your real `.env` (`_env_file=None`) so they never use real keys.

---

## `scripts/generate_sample_data.py` + `data/samples/`

Synthetic but realistic data from a **fixed seed**: sales with Q4 seasonality,
price tiers and discounts; student marks correlated through a hidden "ability"
score, with attendance effects, a section B bonus in math, and ~2% missing
marks. Because it's reproducible, Phase 4 can compute exact expected answers.
