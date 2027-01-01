# CLAUDE.md — AI Data Analyst Agent

Context file for AI coding sessions (and humans). Keep it current when the
architecture or conventions change.

## What this project is
A web app where a user uploads a CSV (later: connects a database), asks
questions in plain English, and an LLM agent answers by planning, writing and
executing Python/pandas code, fixing its own errors, and returning a
plain-language summary with tables/charts. Follow-up questions use
conversation memory; every answer comes with a full step trace.

Solo final-year major project, intended to be portfolio quality for SWE/ML
engineering job applications. The author must be able to explain every part in
reviews and interviews, so favour clear, well-commented, typed code over
clever code.

## Tech stack
- Backend: Python 3.11+, FastAPI, Pydantic v2, pydantic-settings
- LLM: provider-agnostic wrapper (`app/llm/`) — OpenAI / Anthropic / Gemini /
  Ollama (local, no key; reuses OpenAIClient with OLLAMA_BASE_URL, sends
  `max_tokens`, timeout ≥ 300 s) / `fake`, selected via `LLM_PROVIDER` in `.env`.
  Plain text completion only. Provider model names get retired: defaults live in
  `app/llm/factory.py`, users override with LLM_MODEL.
- Agent: plain Python controller loop (`app/agent/`). No LangGraph and no
  provider tool calling (decision and reasons in docs/phase2-walkthrough.md).
- Code execution (`app/executor/`): static code policy → restricted builtins →
  runner. Runner = Docker container (`docker/sandbox.Dockerfile`; no network,
  read-only fs, nobody user, mem/CPU/pids limits) or local subprocess fallback,
  chosen by `EXEC_BACKEND` (auto | docker | subprocess).
- Data: DuckDB to ingest/profile uploads (stored as Parquet); database
  snapshot import from PostgreSQL/MySQL/MariaDB (`app/data/sql_import.py`).
  Conversations in PostgreSQL when DATABASE_URL is set (`app/agent/sql_store.py`).
- Frontend: Streamlit (`ui/`) talking to the API over HTTP. Maybe React later.
- Charts: Plotly, sent between processes as Plotly JSON.
- Observability: optional Langfuse tracing behind a `Tracer` interface
  (`app/observability/tracing.py`); no-op without keys.
- Packaging: `docker-compose.yml` (Caddy → UI → API → Postgres + sandbox via
  host Docker), `docker/app.Dockerfile`, CI in `.github/workflows/ci.yml`.
  Deploy target: a VM with Docker (docs/deploy.md), not PaaS (no nested Docker).

## Roadmap
- [x] **Phase 1**: upload CSV → ask question → LLM writes pandas code → run it →
  show result table/chart. Single step, no agent loop.
- [x] **Phase 2**: agent loop: plan → code → execute → self-correct (max 3
  attempts, incl. "soft" failures) → summarise; multi-step via saved results
  (r1, r2, ...); conversation memory with token-budget trimming; step trace in UI.
- [x] **Phase 3**: safety: code policy (AST allowlist + runtime builtins),
  Docker sandbox, prompt-injection defences (untrusted-data wrapping, upload
  scan, summary image stripping), per-client rate limits + concurrency cap,
  upload expiry + delete endpoint. Threat model: docs/phase3-walkthrough.md.
- [x] **Phase 4**: evaluation (`evals/`): 100 questions / 5 datasets with
  reference code → generated expected answers; tolerant scorer; runner with 4
  strategies (agent, agent-no-plan, agent-no-retry, single) + oracle; report
  with Wilson CIs and McNemar. Real-model results come from the user's runs.
- [x] **Phase 5**: production: persistent conversations (Postgres), database
  snapshot import (SSRF-safe, read-only), Langfuse tracing, docker-compose + Caddy
  for a VM, CI (3.11/3.13, real Postgres/MariaDB, Docker tests, oracle), sample
  button. See docs/phase5-walkthrough.md and docs/deploy.md.

## Layout
```
app/
  config.py            Settings from env/.env (pydantic-settings). Single source of config.
  models.py            Pydantic domain/API models shared across modules.
  llm/                 Provider-agnostic LLM client: base.py (interface), providers.py, factory.py
  prompts/             Phase 1 prompt + describe_dataset() (schema text, reused by the agent)
  data/store.py        DatasetStore: CSV upload → DuckDB → Parquet + schema profile
  executor/            code_extractor.py; sandbox.py (CodeExecutor: policy, temp dir, timeout,
                       concurrency cap, create_executor()); runners.py (SubprocessRunner,
                       DockerRunner); harness.py runs INSIDE the child process/container
  security/            code_policy.py (AST checks), injection.py (untrusted-data wrapping,
                       detection, image stripping), rate_limit.py (sliding window + dependency)
  data/cleanup.py      purge_expired() + CleanupWorker thread (started in the app lifespan)
  data/sql_import.py   check_url (SSRF), check_query, run_query (READ ONLY txn, timeouts, row cap)
  observability/       tracing.py: Tracer (no-op), LangfuseTracer, create_tracer()
  services/analyst.py  Phase 1 single-shot pipeline (kept as baseline: POST /ask/single)
  agent/               Phase 2 agent
    loop.py            AgentService: plan → steps (code/execute/retry) → summary → remember
    planner.py         plan prompt call + tolerant JSON parsing, single-step fallback
    prompts.py         PLAN / CODE / FIX / SUMMARY prompts + rendering helpers
    memory.py          Conversation/Turn models, ConversationStore, history rendering + trimming
    artifacts.py       on-disk saved results: uploads/<dataset>/conversations/<conv>/r<k>.parquet
    sql_store.py       SqlConversationStore (same interface, JSON per row) + create_conversation_store()
  api/                 FastAPI app (main.py) + routes (routes.py) + dependency wiring (deps.py)
ui/streamlit_app.py    Streamlit UI; only talks to the API over HTTP
ui/ui_helpers.py       pure helpers (speech text + Listen widget, suggestions, overview); unit-tested.
                       Any model text embedded in HTML/JS must go through _js_string-style escaping.
.streamlit/config.toml UI theme (also copied into the app image)
docker/                sandbox.Dockerfile + requirements-sandbox.txt (pinned, keep in sync),
                       app.Dockerfile (API + UI image), Caddyfile
docker-compose.yml     full stack; DATA_DIR mounted at the SAME path on host and in the API container
evals/                 benchmark: questions.yaml, expected.json (generated), datasets/ (+SOURCES.md),
                       schema.py, scoring.py, build_expected.py, llms.py (OracleLLM, RetryingLLM),
                       run.py, report.py, stats.py, pricing.yaml; results/ is git-ignored
data/samples/          Sample CSVs (generated by scripts/generate_sample_data.py)
tests/                 pytest; uses the `fake` LLM provider, never real APIs
docs/                  Walkthroughs / design notes
```

## Key design decisions
- **The API is the product; the UI is a thin client.** Streamlit never imports
  `app.*`; it only calls HTTP endpoints, so swapping in React later is cheap.
- **Generated code passes 3 layers** (defence in depth, docs/phase3-walkthrough.md):
  1. `security/code_policy.py`: AST allowlist of imports, no file/network/
     process I/O, no eval/exec/open, no `__dunder__`, literal-only
     `df.query()`. Violations → `ExecutionResult(blocked=True)`, fed back to
     the agent as a "SafetyPolicyError" (NOT wrapped as untrusted).
  2. Harness runtime: restricted `__builtins__`, `__import__` with a DENYlist
     (`DENIED_RUNTIME_MODULES`; an allowlist breaks library-internal lazy
     imports like strftime → time), getattr refuses `_names`, `fig.show()` no-op.
  3. Runner: the Docker container is the real security boundary. The subprocess
     runner is NOT (no network/file isolation): /health and the UI say so.
- **EXEC_BACKEND=auto** uses Docker only if the image is built; `docker` fails
  fast at startup without it. Tests use subprocess; Docker tests auto-skip
  when the image is missing (`tests/test_docker_sandbox.py`).
- In Docker, the CPU rlimit can fire before the wall-clock timeout (which
  includes start-up grace): kill exit codes after the time budget are reported
  as timeouts (`KILLED_EXIT_CODES`).
- **RLIMIT_AS counts reserved, not used, memory.** `ALLOCATOR_ENV` in
  `runners.py` keeps pyarrow/glibc from reserving far more than they use; without
  it, just loading the libraries can hit the cap on some machines.
- **Code ↔ harness contract**: the dataset is preloaded as `df`; code must set
  `result` (DataFrame / Series / scalar / str) and optionally `fig` (Plotly figure).
  The harness writes a JSON file, so `print()` from user code can't corrupt output.
- **Execution failures are data, not HTTP errors.** Failed attempts appear in
  the trace (`steps[].attempts[]`); HTTP errors are only for bad input (4xx)
  or LLM provider failures (502).
- **Agent loop is ours, not a framework's.** Bounded by AGENT_MAX_STEPS ×
  AGENT_MAX_ATTEMPTS (≤ 14 LLM calls). Every LLM call goes through
  `AgentService._caller` (usage tracking) with a `purpose` label
  ("plan" | "code" | "fix" | "summary").
- **Retries**: "error" (crash / no code) → trimmed traceback (+ real column
  names on KeyError-style errors); "soft" (no result, 0-row table, missing
  required chart) → hint. A soft result on the last attempt is accepted.
- **Saved results** are Parquet (never pickle), preloaded in the sandbox as
  r1, r2, ...; per-attempt `_pending_*` files, the chosen one is renamed.
- **Memory carries** question, summary, final code per successful step and
  saved-result handles. **Never** failed attempts/tracebacks or full tables.
  Last AGENT_MEMORY_FULL_TURNS turns in full, older condensed, trimmed to
  AGENT_MEMORY_TOKEN_BUDGET (≈ 4 chars/token). In-memory store: lost on restart.
- Conversations are scoped to one dataset; ids are server-generated hex.
- **Untrusted text** (anything derived from uploaded data: schema, samples,
  saved results, history, step results, tracebacks) goes into prompts via
  `wrap_untrusted()`; every system prompt includes `UNTRUSTED_DATA_RULE`.
  When adding a new prompt input, decide: from data → wrap it.
- Summaries pass through `strip_markdown_images()` (image URLs can exfiltrate).
- **Summary numbers are verified** (`app/agent/grounding.py`): each number must
  match a result/question/dataset-size number; else one rewrite, then
  `AgentResponse.summary_warning`. Found with a 7B local model inventing counts.
- **Rate limits** are in-memory, per process, keyed by client IP;
  `X-Forwarded-For` only with TRUST_PROXY_HEADERS=true.
- **Retention**: uploads (+ saved results + conversations) are deleted
  UPLOAD_TTL_HOURS after upload (from `created_at`, not last use).
- **Dependency injection** via `app.state` + FastAPI `Depends` so tests swap in
  the fake LLM and a temp upload dir.
- Sync endpoints (FastAPI runs them in a threadpool). Still sync after Phase 2:
  the trace is returned when the answer is complete. Streaming steps live (SSE)
  is the natural reason to go async later.

## Conventions
- Python 3.11+, type hints everywhere, Pydantic v2 models for data crossing
  module boundaries. Docstrings explain *why*, not just *what*.
- Never hardcode secrets; read via `app.config.Settings` (`SecretStr`).
- Never call real LLM APIs in tests. Use `FakeLLMClient`; for agent tests use
  `FakeLLMClient.scripted([...])` so every LLM reply is spelled out in order.
- `FakeLLMClient()` with no args is the key-less demo (scripted 2-step plan);
  keep it working when changing prompts or the loop.
- Run tests: `pytest` (from the repo root, venv active). Build the sandbox
  image first to also run the Docker tests.
- Security changes need a test that shows the attack being stopped (see
  test_code_policy.py, test_docker_sandbox.py, test_injection.py).
- Keep modules small and single-purpose; new phases add modules rather than
  growing existing ones (Phase 2 added `app/agent/`).
- Each phase gets a `docs/phaseN-walkthrough.md` in the same style (what / why /
  interview questions per file).
- **Sandbox launching from a container (compose):** `docker run -v` paths are
  HOST paths. Never mount files from the app image; put anything the sandbox
  needs in the run folder (EXEC_WORK_DIR, under DATA_DIR). The harness is
  copied into each run folder for this reason.
- **Database import** must keep: backend allowlist, all-addresses-public
  check + connect to the checked IP, own-DB host block, READ ONLY transaction,
  timeouts, row cap, no password in logs/errors. Add a test for any new backend.
- **Tracing:** every new LLM call goes through `AgentService._caller` (traced);
  never send content when LANGFUSE_CAPTURE_CONTENT=false (incl. error text).
- Optional integration tests: TEST_POSTGRES_URL / TEST_MYSQL_URL (CI sets both).
- **Benchmark rules:** after editing `evals/questions.yaml` or a benchmark
  dataset, run `python -m evals.build_expected` and review the printed answers
  (watch for ties and ambiguity). The oracle must stay at 100% for every
  strategy; if a prompt layout changes, update `evals/llms.py` patterns.
  When changing prompts/agent behaviour, bump `PROMPT_VERSION` and rerun the
  benchmark to compare. Never put real prices in pricing.yaml from memory.
- Commit messages: imperative mood, one logical change per commit.

## Commands
```bash
uvicorn app.api.main:create_app --factory --reload   # API on :8000, docs at /docs
streamlit run ui/streamlit_app.py          # UI on :8501
docker build -f docker/sandbox.Dockerfile -t ai-analyst-sandbox:latest .   # sandbox image
docker compose up -d --build                # full stack (needs .env with POSTGRES_PASSWORD)
pytest -q                                  # tests
python scripts/generate_sample_data.py     # regenerate sample CSVs
python -m evals.run --strategy all --provider oracle --name oracle   # must be 100%
python -m evals.run --strategy all --min-interval 6                  # real model from .env
python -m evals.report evals/results/<baseline>.jsonl <others>.jsonl
```
