# 📊 AI Data Analyst Agent

Upload a CSV, ask a question in plain English, and an LLM **agent** answers it:
it plans the analysis, **writes pandas code that runs in a locked-down Docker sandbox**,
fixes its own errors, and explains the result in plain language, with tables,
interactive charts, and a full trace of every step and code attempt. Ask
follow-up questions: it remembers the conversation.

[![CI](https://github.com/Pratheek125/ai-data-analyst-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Pratheek125/ai-data-analyst-agent/actions/workflows/ci.yml)

![The app in demo mode: an answer with a table and a chart, and the sidebar with upload, samples and database import](docs/images/ui-demo.png)
*The UI in demo mode (no API key): a scripted plan shows the full flow.*

**Highlights:** an agent loop with planning, self-correction and memory ·
layered safety (code policy, Docker sandbox, prompt-injection defences,
rate limits, data expiry) · a 100-question evaluation benchmark · database
import · Langfuse tracing · one-command deployment with docker-compose · CI
on two Python versions with real databases.

## Why this design?

LLMs are bad at arithmetic over thousands of rows but good at writing code.
So the model never sees the full dataset, only its **schema, column stats and
5 sample rows**. It writes code, and the code computes the answer over all of
the data. That makes answers exact and auditable (you can read the code), and
keeps token cost the same whether the file has 100 rows or 1 million.

## Architecture

```mermaid
flowchart LR
    U[User] -->|upload / ask / follow-up| UI[Streamlit UI]
    UI -->|HTTP JSON| API[FastAPI]
    API --> A[AgentService]
    API -->|read-only snapshot| SQL[(Your PostgreSQL /<br/>MySQL database)]
    A -->|profile| DS[(DatasetStore<br/>DuckDB → Parquet)]
    A <-->|history, saved results| M[(Conversations: PostgreSQL<br/>+ r1, r2… Parquet)]
    A -.->|traces| LF[Langfuse]
    A -->|plan / code / fix / summary| L[LLM client<br/>OpenAI / Anthropic / Gemini / Fake]
    A -->|code| P{Code policy<br/>AST checks}
    P -->|allowed| E[CodeExecutor]
    P -.->|blocked: SafetyPolicyError<br/>fed back to the agent| A
    E -->|docker run: no network · read-only fs<br/>nobody user · mem/CPU/pids limits| H[Harness<br/>restricted builtins<br/>df, r1…, pd, np, px]
    H -->|result + chart JSON,<br/>table saved as Parquet| A
    A -->|summary + step trace| API
```

**What happens on `POST /ask`:**
1. **Plan:** the LLM splits the question into 1–4 steps (JSON). An unusable plan
   falls back to one step.
2. **Code → check → execute**, per step: the code is checked against a safety
   policy, then runs in a fresh, network-less container with the data as `df`
   and earlier results as `r1`, `r2`, …
3. **Self-correct:** if the code crashes, returns nothing, returns 0 rows, or
   skips a required chart, the model gets its code plus the trimmed error or a
   hint and tries again (max 3 attempts).
4. **Summarise:** a final call explains the results in plain language. Every
   number in the summary is **checked against the computed results**; invented
   numbers trigger a rewrite, then a visible warning.
5. **Remember:** question, summary, final code and saved results are kept for
   follow-ups, trimmed to a token budget.

The response includes the whole trace: plan, every attempt's code, error or
result, and the feedback sent to the model. The Phase 1 single-shot pipeline
is still available at `POST /ask/single` as a baseline.

## Features
- **Agent loop:** planning, multi-step analysis, self-correction on errors and suspicious results
- **Conversation memory** for follow-up questions, within a token budget
- **Step trace** in the UI: see exactly how each answer was reached
- **🔊 Audio explanation**: every answer can be read aloud by the browser's built-in
  voice (free, offline, nothing sent anywhere), with speed control
- **Polished UI**: status badges (model, sandbox), dataset overview cards, suggested
  questions generated from your columns, Chart / Result / Trace tabs, CSV download
- CSV upload with automatic type detection, column profiling (DuckDB `SUMMARIZE`)
  and exact category values; **import from PostgreSQL / MySQL** (read-only snapshot)
- Provider-agnostic LLM layer: switch OpenAI / Anthropic / Gemini, or a **free local
  model via Ollama** (no API key), with one env var
- **Fake provider**: the whole app runs offline with no API key (demo mode and tests)
- **Layered safety** (see [Security](#security)): code policy, Docker sandbox,
  prompt-injection defences, rate limiting, automatic deletion of uploads
- Tables, single-value answers and interactive Plotly charts
- **Evaluation benchmark**: 100 questions with known answers over 5 datasets,
  4 strategies compared, accuracy with confidence intervals, cost and latency
- **Production setup**: conversations in PostgreSQL, optional Langfuse tracing,
  docker-compose with automatic HTTPS, CI
- 331 pytest tests, including tests that attack the sandbox and the database import

## Quick start

**Option A: everything in Docker (one command).** Needs Docker with Compose.

```bash
cp .env.example .env
```

Set `POSTGRES_PASSWORD` (and `LLM_PROVIDER` + key for real answers) in `.env`, then:

```bash
docker compose up -d --build
```

Open http://localhost. For a public server with HTTPS, see
[docs/deploy.md](docs/deploy.md).

**Option B: local development.** Requires **Python 3.11+**.

```bash
git clone <your-repo-url> ai-data-analyst-agent
cd ai-data-analyst-agent
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env               # Windows: copy .env.example .env
```

**Build the sandbox image** (needs [Docker](https://docs.docker.com/get-docker/)
running). Without it the app still works, but generated code runs in a plain
local process that is **not** isolated from your network and files; the UI
warns you when that's the case.

```bash
docker build -f docker/sandbox.Dockerfile -t ai-analyst-sandbox:latest .
```

Run the API and the UI in **two terminals** (venv activated in both):

```bash
uvicorn app.api.main:create_app --factory --reload
```

```bash
streamlit run ui/streamlit_app.py
```

Open http://localhost:8501, click **Try it with sample sales data** (or upload
your own CSV, or import from a database) and ask a question. Interactive API docs are at http://localhost:8000/docs.

By default `LLM_PROVIDER=fake`: the app works end to end, but the "LLM" ignores
your question and runs a scripted 2-step plan (summary statistics, then a
histogram), so you can explore the step trace without a key.

### Using a real LLM
Edit `.env`, set the provider and its key, then restart the API:

```ini
LLM_PROVIDER=gemini          # or openai / anthropic
GEMINI_API_KEY=your-key-here
# LLM_MODEL=                 # optional: override the default model
```

Gemini has a free tier (keys at https://aistudio.google.com/apikey), so it's a
good choice for development. Default models are in `app/llm/factory.py`; if a
provider retires one, set `LLM_MODEL` in `.env`.

### Using a free local model (no API key)
[Ollama](https://ollama.com) runs open models on your own computer: no key,
no quota, works offline. Install it, then download a coding model (~5 GB,
needs ~8 GB of free RAM; use `qwen2.5-coder:3b` on smaller machines):

```bash
ollama pull qwen2.5-coder:7b
```

In `.env`:

```ini
LLM_PROVIDER=ollama
LLM_MODEL=qwen2.5-coder:7b
```

Restart the API. Local models are slower (often a minute or more per question
on a laptop CPU) and less accurate than large hosted models on hard questions;
the benchmark measures exactly how much.

Questions to try on `sales.csv`:
- *What is total revenue by region?* then *and as a share of the total?* (follow-up)
- *Compare revenue by region, then drill into the worst region by product.* (multi-step)
- *Show monthly revenue as a line chart.*
- *Which product has the highest average discount?*

On `student_marks.csv`:
- *What is the average math mark per section?*
- *Is attendance correlated with the average mark? Show a scatter plot.*
- *Who are the top 5 students by total marks?*
- *How many students failed in each section?*

## Configuration

All settings come from environment variables or `.env` (see `.env.example`),
loaded by `app/config.py`.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `fake` | `fake`, `openai`, `anthropic`, `gemini` or `ollama` (local, no key) |
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1` | Where Ollama runs (`http://host.docker.internal:11434/v1` from docker-compose) |
| `LLM_MODEL` | provider default | Model name override |
| `*_API_KEY` | – | Key for the chosen provider |
| `LLM_TEMPERATURE` | `0` | `0` = most deterministic code (not used for Anthropic) |
| `AGENT_ENABLE_PLANNING` | `true` | `false` = one step per question |
| `AGENT_MAX_ATTEMPTS` | `3` | Code attempts per step (`1` = no self-correction) |
| `AGENT_MAX_STEPS` | `4` | Max plan steps |
| `AGENT_MEMORY_FULL_TURNS` | `4` | Recent turns shown to the model in full |
| `AGENT_MEMORY_TOKEN_BUDGET` | `3000` | Max estimated tokens of history per prompt |
| `AGENT_MAX_ARTIFACTS` | `8` | Saved results kept per conversation |
| `EXEC_BACKEND` | `auto` | `docker` (sandbox), `subprocess` (not isolated), `auto` (Docker if the image exists) |
| `EXEC_DOCKER_IMAGE` | `ai-analyst-sandbox:latest` | Sandbox image name |
| `EXEC_MAX_CONCURRENT` | `4` | Code runs at once, server-wide |
| `EXEC_TIMEOUT_SECONDS` | `15` | Wall-clock limit for generated code |
| `EXEC_MEMORY_LIMIT_MB` | `1024` | Memory cap for generated code |
| `EXEC_MAX_RESULT_ROWS` | `500` | Rows returned for table results |
| `RATE_LIMIT_ASK_PER_MINUTE` | `10` | Questions per client per minute |
| `RATE_LIMIT_UPLOADS_PER_HOUR` | `20` | Uploads per client per hour |
| `TRUST_PROXY_HEADERS` | `false` | Use `X-Forwarded-For` (only behind your own proxy) |
| `UPLOAD_TTL_HOURS` | `24` | Uploads deleted this long after upload (`0` = keep) |
| `MAX_UPLOAD_MB` | `50` | Upload size limit |
| `DATABASE_URL` | empty (in memory) | Where conversations are stored, e.g. PostgreSQL |
| `SQL_IMPORT_MAX_ROWS` / `_TIMEOUT_SECONDS` | `200000` / `30` | Limits for database imports |
| `SQL_IMPORT_ALLOW_PRIVATE_HOSTS` | `false` | Allow importing from localhost/private networks (development only) |
| `LANGFUSE_PUBLIC_KEY` / `_SECRET_KEY` | empty (off) | Enable Langfuse tracing |
| `LANGFUSE_CAPTURE_CONTENT` | `true` | `false` = send only metadata, never prompts or data |
| `BACKEND_URL` | `http://localhost:8000` | Where the UI finds the API |
| `POSTGRES_PASSWORD`, `SITE_ADDRESS`, `DATA_DIR` | – | docker-compose only, see [docs/deploy.md](docs/deploy.md) |

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Status, LLM, sandbox backend, retention |
| `POST` | `/datasets` | Upload a CSV (multipart `file`) → dataset profile |
| `GET` | `/datasets/{id}` | Dataset profile (incl. security warnings) |
| `POST` | `/datasets/from-sql` | `{"connection_url", "table" or "query", "name"?}` → import a read-only snapshot |
| `DELETE` | `/datasets/{id}` | Delete an upload, its saved results and conversations |
| `POST` | `/ask` | `{"dataset_id", "question", "conversation_id"?}` → summary + step trace |
| `POST` | `/ask/single` | Phase 1 single-shot baseline → code, result, chart |
| `GET` | `/conversations/{id}` | Questions and answers so far |
| `DELETE` | `/conversations/{id}` | Forget a conversation and its saved results |

`/ask`, `/ask/single` and uploads are rate-limited per client (HTTP 429 with `Retry-After`).

```bash
curl -F "file=@data/samples/sales.csv" localhost:8000/datasets
```

```bash
curl -X POST localhost:8000/ask -H "Content-Type: application/json" -d '{"dataset_id": "<id>", "question": "Total revenue by region?"}'
```

## Project structure

```
app/
  config.py            typed settings from env/.env
  models.py            Pydantic models = the API contract
  llm/                 base.py (interface) · providers.py (adapters) · factory.py
  prompts/             prompt templates, versioned in code
  data/store.py        CSV → DuckDB → Parquet + column profile
  executor/            code_extractor.py · sandbox.py · runners.py (subprocess/Docker) · harness.py
  security/            code_policy.py · injection.py · rate_limit.py
  data/cleanup.py      upload expiry worker
  data/sql_import.py   database snapshot import (SSRF checks, read-only, limits)
  observability/       optional Langfuse tracing
  services/analyst.py  Phase 1 single-shot pipeline (baseline)
  agent/               loop.py · planner.py · prompts.py · memory.py · artifacts.py · sql_store.py
  api/                 FastAPI app factory, dependencies, routes
ui/streamlit_app.py    thin HTTP client UI
docker/                sandbox and app Dockerfiles, Caddyfile
docker-compose.yml     the full stack for one machine
.github/workflows/     CI
evals/                 benchmark: questions, datasets, scorer, runner, report
data/samples/          sales.csv, student_marks.csv (synthetic, seeded)
scripts/               generate_sample_data.py
tests/                 pytest suite (offline, uses the fake LLM)
docs/                  phase1–5 walkthroughs (design notes, threat model, evaluation), deploy.md
```

## Testing

```bash
pytest -q
```

```bash
ruff check . && ruff format --check .
```

Tests never call real LLM APIs. `FakeLLMClient.scripted([...])` spells out
every LLM reply in order (plan, code, fix, summary), so agent tests like
"the code fails, the fix call sees the error, the retry succeeds" are free,
fast and deterministic. Executor tests really launch child
processes, covering timeouts, memory limits, syntax and runtime errors, and
that secrets don't leak. Security tests attack each layer: blocked code,
policy bypasses stopped at runtime, and (with the image built) network,
filesystem and privilege escapes stopped by the container.

Optional integration tests run against real databases when these are set
(CI provides both as service containers):

```bash
TEST_POSTGRES_URL=postgresql+psycopg://postgres:test@localhost:5432/analyst TEST_MYSQL_URL=mysql://root:test@localhost:3306/analyst pytest -q
```

## Evaluation

`evals/` holds a benchmark of **100 questions with known answers** over 5
datasets (2 synthetic, plus public Seattle weather, Palmer penguins and
Gapminder data), covering lookups, aggregations, rankings, dates, missing
values, multi-step analysis, follow-up questions and unanswerable questions.
Expected answers are generated from reviewed reference code, and a tolerant
scorer accepts any reasonable form of a right answer (renamed columns,
rounding, row order) but not wrong values.

Four strategies are compared to show what each part of the agent is worth:
the full agent, the agent without planning, the agent without self-correction,
and the Phase 1 single-shot pipeline.

| Strategy | Accuracy (95% CI) | Avg LLM calls | Latency p50 |
|---|---|---|---|
| agent | *run the benchmark* | | |
| agent-no-plan | | | |
| agent-no-retry | | | |
| single | | | |

*To fill in this table, run the benchmark with your model (instructions in
[evals/README.md](evals/README.md)); the report prints these numbers plus
results by category and a significance test between strategies.* An oracle
LLM that answers with the reference code scores 100% on every strategy, and
a model that ignores the question scores 0%, which checks the benchmark itself.

```bash
python -m evals.run --strategy all --min-interval 6
```

```bash
python -m evals.report evals/results/*_agent.jsonl evals/results/*_single.jsonl
```

Design notes: [docs/phase4-walkthrough.md](docs/phase4-walkthrough.md).

## Security

Running LLM-written code on uploaded data is risky, so safety is layered;
no single layer is trusted to be perfect. Full threat model and design notes:
[docs/phase3-walkthrough.md](docs/phase3-walkthrough.md).

| Threat | Defences |
|---|---|
| Harmful generated code | **Code policy** (AST allowlist of imports; no file/network/process I/O, `eval`/`exec`/`open`, `__dunder__`) → **restricted builtins** at runtime → **Docker sandbox**: no network, read-only filesystem, non-root, no capabilities, memory/CPU/process limits, no secrets |
| Prompt injection in uploaded data | Data wrapped as `<untrusted_data>` in every prompt with a "data, never instructions" rule; spoofed tags neutralised; full upload scan with a visible warning; images stripped from summaries (exfiltration via image URLs) |
| Abuse and resource exhaustion | Per-client rate limits (429), server-wide concurrency cap, timeouts, max steps × attempts per question |
| Data retention | Uploads, their results and conversations deleted 24 h after upload; "Delete my data" button |
| Database import abuse (SSRF, writes, leaks) | Only PostgreSQL/MySQL; private/internal addresses refused and the checked IP used; READ ONLY transaction; timeouts and row cap; passwords never logged or echoed |
| Leaking data to tracing | Langfuse is opt-in; `LANGFUSE_CAPTURE_CONTENT=false` sends metadata only |

**Known limits:** there's no authentication (dataset ids are unguessable
random values, not access control; add Caddy `basic_auth` for a private
deployment). In docker-compose the API holds the Docker socket, which is
root-equivalent on the host. Containers share the host kernel; for
hostile multi-tenant use, run the sandbox under gVisor or switch the runner to
a microVM service such as E2B. Without the Docker image, code runs
**unisolated** (the UI shows a warning).

## Roadmap
- [x] **Phase 1**: upload → question → generated pandas code → result/chart
- [x] **Phase 2**: agent loop: plan, execute, self-correct, summarise; multi-step via saved results; conversation memory; step trace
- [x] **Phase 3**: code policy, Docker sandbox, prompt-injection defences, rate limiting, upload expiry
- [x] **Phase 4**: 100-question benchmark over 5 datasets; scorer, runner, 4 strategies, report with confidence intervals
- [x] **Phase 5**: PostgreSQL persistence, database import, Langfuse tracing, docker-compose + HTTPS for a VM, CI

**Next ideas:** fill in the evaluation table with real-model runs and improve
the weakest categories; authentication; a React front end with streamed
progress; text-to-SQL as an agent tool; a hosted microVM sandbox runner.

## Known limitations

- No user accounts or authentication (see [Security](#security)).
- Streamlit cancels a run when a new message arrives, so sending a second
  question before the first answer appears hides the first answer.
- Rate limits are per process, in memory (one API instance; Redis for more).
- Evaluation numbers for real models come from running the benchmark yourself.

## Tested with
Python 3.13 · FastAPI 0.162 · Pydantic 2.14 · DuckDB 2.0 · pandas 3.1 ·
pyarrow 26 · Plotly 7.1 · Streamlit 1.67 · openai 3.48 · anthropic 2.7 · google-genai 3.0 ·
SQLAlchemy 2.1 · psycopg 3.3 · Langfuse 5.2 · Docker 29 / Compose 5.6 · PostgreSQL 17 · MariaDB 11.
Test suite also passes on Python 3.11.
