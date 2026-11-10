# 📊 AI Data Analyst Agent

Upload a CSV, ask a question in plain English, and an LLM answers it by
**writing pandas code that runs in an isolated process**. You get back a
table or number, an interactive chart, and the exact code that produced them.

> **Status: Phase 1 of 5.** Single-step question → code → result.
> The agent loop (self-correction, multi-step planning, memory) arrives in Phase 2.
> See the [roadmap](#roadmap).

## Why this design?

LLMs are bad at arithmetic over thousands of rows but good at writing code.
So the model never sees the full dataset, only its **schema, column stats and
5 sample rows**. It writes code, and the code computes the answer over all of
the data. That makes answers exact and auditable (you can read the code), and
keeps token cost the same whether the file has 100 rows or 1 million.

## Architecture (Phase 1)

```mermaid
flowchart LR
    U[User] -->|upload CSV / ask| UI[Streamlit UI]
    UI -->|HTTP JSON| API[FastAPI]
    API --> S[AnalystService]
    S -->|profile| DS[(DatasetStore<br/>DuckDB → Parquet)]
    S -->|schema + question| P[Prompt builder]
    P --> L[LLM client<br/>OpenAI / Anthropic / Gemini / Fake]
    L -->|markdown reply| X[Code extractor]
    X -->|python code| E[CodeExecutor]
    E -->|subprocess: python -I harness.py<br/>timeout · memory/CPU limits · no secrets| H[Harness<br/>df, pd, np, px]
    H -->|result JSON + Plotly JSON| S
    S -->|AskResponse| API
```

**Request lifecycle for `POST /ask`:**
1. `DatasetStore` loads the dataset's saved profile (column types, null %, min/max, sample rows).
2. The prompt builder combines a fixed **system prompt** (the code contract) with the profile and question.
3. The configured **LLM client** returns Markdown; the **code extractor** pulls out the Python.
4. The **executor** runs the code in a fresh child process that has the data preloaded as `df`.
   The code sets `result` (and optionally `fig`); the harness serialises both to JSON.
5. The API returns code, result, chart, timings and token usage. A failing execution is
   returned as data (`success: false` plus the traceback), not as an HTTP error.

## Features (Phase 1)
- CSV upload with automatic type detection and column profiling (DuckDB `SUMMARIZE`)
- Provider-agnostic LLM layer: switch OpenAI / Anthropic / Gemini with one env var
- **Fake provider**: the whole app runs offline with no API key (demo mode and tests)
- Isolated execution: separate process, timeout, memory/CPU limits, API keys stripped from its environment
- Tables, single-value answers and interactive Plotly charts
- Clean, user-code-only tracebacks (the basis for Phase 2 self-correction)
- 52 pytest tests; no network needed

## Quick start

Requires **Python 3.11+**.

```bash
git clone <your-repo-url> ai-data-analyst-agent
cd ai-data-analyst-agent
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env               # Windows: copy .env.example .env
```

Run the API and the UI in **two terminals** (venv activated in both):

```bash
uvicorn app.api.main:create_app --factory --reload
```

```bash
streamlit run ui/streamlit_app.py
```

Open http://localhost:8501, click **Load sample** in the sidebar (or upload your
own CSV) and ask a question. Interactive API docs are at http://localhost:8000/docs.

By default `LLM_PROVIDER=fake`: the app works end to end, but the "LLM" ignores
your question and returns summary statistics plus a histogram.

### Using a real LLM
Edit `.env`, set the provider and its key, then restart the API:

```ini
LLM_PROVIDER=gemini          # or openai / anthropic
GEMINI_API_KEY=your-key-here
# LLM_MODEL=                 # optional: override the default model
```

Gemini has a free tier (keys at https://aistudio.google.com/apikey), so it's a
good choice for development. Default models are in `app/llm/factory.py`.

Questions to try on `sales.csv`:
- *What is total revenue by region?*
- *Show monthly revenue as a line chart.*
- *Which product has the highest average discount?*
- *Compare units sold per category for each customer segment.*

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
| `LLM_PROVIDER` | `fake` | `fake`, `openai`, `anthropic` or `gemini` |
| `LLM_MODEL` | provider default | Model name override |
| `*_API_KEY` | – | Key for the chosen provider |
| `LLM_TEMPERATURE` | `0` | `0` = most deterministic code (not used for Anthropic) |
| `EXEC_TIMEOUT_SECONDS` | `15` | Wall-clock limit for generated code |
| `EXEC_MEMORY_LIMIT_MB` | `1024` | Memory cap for the child process (Linux) |
| `EXEC_MAX_RESULT_ROWS` | `500` | Rows returned for table results |
| `MAX_UPLOAD_MB` | `50` | Upload size limit |
| `BACKEND_URL` | `http://localhost:8000` | Where the UI finds the API |

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Status and configured LLM |
| `POST` | `/datasets` | Upload a CSV (multipart `file`) → dataset profile |
| `GET` | `/datasets/{id}` | Dataset profile |
| `POST` | `/ask` | `{"dataset_id", "question"}` → code, result, chart, timings, tokens |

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
  executor/            code_extractor.py · sandbox.py (parent) · harness.py (child)
  services/analyst.py  the pipeline: prompt → LLM → code → execute
  api/                 FastAPI app factory, dependencies, routes
ui/streamlit_app.py    thin HTTP client UI
data/samples/          sales.csv, student_marks.csv (synthetic, seeded)
scripts/               generate_sample_data.py
tests/                 pytest suite (offline, uses the fake LLM)
docs/                  phase1-walkthrough.md: file-by-file design notes
```

## Testing

```bash
pytest -q
```

```bash
ruff check . && ruff format --check .
```

Tests never call real LLM APIs. The fake provider returns scripted code, so
tests are free, fast and deterministic. Executor tests really launch child
processes, covering timeouts, memory limits, syntax and runtime errors, and
that secrets don't leak.

## Safety: current limits

Phase 1 runs generated code in a separate process with a timeout, memory/CPU
limits (Linux/macOS), a temporary working directory, and an environment
**without your API keys**. This is **not yet a security sandbox**: the code
could still import `os`, read files your user can read, or use the network.
Only run Phase 1 locally with data and models you trust. Phase 3 adds
container isolation, no network access, static checks on imports and calls,
prompt-injection defences and rate limiting.

## Roadmap
- [x] **Phase 1**: upload → question → generated pandas code → result/chart
- [ ] **Phase 2**: agent loop with tool calling: plan, execute, read errors and retry, summarise; conversation memory
- [ ] **Phase 3**: hardened sandbox (Docker/E2B, no network), import/AST checks, prompt-injection defences, rate limiting, upload expiry
- [ ] **Phase 4**: benchmark of ~100 questions over 3–5 datasets: accuracy, latency, cost; model and strategy comparisons
- [ ] **Phase 5**: SQL database connections, Langfuse tracing, Docker Compose, cloud deployment, results table

## Tested with
Python 3.13 · FastAPI 0.162 · Pydantic 2.14 · DuckDB 2.0 · pandas 3.1 ·
pyarrow 26 · Plotly 7.1 · Streamlit 1.67 · openai 3.48 · anthropic 2.7 · google-genai 3.0
