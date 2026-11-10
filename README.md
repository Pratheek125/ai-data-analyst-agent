# 📊 AI Data Analyst Agent

Upload a CSV, ask a question in plain English, and an LLM **agent** answers it:
it plans the analysis, **writes pandas code that runs in an isolated process**,
fixes its own errors, and explains the result in plain language, with tables,
interactive charts, and a full trace of every step and code attempt. Ask
follow-up questions: it remembers the conversation.

> **Status: Phase 2 of 5.** Agent loop with self-correction, multi-step
> analysis and conversation memory. See the [roadmap](#roadmap).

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
    A -->|profile| DS[(DatasetStore<br/>DuckDB → Parquet)]
    A <-->|history, saved results| M[(ConversationStore<br/>+ r1, r2… Parquet)]
    A -->|plan / code / fix / summary| L[LLM client<br/>OpenAI / Anthropic / Gemini / Fake]
    A -->|code| E[CodeExecutor]
    E -->|subprocess: python -I harness.py<br/>timeout · memory/CPU limits · no secrets| H[Harness<br/>df, r1…, pd, np, px]
    H -->|result + chart JSON,<br/>table saved as Parquet| A
    A -->|summary + step trace| API
```

**What happens on `POST /ask`:**
1. **Plan:** the LLM splits the question into 1–4 steps (JSON). An unusable plan
   falls back to one step.
2. **Code → execute → check**, per step: the code runs in a fresh child process
   with the data as `df` and earlier results as `r1`, `r2`, …
3. **Self-correct:** if the code crashes, returns nothing, returns 0 rows, or
   skips a required chart, the model gets its code plus the trimmed error or a
   hint and tries again (max 3 attempts).
4. **Summarise:** a final call explains the results in plain language, using
   only numbers from the results.
5. **Remember:** question, summary, final code and saved results are kept for
   follow-ups, trimmed to a token budget.

The response includes the whole trace: plan, every attempt's code, error or
result, and the feedback sent to the model. The Phase 1 single-shot pipeline
is still available at `POST /ask/single` as a baseline.

## Features
- **Agent loop:** planning, multi-step analysis, self-correction on errors and suspicious results
- **Conversation memory** for follow-up questions, within a token budget
- **Step trace** in the UI: see exactly how each answer was reached
- CSV upload with automatic type detection, column profiling (DuckDB `SUMMARIZE`)
  and exact category values
- Provider-agnostic LLM layer: switch OpenAI / Anthropic / Gemini with one env var
- **Fake provider**: the whole app runs offline with no API key (demo mode and tests)
- Isolated execution: separate process, timeout, memory/CPU limits, API keys stripped from its environment
- Tables, single-value answers and interactive Plotly charts
- Clean, user-code-only tracebacks (the basis for Phase 2 self-correction)
- 105 pytest tests; no network needed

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
good choice for development. Default models are in `app/llm/factory.py`.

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
| `LLM_PROVIDER` | `fake` | `fake`, `openai`, `anthropic` or `gemini` |
| `LLM_MODEL` | provider default | Model name override |
| `*_API_KEY` | – | Key for the chosen provider |
| `LLM_TEMPERATURE` | `0` | `0` = most deterministic code (not used for Anthropic) |
| `AGENT_ENABLE_PLANNING` | `true` | `false` = one step per question |
| `AGENT_MAX_ATTEMPTS` | `3` | Code attempts per step (`1` = no self-correction) |
| `AGENT_MAX_STEPS` | `4` | Max plan steps |
| `AGENT_MEMORY_FULL_TURNS` | `4` | Recent turns shown to the model in full |
| `AGENT_MEMORY_TOKEN_BUDGET` | `3000` | Max estimated tokens of history per prompt |
| `AGENT_MAX_ARTIFACTS` | `8` | Saved results kept per conversation |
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
| `POST` | `/ask` | `{"dataset_id", "question", "conversation_id"?}` → summary + step trace |
| `POST` | `/ask/single` | Phase 1 single-shot baseline → code, result, chart |
| `GET` | `/conversations/{id}` | Questions and answers so far |
| `DELETE` | `/conversations/{id}` | Forget a conversation and its saved results |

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
  services/analyst.py  Phase 1 single-shot pipeline (baseline)
  agent/               Phase 2: loop.py · planner.py · prompts.py · memory.py · artifacts.py
  api/                 FastAPI app factory, dependencies, routes
ui/streamlit_app.py    thin HTTP client UI
data/samples/          sales.csv, student_marks.csv (synthetic, seeded)
scripts/               generate_sample_data.py
tests/                 pytest suite (offline, uses the fake LLM)
docs/                  phase1/phase2-walkthrough.md: file-by-file design notes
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
- [x] **Phase 2**: agent loop: plan, execute, self-correct, summarise; multi-step via saved results; conversation memory; step trace
- [ ] **Phase 3**: hardened sandbox (Docker/E2B, no network), import/AST checks, prompt-injection defences, rate limiting, upload expiry
- [ ] **Phase 4**: benchmark of ~100 questions over 3–5 datasets: accuracy, latency, cost; model and strategy comparisons
- [ ] **Phase 5**: SQL database connections, Langfuse tracing, Docker Compose, cloud deployment, results table

## Tested with
Python 3.13 · FastAPI 0.162 · Pydantic 2.14 · DuckDB 2.0 · pandas 3.1 ·
pyarrow 26 · Plotly 7.1 · Streamlit 1.67 · openai 3.48 · anthropic 2.7 · google-genai 3.0
