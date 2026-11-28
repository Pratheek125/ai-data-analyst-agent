# Phase 5 walkthrough: production

Same style as the earlier walkthroughs: **what**, **why**, and **questions an
interviewer might ask**. Deployment steps: [deploy.md](deploy.md).

Phase 5 turns a project that works on a laptop into one that can run for
other people: data that survives restarts, real databases as input,
visibility into what the LLM is doing, one-command deployment, and CI.

---

## Persistent conversations (`app/agent/sql_store.py`)

**What:** `SqlConversationStore`, used when `DATABASE_URL` is set (PostgreSQL in
docker-compose). It has the same methods as the in-memory store, so the agent,
API and cleanup worker didn't change. One table: `id`, `dataset_id` (indexed,
for cleanup), the whole conversation as JSON, timestamps.

**Why JSON in one column?** A conversation is always read and written whole, and
it's small (summaries, final code, previews, never full tables). Normalised
turns/steps tables would add joins and migrations for no benefit. **Why
SQLAlchemy Core, not the ORM?** Four simple queries; Core works the same on
PostgreSQL and SQLite.

**Testing:** the *same* behavioural tests run against the in-memory store,
SQLite and a real PostgreSQL (`TEST_POSTGRES_URL`, a service container in CI).
That's the simplest proof that the implementations are interchangeable.

**Interview Q:** *Why keep the in-memory store?* → Zero setup for local
development and tests; the interface makes the choice a config value.

---

## Database import (`app/data/sql_import.py`)

**What:** `POST /datasets/from-sql` takes a connection URL plus a table name or a
`SELECT`, runs it once on the server, and stores the rows as a normal dataset.
Everything after that (profiling, agent, sandbox, benchmark) is unchanged.

**Why a snapshot, not the agent querying the database?** The sandbox has no
network on purpose. Letting the agent write SQL against a live database would
need a separate, validated SQL tool, and would give the model direct access
to someone's database. A snapshot keeps the existing safety model intact.

**Security, because this endpoint receives arbitrary URLs:**

| Risk | Control |
|---|---|
| SSRF: the URL points at internal services (our Postgres, cloud metadata at 169.254.169.254, …) | resolve the host; refuse private, loopback, link-local and other non-public addresses (all of a name's addresses must be public); connect to the **checked** IP (libpq `hostaddr`) so DNS can't switch to an internal address in between (DNS rebinding); our own database host refused by name |
| Reading server files | SQLite and other backends refused; only PostgreSQL and MySQL/MariaDB |
| Writes | the query runs in a **READ ONLY transaction**, so the database itself refuses writes, including `WITH d AS (DELETE …) SELECT …`, which a "starts with SELECT" check misses (tested) |
| Long or huge queries | statement timeout (MySQL and MariaDB use different settings; detected via `SELECT VERSION()`), connect timeout, row limit with a warning |
| Leaking the password | `SecretStr` request field; never logged or stored; error messages scrubbed (tested with a wrong password) |

Decimal values (NUMERIC) become floats and other database objects become text,
so pandas code works on them.

**Found while testing:** `postgres://` URLs (what Heroku, Render and many hosts
hand out) weren't recognised, and MariaDB rejects MySQL's timeout setting.
Both are fixed and tested against real PostgreSQL 17 and MariaDB 11; MySQL
itself is untested.

**Interview Qs:**
- *What's SSRF and why does it matter here?* → Server-side request forgery: the
  server is tricked into connecting somewhere the attacker can't reach directly
  (internal databases, the cloud metadata service that hands out credentials).
  Any feature that connects to a user-supplied address needs this check.
- *Why check every resolved address?* → A host name can resolve to both a
  public and a private address; checking only one leaves a gap.

---

## Tracing with Langfuse (`app/observability/tracing.py`)

**What:** one **trace** per question (the conversation id is the Langfuse
*session*, so follow-ups group together), a **generation** per LLM call named
by its purpose (plan / code / fix / summary) with token usage, and a **span**
per sandbox run, marked as an error when the code failed or was blocked.

**Why an interface?** Same reason as the LLM layer: the agent depends on a tiny
`Tracer`; with no keys it's a no-op, tests use a recording tracer, and another
backend would be one new class. The real Langfuse client is tested offline by
giving it an in-memory OpenTelemetry exporter.

**Privacy:** prompts contain samples of users' data and go to a third party.
`LANGFUSE_CAPTURE_CONTENT=false` sends only metadata. Error messages are also
replaced, because a traceback can echo a cell value.

**Found while testing:** the "no content leaks" test first passed for the wrong
reason. The SDK reuses one client per public key, so the second test's spans
went elsewhere and the test checked an empty list. It now asserts the spans
arrived *before* asserting what's in them.

**Interview Q:** *What would you look at in Langfuse?* → Questions with many
`fix` generations (where the model struggles), token cost per question,
latency by stage, and policy-blocked spans (possible prompt-injection attempts).

---

## docker-compose stack (`docker-compose.yml`, `docker/`)

**What:** Caddy (the only published service, automatic HTTPS) → Streamlit UI →
FastAPI → PostgreSQL, plus a one-shot service that builds the sandbox image.
The API reaches the host's Docker through the mounted socket and starts one
sandbox container per code run.

**The hard part: "Docker outside of Docker" paths.** When the API container runs
`docker run -v /some/path:/job`, the *host's* Docker interprets `/some/path` on
the *host*, not inside the API container. Two changes make that work:
1. The harness is **copied into each run folder** instead of being mounted from
   the app's code (which exists only inside the API image).
2. Run folders (`EXEC_WORK_DIR`) and uploads live in `DATA_DIR`, which compose
   mounts at the **same path** on the host and in the API container.

**Other details:**
- `EXEC_BACKEND=docker`: the API refuses to start without the sandbox, never
  silently falling back to unisolated execution.
- The UI runs as `nobody`; the API runs as root only because it needs the
  Docker socket (which is root-equivalent; see the deploy notes).
- **Client IPs:** behind Caddy, every request reaches the UI from Caddy and the
  API from the UI, so all users would share one rate-limit budget. Caddy sets
  `X-Forwarded-For`, the UI forwards it, and the API trusts it only because it
  isn't reachable from outside.
- Both Dockerfiles accept an optional CA certificate as a BuildKit secret, for
  builds behind TLS-intercepting proxies (common on corporate and university
  networks).

**Verified end to end** in a real compose stack: browser → Caddy → UI → API →
PostgreSQL, with sandbox containers started through the host Docker (watched
with `docker events`), follow-up questions continuing the same conversation,
and no orphaned containers or run folders.

**A debugging story from that test:** follow-ups appeared to lose their memory,
but only in the compose stack. Isolating one component at a time (UI image vs
local UI, compose API vs local API, Docker vs subprocess sandbox) showed it
appeared whenever the sandbox was slower, and the actual cause was the *test
script*: its "wait for the answer" condition counted expanders, and a new
sidebar expander made it fire early. The investigation also produced a real
fix (the UI saves each answer before drawing it) and a documented limitation
(below).

**Interview Qs:**
- *Why not Kubernetes?* → One VM, a handful of services, one user group:
  compose is the right size. The images would run unchanged on Kubernetes if
  it ever needed to scale, but the sandbox would then need a different
  launcher (e.g. a Job per run, or a hosted sandbox).
- *Why Caddy?* → Automatic HTTPS certificates and renewal with three lines of
  config, and sensible proxy-header handling.

---

## CI (`.github/workflows/ci.yml`)

Every push runs: ruff, the full test suite on **Python 3.11 and 3.13** with the
**Docker sandbox image built** and **real PostgreSQL and MariaDB** as service
containers, the benchmark freshness check, an **oracle run that must score
100%** (`--fail-under 1.0`), a compose config check and an app image build.
The suite was also run on Python 3.11 here: all 301 tests passed, none skipped.

---

## UI refresh and audio explanations (`ui/streamlit_app.py`, `ui/ui_helpers.py`)

**What:** status badges (which model answers, whether code is sandboxed,
data retention), a dataset card (rows, columns, numeric columns, missing %),
**suggested questions generated from the dataset's own columns** (a category
column, a meaningful measure such as revenue or score, a date column), answers
in Chart / Result / Trace tabs with a CSV download, and a **🔊 Listen** button.

**Audio design:** the browser's Web Speech API reads the summary. It's free,
needs no key, works offline with a local model, and the text never leaves the
user's computer. Markdown is turned into natural speech first (bullets become
sentences, `total_revenue` is read as "total revenue", code is skipped).

**Security detail:** the spoken text is model-written and is embedded in a small
HTML/JavaScript widget, so it is JSON-encoded with `<`, `>` and `&` escaped. A
summary containing `</script><script>…` stays a harmless string (tested).

**Testing:** helpers are pure functions with unit tests; the page was driven in
a real browser with the speech engine replaced by a recorder, to check the
exact text that would be spoken.

## Known limitations (say them before an interviewer does)

- **No authentication**; dataset and conversation ids are unguessable random
  values, not access control. Caddy `basic_auth` is a quick fix for private use.
- **Streamlit cancels a run when a new message arrives**: if you send a second
  question while the first is still being answered, the first answer isn't
  shown (the server still finishes it). A React front end would fix this.
- **Rate limits are in-memory, per process**: fine for one API instance; several
  would need Redis.
- **Docker socket access** makes the API container root-equivalent on the host.
- **Real-model accuracy** depends on running the Phase 4 benchmark with your key.
