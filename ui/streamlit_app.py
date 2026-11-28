"""Streamlit front end: a thin client for the FastAPI backend.

Design rule: this file NEVER imports from `app.*`. It only talks to the API
over HTTP, exactly like a React front end would later. That keeps the UI
replaceable and forces the API to be complete.

Run with:  streamlit run ui/streamlit_app.py
(the API must be running; set BACKEND_URL if it isn't on localhost:8000)

Streamlit re-runs this whole script top to bottom on every interaction, so
anything that must survive between runs lives in `st.session_state`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.io as pio
import requests
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

# Streamlit puts this script's folder on sys.path, so the helper module next to
# it can be imported directly (it has no Streamlit code, so it's unit-tested).
from ui_helpers import dataset_overview, speech_text, speech_widget_html, suggest_questions

load_dotenv()
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
SAMPLES_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"
# Behind our own reverse proxy (Caddy in docker-compose), take the user's IP
# from X-Forwarded-For; otherwise from the direct connection. Never trust the
# header without a proxy you control: users could forge it.
TRUST_PROXY_HEADERS = os.getenv("UI_TRUST_PROXY_HEADERS", "false").lower() == "true"
REQUEST_TIMEOUT = 300  # seconds; the agent may make up to ~14 LLM calls + code runs

st.set_page_config(page_title="AI Data Analyst", page_icon="📊", layout="wide")

# Small visual polish: tighter top spacing and rounded cards for metrics.
st.markdown(
    """
    <style>
      .block-container { padding-top: 2rem; max-width: 1200px; }
      [data-testid="stMetric"] {
        border: 1px solid rgba(128,128,128,0.25); border-radius: 12px; padding: 10px 14px;
      }
      [data-testid="stChatMessage"] { border-radius: 14px; }
    </style>
    """,
    unsafe_allow_html=True,  # our own fixed CSS only; never model or user text
)


# --------------------------------------------------------------------------- API calls


def client_headers() -> dict[str, str]:
    """Tell the API who the real user is, so rate limits apply per user.

    Every request to the API comes from this Streamlit server, so without this
    all users would share one rate-limit budget. The API trusts the header only
    when TRUST_PROXY_HEADERS=true, which docker-compose sets because the API is
    reachable only from inside the compose network.
    """
    ip = None
    try:
        if TRUST_PROXY_HEADERS:
            forwarded = st.context.headers.get("X-Forwarded-For", "")
            ip = forwarded.split(",")[0].strip() or None
        ip = ip or st.context.ip_address
    except Exception:  # outside a browser session (e.g. tests)
        pass
    return {"X-Forwarded-For": ip} if ip else {}


def api_error_message(resp: requests.Response) -> str:
    try:
        return str(resp.json().get("detail", resp.text))
    except ValueError:
        return resp.text


def upload_dataset(filename: str, content: bytes) -> dict[str, Any] | None:
    try:
        resp = requests.post(
            f"{BACKEND_URL}/datasets",
            files={"file": (filename, content, "text/csv")},
            headers=client_headers(),
            timeout=REQUEST_TIMEOUT,
        )
    except requests.ConnectionError:
        st.error(f"Cannot reach the API at {BACKEND_URL}. Is it running?")
        return None
    if resp.status_code != 201:
        st.error(f"Upload failed: {api_error_message(resp)}")
        return None
    return resp.json()


def import_from_database(
    connection_url: str, table: str, query: str, name: str
) -> dict[str, Any] | None:
    payload = {
        "connection_url": connection_url,
        "table": table or None,
        "query": query or None,
        "name": name or None,
    }
    try:
        resp = requests.post(
            f"{BACKEND_URL}/datasets/from-sql",
            json=payload,
            headers=client_headers(),
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        st.error(f"Import failed: {exc}")
        return None
    if resp.status_code != 201:
        st.error(f"Import failed: {api_error_message(resp)}")
        return None
    return resp.json()


def ask_question(dataset_id: str, question: str, conversation_id: str | None) -> dict[str, Any]:
    """Returns the AgentResponse JSON, or {"http_error": "..."} on failure."""
    payload = {"dataset_id": dataset_id, "question": question, "conversation_id": conversation_id}
    try:
        resp = requests.post(
            f"{BACKEND_URL}/ask", json=payload, headers=client_headers(), timeout=REQUEST_TIMEOUT
        )
    except requests.RequestException as exc:
        return {"question": question, "http_error": f"Request failed: {exc}"}
    if resp.status_code != 200:
        return {"question": question, "http_error": api_error_message(resp)}
    return resp.json()


def delete_dataset(dataset_id: str) -> bool:
    try:
        resp = requests.delete(f"{BACKEND_URL}/datasets/{dataset_id}", timeout=30)
    except requests.RequestException:
        return False
    return resp.status_code in (204, 404)  # 404: already gone (e.g. expired)


@st.cache_data(ttl=300)
def server_info() -> dict[str, Any]:
    try:
        return requests.get(f"{BACKEND_URL}/health", timeout=5).json()
    except (requests.RequestException, ValueError):
        return {}


def forget_conversation(conversation_id: str | None) -> None:
    if conversation_id:
        try:
            requests.delete(f"{BACKEND_URL}/conversations/{conversation_id}", timeout=10)
        except requests.RequestException:
            pass  # best effort: the server forgets on restart anyway


# --------------------------------------------------------------------------- rendering


def to_display_frame(rows: list[list[Any]], columns: list[str]) -> pd.DataFrame:
    """Build a DataFrame Streamlit can render.

    Streamlit converts tables to Apache Arrow, which needs one type per column.
    Results like `df.describe(include="all").T` mix numbers and strings in a
    column, so such columns are converted to strings (keeping None as empty).
    """
    df = pd.DataFrame(rows, columns=columns)
    for col in [c for c in df.columns if df[c].dtype == "object"]:
        df[col] = df[col].map(lambda v: None if v is None else str(v))
    return df


def render_result(result: dict[str, Any] | None, key: str | None = None) -> None:
    """Show a result; with `key`, tables also get a CSV download button."""
    if not result:
        return
    kind = result["kind"]
    if kind == "table":
        frame = to_display_frame(result["rows"], result["columns"])
        st.dataframe(frame, width="stretch", hide_index=True)
        if result["truncated"]:
            st.caption(f"Showing the first {len(result['rows'])} of {result['total_rows']} rows.")
        if key:
            st.download_button(
                "⬇️ Download as CSV",
                frame.to_csv(index=False).encode("utf-8"),
                file_name="result.csv",
                mime="text/csv",
                key=f"{key}-csv",
            )
    elif kind == "scalar":
        value = result["value"]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            st.metric("Answer", f"{value:,.4g}" if isinstance(value, float) else f"{value:,}")
        else:
            st.write(value)
    elif kind == "text":
        st.markdown(result["value"])


def chosen_execution(step: dict[str, Any]) -> dict[str, Any] | None:
    if step["chosen_attempt"] is None:
        return None
    return step["attempts"][step["chosen_attempt"] - 1]["execution"]


def render_attempt(attempt: dict[str, Any], key: str) -> None:
    execution = attempt["execution"]
    st.code(attempt["code"], language="python")
    if not execution["success"]:
        st.error("Error")
        st.code(execution.get("error") or "Unknown error", language="text")
    else:
        render_result(execution.get("result"))
        if execution.get("chart_json"):
            st.plotly_chart(pio.from_json(execution["chart_json"]), width="stretch", key=key)
    if execution.get("stdout"):
        st.caption("Printed output / notes:")
        st.code(execution["stdout"], language="text")
    if attempt.get("feedback"):
        st.caption("Feedback sent to the model for the next attempt:")
        st.code(attempt["feedback"], language="text")


def render_trace(answer: dict[str, Any], key: str) -> None:
    """The step-by-step trace: plan, then every attempt of every step."""
    source = {
        "llm": "planned by the model",
        "fallback": "the model's plan was unusable, so the question ran as one step",
        "disabled": "planning is turned off",
    }[answer["plan_source"]]
    st.markdown(f"**Plan** ({source}):")
    st.markdown("\n".join(f"{i}. {p['goal']}" for i, p in enumerate(answer["plan"], start=1)))

    for step in answer["steps"]:
        icon = "✅" if step["status"] == "succeeded" else "❌"
        n = len(step["attempts"])
        detail = (
            f"attempt {step['chosen_attempt']} of {n} used"
            if step["chosen_attempt"]
            else (f"failed after {n} attempt(s)")
        )
        if step["artifact"]:
            detail += f", saved as `{step['artifact']}`"
        st.markdown(f"---\n{icon} **Step {step['index']}: {step['goal']}**  \n_{detail}_")

        labels = []
        for a in step["attempts"]:
            mark = {"error": "❌", "soft": "⚠️"}.get(a["problem"] or "", "✅")
            labels.append(f"Attempt {a['number']} {mark}")
        for tab, attempt in zip(st.tabs(labels), step["attempts"], strict=True):
            with tab:
                render_attempt(attempt, key=f"{key}-s{step['index']}-a{attempt['number']}")


def render_answer(answer: dict[str, Any], key: str) -> None:
    if "http_error" in answer:
        st.error(answer["http_error"])
        return

    done = [s for s in answer["steps"] if s["status"] == "succeeded"]
    charts = [
        (s["index"], chosen_execution(s).get("chart_json"))  # type: ignore[union-attr]
        for s in done
        if chosen_execution(s).get("chart_json")  # type: ignore[union-attr]
    ]

    st.markdown(answer["summary"])
    if answer.get("summary_warning"):
        st.warning(f"⚠️ {answer['summary_warning']}")
    # Audio explanation, read by the browser's own voice (see ui_helpers.py).
    components.html(speech_widget_html(speech_text(answer["summary"], bool(charts))), height=48)

    labels = (["📊 Chart"] if charts else []) + ["📋 Result", "🔍 How I got this answer"]
    tabs = st.tabs(labels)
    position = 0
    if charts:
        with tabs[position]:
            for index, chart in charts:
                st.plotly_chart(pio.from_json(chart), width="stretch", key=f"{key}-chart-{index}")
        position += 1
    with tabs[position]:
        if done:
            render_result(chosen_execution(done[-1]).get("result"), key=key)  # type: ignore[union-attr]
        else:
            st.info("No result: the code didn't run successfully. See how it was attempted.")
    with tabs[position + 1]:
        render_trace(answer, key)

    usage = answer["usage"]
    attempts = sum(len(s["attempts"]) for s in answer["steps"])
    st.caption(
        f"{answer['provider']} / {answer['model']} · {len(answer['steps'])} step(s), "
        f"{attempts} code attempt(s), {answer['llm_calls']} LLM calls · "
        f"LLM {answer['llm_latency_ms'] / 1000:.1f} s · total "
        f"{answer['total_latency_ms'] / 1000:.1f} s · tokens in/out: "
        f"{usage['input_tokens']}/{usage['output_tokens']}"
    )


def render_status_badges(info: dict[str, Any]) -> None:
    """Which model answers, whether code is isolated, and data retention."""
    if not info:
        st.badge("API not reachable", icon="⚠️", color="red")
        return
    provider, model = info.get("llm_provider", "?"), info.get("llm_model", "?")
    cols = st.columns([3, 2, 2, 3])
    with cols[0]:
        if provider == "fake":
            st.badge("Demo mode (no AI model)", icon="🧪", color="orange")
        else:
            st.badge(f"{provider} · {model}", icon="🧠", color="violet")
    with cols[1]:
        if info.get("sandbox") == "docker":
            st.badge("Docker sandbox", icon="🔒", color="green")
        else:
            st.badge("Not isolated", icon="⚠️", color="orange")
    with cols[2]:
        ttl = info.get("upload_ttl_hours")
        if ttl:
            st.badge(f"Auto-delete {ttl:g} h", icon="🗑️", color="gray")


# --------------------------------------------------------------------------- page

st.session_state.setdefault("dataset", None)  # DatasetInfo JSON of the active dataset
st.session_state.setdefault("upload_key", None)  # identifies the file already uploaded
# Changing the uploader widget's key empties it. Needed after "Delete my data",
# otherwise the still-selected file would be uploaded again on the next rerun.
st.session_state.setdefault("uploader_nonce", 0)
st.session_state.setdefault("history", [])  # list of AgentResponse JSON, for display
# The server remembers the conversation; the UI only keeps its id.
st.session_state.setdefault("conversation_id", None)
# A suggested question that was clicked, waiting to be asked on this run.
st.session_state.setdefault("pending_question", None)


def reset_conversation() -> None:
    forget_conversation(st.session_state.conversation_id)
    st.session_state.conversation_id = None
    st.session_state.history = []


def activate_dataset(info: dict[str, Any], key: str) -> None:
    reset_conversation()  # memory is tied to a dataset
    st.session_state.dataset = info
    st.session_state.upload_key = key


def set_dataset(key: str, filename: str, content: bytes) -> None:
    """Upload once per distinct file; reset the Q&A history when the dataset changes."""
    if st.session_state.upload_key == key:
        return
    with st.spinner(f"Uploading and profiling {filename}…"):
        info = upload_dataset(filename, content)
    if info:
        activate_dataset(info, key)


def ask_suggested(question: str) -> None:
    st.session_state.pending_question = question


with st.sidebar:
    st.header("📁 Your data")
    uploaded = st.file_uploader(
        "Upload a CSV", type=["csv"], key=f"uploader-{st.session_state.uploader_nonce}"
    )
    if uploaded is not None:
        set_dataset(f"upload:{uploaded.name}:{uploaded.size}", uploaded.name, uploaded.getvalue())

    samples = sorted(SAMPLES_DIR.glob("*.csv"))
    if samples:
        st.markdown("**…or try a sample dataset**")
        choice = st.selectbox("Sample", [p.name for p in samples], label_visibility="collapsed")
        if st.button("Load sample", width="stretch"):
            path = SAMPLES_DIR / choice
            set_dataset(f"sample:{choice}", choice, path.read_bytes())

    with st.expander("…or import from a database"):
        # A form: nothing is sent until the button is pressed (no request per keystroke).
        with st.form("sql-import", border=False):
            url = st.text_input(
                "Connection URL",
                type="password",  # hides the password while typing
                placeholder="postgresql://user:password@host:5432/dbname",
                help="PostgreSQL or MySQL/MariaDB. Used once, read-only; never stored.",
            )
            source = st.radio("Import", ["Table", "SQL query"], horizontal=True)
            table = st.text_input("Table name", placeholder="public.orders")
            query = st.text_area("SELECT query", placeholder="SELECT * FROM orders WHERE ...")
            name = st.text_input("Dataset name (optional)")
            if st.form_submit_button("Import", width="stretch"):
                with st.spinner("Running the query…"):
                    info = import_from_database(
                        url,
                        table if source == "Table" else "",
                        query if source == "SQL query" else "",
                        name,
                    )
                if info:
                    activate_dataset(info, f"sql:{info['dataset_id']}")

    st.header("⚙️ Session")
    if st.button("🧹 New conversation", width="stretch", help="Forget earlier questions"):
        reset_conversation()
    active = st.session_state.dataset
    if active and st.button(
        "🗑️ Delete my data", width="stretch", help="Delete this upload from the server now"
    ):
        if delete_dataset(active["dataset_id"]):
            st.session_state.dataset = None
            st.session_state.upload_key = None
            st.session_state.uploader_nonce += 1
            st.session_state.conversation_id = None
            st.session_state.history = []
            st.rerun()
        else:
            st.error("Could not delete the data. Is the API running?")
    st.caption(f"API: {BACKEND_URL}")

st.title("📊 AI Data Analyst")
render_status_badges(server_info())

dataset = st.session_state.dataset
if dataset is None:
    st.markdown(
        "#### Ask questions about your data in plain English\n"
        "The AI plans the analysis, **writes and runs Python code** in a secure sandbox, "
        "fixes its own errors, and explains the result, with charts, a full trace, "
        "and an audio explanation."
    )
    features = st.columns(3)
    features[0].markdown("**🧠 Plans & self-corrects**  \nMulti-step analysis, retries on errors.")
    features[1].markdown("**🔍 Fully transparent**  \nSee every step and line of code it ran.")
    features[2].markdown("**🔒 Safe by design**  \nCode runs isolated; numbers are verified.")
    st.markdown("##### Start here")
    start = st.columns(2)
    sales = SAMPLES_DIR / "sales.csv"
    marks = SAMPLES_DIR / "student_marks.csv"
    if sales.exists() and start[0].button("🚀 Try it with sample sales data", type="primary"):
        set_dataset("sample:sales.csv", sales.name, sales.read_bytes())
        st.rerun()  # show the dataset and the question box straight away
    if marks.exists() and start[1].button("🎓 Try it with student marks"):
        set_dataset("sample:student_marks.csv", marks.name, marks.read_bytes())
        st.rerun()
    st.caption("…or upload your own CSV / import from a database in the sidebar.")
    st.stop()

# Dataset card
st.subheader(f"🗂️ {dataset['filename']}")
overview = dataset_overview(dataset)
metrics = st.columns(4)
metrics[0].metric("Rows", f"{overview['rows']:,}")
metrics[1].metric("Columns", overview["columns"])
metrics[2].metric("Numeric columns", overview["numeric"])
metrics[3].metric("Missing values", f"{overview['missing_percent']}%")
for warning in dataset.get("warnings", []):
    st.warning(f"⚠️ {warning}")
with st.expander("Preview & column profile", expanded=False):
    preview_tab, columns_tab = st.tabs(["First rows", "Column profile"])
    with preview_tab:
        st.dataframe(pd.DataFrame(dataset["preview"]), width="stretch", hide_index=True)
    with columns_tab:
        st.dataframe(pd.DataFrame(dataset["columns"]), width="stretch", hide_index=True)

for turn, answer in enumerate(st.session_state.history):
    with st.chat_message("user"):
        st.write(answer["question"])
    with st.chat_message("assistant"):
        render_answer(answer, key=f"t{turn}")

# Suggested questions, built from this dataset's own columns (until the first question).
if not st.session_state.history and not st.session_state.pending_question:
    st.markdown("##### 💡 Try asking")
    suggestions = suggest_questions(dataset["columns"])
    for row_start in range(0, len(suggestions), 2):  # two per row, so the text fits
        row = suggestions[row_start : row_start + 2]
        for column, suggestion in zip(st.columns(2), row, strict=False):
            column.button(
                suggestion,
                key=f"suggest-{suggestion}",
                on_click=ask_suggested,
                args=(suggestion,),
                width="stretch",
            )

typed = st.chat_input("Ask a question, e.g. 'Compare revenue by region, then drill into the worst'")
question = typed or st.session_state.pending_question
st.session_state.pending_question = None
if question:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Planning, running code and checking results…"):
            answer = ask_question(dataset["dataset_id"], question, st.session_state.conversation_id)
        # Save BEFORE drawing. If the user sends the next message while this run is
        # still drawing (charts, the trace), Streamlit stops this run, and anything
        # after that point never executes; follow-ups would lose the conversation.
        # (A message sent while the API call itself is still running cancels this
        # run entirely: a Streamlit limitation, see docs/phase5-walkthrough.md.)
        turn = len(st.session_state.history)
        if "conversation_id" in answer:
            st.session_state.conversation_id = answer["conversation_id"]
        st.session_state.history.append(answer)
        render_answer(answer, key=f"t{turn}")
