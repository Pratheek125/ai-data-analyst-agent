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
from dotenv import load_dotenv

load_dotenv()
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
SAMPLES_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"
REQUEST_TIMEOUT = 120  # seconds; LLM call + code execution can take a while

st.set_page_config(page_title="AI Data Analyst", page_icon="📊", layout="wide")


# --------------------------------------------------------------------------- API calls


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
            timeout=REQUEST_TIMEOUT,
        )
    except requests.ConnectionError:
        st.error(f"Cannot reach the API at {BACKEND_URL}. Is it running?")
        return None
    if resp.status_code != 201:
        st.error(f"Upload failed: {api_error_message(resp)}")
        return None
    return resp.json()


def ask_question(dataset_id: str, question: str) -> dict[str, Any]:
    """Returns the AskResponse JSON, or {"http_error": "..."} on failure."""
    try:
        resp = requests.post(
            f"{BACKEND_URL}/ask",
            json={"dataset_id": dataset_id, "question": question},
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        return {"question": question, "http_error": f"Request failed: {exc}"}
    if resp.status_code != 200:
        return {"question": question, "http_error": api_error_message(resp)}
    return resp.json()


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


def render_result(result: dict[str, Any] | None) -> None:
    if not result:
        return
    kind = result["kind"]
    if kind == "table":
        st.dataframe(
            to_display_frame(result["rows"], result["columns"]),
            width="stretch",
            hide_index=True,
        )
        if result["truncated"]:
            st.caption(f"Showing the first {len(result['rows'])} of {result['total_rows']} rows.")
    elif kind == "scalar":
        value = result["value"]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            st.metric("Answer", f"{value:,.4g}" if isinstance(value, float) else f"{value:,}")
        else:
            st.write(value)
    elif kind == "text":
        st.markdown(result["value"])


def render_answer(answer: dict[str, Any]) -> None:
    if "http_error" in answer:
        st.error(answer["http_error"])
        return

    execution = answer["execution"]
    if execution["success"]:
        render_result(execution.get("result"))
        if execution.get("chart_json"):
            st.plotly_chart(pio.from_json(execution["chart_json"]), width="stretch")
    else:
        st.error("The generated code failed to run.")
        st.code(execution.get("error") or "Unknown error", language="text")

    with st.expander("Generated code"):
        st.code(answer["code"], language="python")
        if execution.get("stdout"):
            st.caption("Output printed by the code:")
            st.code(execution["stdout"], language="text")
    usage = answer["usage"]
    st.caption(
        f"{answer['provider']} / {answer['model']} · LLM {answer['llm_latency_ms']:.0f} ms · "
        f"exec {execution['duration_ms']:.0f} ms · total {answer['total_latency_ms']:.0f} ms · "
        f"tokens in/out: {usage['input_tokens']}/{usage['output_tokens']}"
    )


# --------------------------------------------------------------------------- page

st.session_state.setdefault("dataset", None)  # DatasetInfo JSON of the active dataset
st.session_state.setdefault("upload_key", None)  # identifies the file already uploaded
st.session_state.setdefault("history", [])  # list of AskResponse JSON (display only)


def set_dataset(key: str, filename: str, content: bytes) -> None:
    """Upload once per distinct file; reset the Q&A history when the dataset changes."""
    if st.session_state.upload_key == key:
        return
    with st.spinner(f"Uploading and profiling {filename}…"):
        info = upload_dataset(filename, content)
    if info:
        st.session_state.dataset = info
        st.session_state.upload_key = key
        st.session_state.history = []


with st.sidebar:
    st.header("1. Choose data")
    uploaded = st.file_uploader("Upload a CSV", type=["csv"])
    if uploaded is not None:
        set_dataset(f"upload:{uploaded.name}:{uploaded.size}", uploaded.name, uploaded.getvalue())

    samples = sorted(SAMPLES_DIR.glob("*.csv"))
    if samples:
        st.markdown("**…or try a sample dataset**")
        choice = st.selectbox("Sample", [p.name for p in samples], label_visibility="collapsed")
        if st.button("Load sample", width="stretch"):
            path = SAMPLES_DIR / choice
            set_dataset(f"sample:{choice}", choice, path.read_bytes())

    st.divider()
    st.caption(f"API: {BACKEND_URL}")

st.title("📊 AI Data Analyst")
st.write(
    "Upload a CSV and ask questions in plain English. "
    "The AI writes pandas code, runs it, and shows the result."
)

dataset = st.session_state.dataset
if dataset is None:
    st.info("Start by uploading a CSV or loading a sample dataset from the sidebar.")
    st.stop()

st.subheader(f"Dataset: {dataset['filename']}")
st.caption(f"{dataset['n_rows']:,} rows · {dataset['n_columns']} columns")
with st.expander("Preview & column profile", expanded=False):
    st.dataframe(pd.DataFrame(dataset["preview"]), width="stretch", hide_index=True)
    st.dataframe(pd.DataFrame(dataset["columns"]), width="stretch", hide_index=True)

for answer in st.session_state.history:
    with st.chat_message("user"):
        st.write(answer["question"])
    with st.chat_message("assistant"):
        render_answer(answer)

question = st.chat_input("Ask a question, e.g. 'What is total revenue by region?'")
if question:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Thinking and running code…"):
            answer = ask_question(dataset["dataset_id"], question)
        render_answer(answer)
    st.session_state.history.append(answer)
