"""Pure helper functions for the Streamlit UI (no Streamlit imports, so they're
easy to unit-test): text-to-speech for answers, suggested questions, and a
dataset overview.

Audio explanations use the BROWSER's built-in speech engine (the Web Speech
API, `window.speechSynthesis`). Why not a speech API or a Python TTS library?
- free, no API key, works offline (fits the local-model setup);
- the text is spoken on the user's own computer, never sent anywhere;
- nothing to install on the server.
The trade-off: the voice depends on the browser/OS (Edge and Chrome on
Windows have good English voices), and there's no audio file to download.
"""

from __future__ import annotations

import json
import re
from typing import Any

MAX_SPEECH_CHARS = 1500  # long enough for a summary, short enough to listen to

_NUMERIC_TYPES = ("BIGINT", "INTEGER", "DOUBLE", "FLOAT", "DECIMAL", "SMALLINT", "HUGEINT", "REAL")
_DATE_TYPES = ("DATE", "TIMESTAMP")


# ---------------------------------------------------------------------------
# Audio explanation
# ---------------------------------------------------------------------------


def speech_text(summary_markdown: str, has_chart: bool = False) -> str:
    """Turn a Markdown summary into text that sounds natural when read aloud."""
    text = summary_markdown
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)  # code blocks: skip
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)  # [label](url) → label
    text = re.sub(r"[*`#>|]+", "", text)  # bold/italic/code/heading/quote/table marks
    # Underscores: "total_revenue" should be read as "total revenue", and
    # _italic_ markers then simply disappear into spaces.
    text = text.replace("_", " ")
    lines = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-+•]|\d+[.)])\s+", "", line).strip()  # bullet / "1." markers
        if line:
            # End each bullet with a pause, unless it already ends a sentence.
            lines.append(line if line[-1] in ".!?:;" else line + ".")
    spoken = re.sub(r"\s+", " ", " ".join(lines)).strip()
    if has_chart:
        spoken += " A chart of the results is shown below."
    if len(spoken) > MAX_SPEECH_CHARS:
        spoken = spoken[:MAX_SPEECH_CHARS].rsplit(" ", 1)[0] + "…"
    return spoken


def _js_string(text: str) -> str:
    """A JavaScript string literal that is safe inside an HTML <script> tag.

    json.dumps escapes quotes and backslashes; additionally escaping < > &
    means model-written text can never close the <script> tag or inject HTML
    (e.g. a summary containing "</script><script>…").
    """
    return json.dumps(text).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def speech_widget_html(text: str) -> str:
    """A small Listen / Stop control that reads `text` with the browser's voice."""
    return f"""
<div style="display:flex;gap:8px;align-items:center;font-family:sans-serif;font-size:14px">
  <button id="play" style="padding:6px 14px;border-radius:8px;border:1px solid #6366f1;
          background:#6366f1;color:white;cursor:pointer">🔊 Listen</button>
  <button id="stop" style="padding:6px 14px;border-radius:8px;border:1px solid #888;
          background:transparent;color:inherit;cursor:pointer">⏹ Stop</button>
  <label style="color:#888">Speed
    <select id="rate"><option value="0.85">0.85×</option><option value="1" selected>1×</option>
    <option value="1.25">1.25×</option><option value="1.5">1.5×</option></select>
  </label>
  <span id="note" style="color:#888"></span>
</div>
<script>
  const text = {_js_string(text)};
  const synth = window.speechSynthesis;
  const note = document.getElementById("note");
  if (!synth) {{
    note.textContent = "Your browser doesn't support speech.";
  }}
  function englishVoice() {{
    const voices = synth.getVoices();
    return voices.find(v => v.lang === navigator.language) ||
           voices.find(v => v.lang && v.lang.startsWith("en")) || null;
  }}
  document.getElementById("play").onclick = () => {{
    if (!synth) return;
    synth.cancel();  // stop anything already speaking
    const u = new SpeechSynthesisUtterance(text);
    u.rate = parseFloat(document.getElementById("rate").value);
    const voice = englishVoice();
    if (voice) u.voice = voice;
    u.onend = () => {{ note.textContent = ""; }};
    note.textContent = "Speaking…";
    synth.speak(u);
  }};
  document.getElementById("stop").onclick = () => {{
    if (synth) synth.cancel();
    note.textContent = "";
  }};
</script>
"""


# ---------------------------------------------------------------------------
# Suggested questions and dataset overview
# ---------------------------------------------------------------------------


# Column names that usually hold the measure people ask about, best first.
_MEASURE_HINTS = (
    "revenue", "sales", "amount", "profit", "price", "total", "income", "cost",
    "score", "mark", "value", "spend", "salary", "runs", "population",
)  # fmt: skip


def _measure_rank(name: str) -> int:
    lowered = name.lower()
    return next(
        (i for i, hint in enumerate(_MEASURE_HINTS) if hint in lowered), len(_MEASURE_HINTS)
    )


def _is_id_like(name: str) -> bool:
    lowered = name.lower()
    return lowered == "id" or lowered.endswith(("_id", " id")) or lowered.startswith("id_")


def suggest_questions(columns: list[dict[str, Any]], limit: int = 4) -> list[str]:
    """Starter questions built from the dataset's own columns.

    Uses the column profile from the API: a category column (text with a few
    known values), a numeric measure (not an id) and a date column, if any.
    """
    categories = [c["name"] for c in columns if c.get("top_values")]
    measures = sorted(
        (
            c["name"]
            for c in columns
            if str(c.get("dtype", "")).upper().startswith(_NUMERIC_TYPES)
            and not _is_id_like(c["name"])
        ),
        key=_measure_rank,  # stable: otherwise keeps the dataset's column order
    )
    dates = [c["name"] for c in columns if str(c.get("dtype", "")).upper().startswith(_DATE_TYPES)]

    questions = ["Give me an overview of this dataset."]
    if categories and measures:
        questions.append(f"What is the total {measures[0]} for each {categories[0]}?")
        questions.append(f"Which {categories[0]} has the highest average {measures[0]}?")
    elif categories:
        questions.append(f"How many rows are there for each {categories[0]}? Show a bar chart.")
    if dates and measures:
        questions.append(f"Show {measures[0]} over time by month as a line chart.")
    elif dates:
        questions.append(f"How many rows are there per year of {dates[0]}?")
    if len(measures) >= 2:
        questions.append(f"Is {measures[0]} related to {measures[1]}? Show a scatter plot.")
    return questions[:limit]


def dataset_overview(info: dict[str, Any]) -> dict[str, Any]:
    """Headline numbers for the dataset card."""
    columns = info.get("columns", [])
    nulls = [c["null_percent"] for c in columns if c.get("null_percent") is not None]
    return {
        "rows": info.get("n_rows", 0),
        "columns": info.get("n_columns", len(columns)),
        "numeric": sum(str(c.get("dtype", "")).upper().startswith(_NUMERIC_TYPES) for c in columns),
        "missing_percent": round(sum(nulls) / len(nulls), 1) if nulls else 0.0,
    }
