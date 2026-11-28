"""UI helper functions: audio text, safe embedding, suggested questions, overview."""

import re
import sys
from pathlib import Path

# The UI folder isn't a package (Streamlit runs ui/streamlit_app.py as a script),
# so import the helper module from its folder.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ui"))

from ui_helpers import (  # noqa: E402
    MAX_SPEECH_CHARS,
    dataset_overview,
    speech_text,
    speech_widget_html,
    suggest_questions,
)


def test_speech_text_reads_naturally() -> None:
    summary = (
        "**Mumbai Indians** won the most matches.\n\n"
        "- **Mumbai Indians**: 144 wins\n"
        "- `Chennai Super Kings`: 138 wins\n"
        "See [the docs](https://example.com)."
    )
    spoken = speech_text(summary, has_chart=True)
    assert spoken == (
        "Mumbai Indians won the most matches. Mumbai Indians: 144 wins. "
        "Chennai Super Kings: 138 wins. See the docs. A chart of the results is shown below."
    )


def test_underscored_names_are_read_as_words() -> None:
    assert speech_text("The _top_ value of total_revenue is 5.") == (
        "The top value of total revenue is 5."
    )


def test_speech_text_skips_code_and_is_bounded() -> None:
    assert "print" not in speech_text("Done.\n```python\nprint(1)\n```")
    assert len(speech_text("word " * 2000)) <= MAX_SPEECH_CHARS + 1


def test_model_text_cannot_break_out_of_the_script_tag() -> None:
    # A summary is model-written. Even hostile text must stay a JS string.
    hostile = 'Revenue rose.</script><script>alert("x")</script> & "quotes"'
    html = speech_widget_html(hostile)
    assert html.count("</script>") == 1  # only our own closing tag
    assert "<script>alert" not in html
    assert re.search(r"\\u003c/script\\u003e", html)


def test_suggestions_use_the_datasets_columns() -> None:
    columns = [
        {"name": "order_id", "dtype": "VARCHAR", "top_values": None},
        {"name": "order_date", "dtype": "DATE", "top_values": None},
        {"name": "region", "dtype": "VARCHAR", "top_values": ["North", "South"]},
        {"name": "customer_id", "dtype": "BIGINT", "top_values": None},  # id: not a measure
        {"name": "units", "dtype": "BIGINT", "top_values": None},
        {"name": "revenue", "dtype": "DOUBLE", "top_values": None},  # preferred measure
    ]
    assert suggest_questions(columns) == [
        "Give me an overview of this dataset.",
        "What is the total revenue for each region?",
        "Which region has the highest average revenue?",
        "Show revenue over time by month as a line chart.",
    ]


def test_suggestions_without_numbers_or_dates() -> None:
    columns = [{"name": "team", "dtype": "VARCHAR", "top_values": ["A", "B"]}]
    assert suggest_questions(columns) == [
        "Give me an overview of this dataset.",
        "How many rows are there for each team? Show a bar chart.",
    ]


def test_dataset_overview() -> None:
    info = {
        "n_rows": 344,
        "n_columns": 3,
        "columns": [
            {"name": "a", "dtype": "DOUBLE", "null_percent": 1.0},
            {"name": "b", "dtype": "VARCHAR", "null_percent": 3.0},
            {"name": "c", "dtype": "BIGINT", "null_percent": None},
        ],
    }
    assert dataset_overview(info) == {
        "rows": 344,
        "columns": 3,
        "numeric": 2,
        "missing_percent": 2.0,
    }
