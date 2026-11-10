import pytest

from app.executor.code_extractor import CodeExtractionError, extract_code


def test_extracts_python_fenced_block() -> None:
    text = "Here you go:\n```python\nresult = df['a'].sum()\n```\nHope that helps!"
    assert extract_code(text) == "result = df['a'].sum()"


def test_accepts_py_tag_and_untagged_fence() -> None:
    assert extract_code("```py\nresult = 1\n```") == "result = 1"
    assert extract_code("```\nresult = 2\n```") == "result = 2"


def test_joins_multiple_python_blocks_in_order() -> None:
    text = "```python\na = 1\n```\nthen\n```python\nresult = a + 1\n```"
    assert extract_code(text) == "a = 1\n\nresult = a + 1"


def test_prefers_python_block_over_other_languages() -> None:
    text = "```bash\npip install pandas\n```\n```python\nresult = 3\n```"
    assert extract_code(text) == "result = 3"


def test_reply_without_fences_is_treated_as_code() -> None:
    assert extract_code("  result = df.shape[0]  \n") == "result = df.shape[0]"


def test_unterminated_fence_is_stripped() -> None:
    # e.g. the reply was cut off by max_tokens before the closing ```
    assert extract_code("```python\nresult = 5\n") == "result = 5"


@pytest.mark.parametrize("text", ["", "   ", "```python\n\n```"])
def test_empty_reply_raises(text: str) -> None:
    with pytest.raises(CodeExtractionError):
        extract_code(text)
