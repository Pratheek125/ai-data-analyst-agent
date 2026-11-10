"""Pull runnable Python code out of an LLM's reply.

LLMs usually answer in Markdown, e.g.

    Here's the code:
    ```python
    result = df["revenue"].sum()
    ```

We ask for a single code block, but models don't always comply exactly, so this
parser is deliberately forgiving:
- Several ```python blocks → joined in order (some models split code up).
- Fenced blocks without a language tag are used if there is no python-tagged one.
- An unterminated fence (reply cut off by max_tokens) → the opening fence is stripped.
- No fences at all → the whole reply is treated as code.
"""

from __future__ import annotations

import re
import textwrap

# ```<lang>\n<body>```   (DOTALL lets `.` match newlines inside the body)
_FENCE_RE = re.compile(r"```[ \t]*([\w+-]*)[^\n]*\n(.*?)```", re.DOTALL)
_PYTHON_TAGS = {"python", "py", "python3"}


class CodeExtractionError(ValueError):
    """The LLM reply contained no usable code."""


def extract_code(text: str) -> str:
    blocks: list[tuple[str, str]] = _FENCE_RE.findall(text)

    if blocks:
        python_bodies = [body for lang, body in blocks if lang.lower() in _PYTHON_TAGS]
        untagged_bodies = [body for lang, body in blocks if not lang]
        bodies = python_bodies or untagged_bodies or [blocks[0][1]]
        code = "\n\n".join(textwrap.dedent(b).strip() for b in bodies)
    else:
        code = text.strip()
        # Handle a reply that opened a fence but never closed it.
        code = re.sub(r"^```[^\n]*\n", "", code)
        code = re.sub(r"\n?```\s*$", "", code)

    code = code.strip()
    if not code:
        raise CodeExtractionError("The model's reply did not contain any code.")
    return code
