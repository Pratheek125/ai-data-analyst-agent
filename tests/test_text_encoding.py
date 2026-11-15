"""Every text file is read and written as UTF-8, on every operating system.

Without `encoding=`, Python uses the operating system's default: UTF-8 on
Linux and macOS, but an older code page (e.g. cp1252) on Windows. That bug
made the benchmark's "30°C" question look different on Windows, and could
break uploads whose column names use non-Latin characters. This test scans
the source code so it can't come back.
"""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIRS = ["app", "evals", "scripts", "ui", "tests"]
TEXT_METHODS = {"read_text", "write_text"}


def calls_without_encoding(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    problems = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
        has_encoding = any(k.arg == "encoding" for k in node.keywords)
        if name in TEXT_METHODS and not has_encoding:
            problems.append(f"{path.relative_to(ROOT)}:{node.lineno} {name}()")
        # open() in text mode (binary modes don't use an encoding)
        if name == "open" and not has_encoding:
            mode = node.args[1] if len(node.args) > 1 else None
            mode_kw = next((k.value for k in node.keywords if k.arg == "mode"), None)
            mode = mode or mode_kw
            mode_text = mode.value if isinstance(mode, ast.Constant) else "r"
            if isinstance(mode_text, str) and "b" not in mode_text:
                problems.append(f"{path.relative_to(ROOT)}:{node.lineno} open()")
    return problems


@pytest.mark.parametrize("folder", SOURCE_DIRS)
def test_text_files_always_use_utf8(folder: str) -> None:
    problems = []
    for path in sorted((ROOT / folder).rglob("*.py")):
        problems += calls_without_encoding(path)
    assert problems == [], "add encoding='utf-8' to: " + ", ".join(problems)


def test_benchmark_questions_contain_non_ascii() -> None:
    # Keeps the regression meaningful: at least one question exercises UTF-8.
    text = (ROOT / "evals/questions.yaml").read_text(encoding="utf-8")
    assert "°" in text
