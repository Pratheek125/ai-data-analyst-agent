"""Safety policy: static checks (before running) and runtime restrictions (in the child)."""

import pytest

from app.executor.sandbox import CodeExecutor
from app.security.code_policy import check_code, format_violations


def messages(code: str) -> list[str]:
    return [v.message for v in check_code(code)]


# --- static checks: allowed code ----------------------------------------------


@pytest.mark.parametrize(
    "code",
    [
        "result = df.groupby('region')['revenue'].sum()",
        "import math\nresult = math.sqrt(df['x'].mean())",
        "from collections import Counter\nresult = Counter(df['a'])",
        "import plotly.express as px\nfig = px.bar(df, x='a', y='b')\nfig.show()",
        "result = df.query('revenue > 100 and region == \"North\"')",
        "result = getattr(df, 'sum')()",
        "result = df.to_dict('records')",
        "def f(x):\n    return x * 2\nresult = df['a'].map(f)",
        "result = (",  # syntax errors are reported by the executor, not the policy
    ],
)
def test_normal_analysis_code_is_allowed(code: str) -> None:
    assert check_code(code) == []


# --- static checks: blocked code ----------------------------------------------


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("import os", "import of 'os'"),
        ("import subprocess as sp", "import of 'subprocess'"),
        ("from socket import socket", "import of 'socket'"),
        ("import urllib.request", "import of 'urllib.request'"),
        ("from . import x", "relative imports"),
        ("result = open('/etc/passwd').read()", "use of 'open'"),
        ("eval('1+1')", "use of 'eval'"),
        ("exec('x=1')", "use of 'exec'"),
        ("__import__('os')", "use of '__import__'"),
        ("b = __builtins__", "use of '__builtins__'"),
        ("result = ().__class__.__bases__[0].__subclasses__()", "access to '__class__'"),
        ("result = pd.read_csv('/etc/passwd')", "'.read_csv'"),
        ("df.to_csv('/tmp/out.csv')", "'.to_csv'"),
        ("df.to_pickle('x')", "'.to_pickle'"),
        ("result = np.load('x.npy')", "'.load'"),
        ("fig.write_html('x.html')", "'.write_html'"),
        ("result = getattr(df, '_mgr')", "private attribute '_mgr'"),
        ("name = 'sum'\nresult = getattr(df, name)()", "literal attribute name"),
        ("result = df.query(f'a > {x}')", "plain string literal"),
        ("result = df.query('@pd.io')", "'@' or '__'"),
        ("result = df.eval('a.__class__')", "'@' or '__'"),
    ],
)
def test_dangerous_code_is_blocked(code: str, expected: str) -> None:
    found = messages(code)
    assert any(expected in m for m in found), found


def test_every_violation_is_reported_with_line_numbers() -> None:
    violations = check_code("x = 1\nimport os\nopen('f')")
    assert [v.line for v in violations] == [2, 3]
    text = format_violations(violations)
    assert text.startswith("SafetyPolicyError")
    assert "line 2: import of 'os' is not allowed" in text
    assert "Allowed imports:" in text


# --- executor integration -----------------------------------------------------


def test_executor_rejects_blocked_code_without_running(executor, store, small_dataset) -> None:
    out = executor.run("import os\nresult = 1", store.data_path(small_dataset.dataset_id))
    assert not out.success and out.blocked
    assert "SafetyPolicyError" in out.error
    assert out.duration_ms < 100  # rejected before any process was started


# --- runtime layer: what if code slips past the static checks? ------------------


@pytest.mark.parametrize(
    ("code", "error"),
    [
        ("import os", "ImportError: import of 'os' is not allowed"),
        ("result = open('/etc/passwd').read()", "NameError: name 'open' is not defined"),
        ("result = eval('1')", "NameError: name 'eval' is not defined"),
        ("n = '_' + '_class__'\nresult = getattr(df, n)", "access to '__class__' is not allowed"),
    ],
)
def test_runtime_restrictions_catch_policy_bypasses(
    store, small_dataset, monkeypatch, code: str, error: str
) -> None:
    monkeypatch.setattr("app.executor.sandbox.check_code", lambda code: [])
    out = CodeExecutor().run(code, store.data_path(small_dataset.dataset_id))
    assert not out.success
    assert error in out.error


def test_allowed_imports_still_work_at_runtime(executor, store, small_dataset) -> None:
    code = (
        "import math\nfrom collections import Counter\n"
        "result = math.floor(2.5) + len(Counter('ab'))"
    )
    out = executor.run(code, store.data_path(small_dataset.dataset_id))
    assert out.success, out.error
    assert out.result.value == 4


def test_fig_show_is_a_harmless_no_op(executor, store, small_dataset) -> None:
    code = "fig = px.bar(df, x='city', y='sales')\nfig.show()\nresult = 1"
    out = executor.run(code, store.data_path(small_dataset.dataset_id))
    assert out.success, out.error
    assert out.chart_json is not None


def test_library_internal_imports_are_not_blocked(executor, store, small_dataset) -> None:
    # Regression (found by the eval benchmark): strftime imports `time` internally.
    code = "result = df['month'].iloc[0].strftime('%Y-%m-%d')"
    out = executor.run(code, store.data_path(small_dataset.dataset_id))
    assert out.success, out.error
    assert out.result.value == "2024-01-01"


def test_static_layer_still_rejects_writing_import_time(executor, store, small_dataset) -> None:
    out = executor.run("import time\nresult = 1", store.data_path(small_dataset.dataset_id))
    assert out.blocked
