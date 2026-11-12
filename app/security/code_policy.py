"""Static safety checks on generated code, run BEFORE the code executes.

The generated code only ever needs to compute things with pandas/numpy and
draw Plotly charts. So instead of trying to spot every dangerous thing, the
policy is mostly an ALLOWLIST: a small set of importable modules, no
file/network/process access, no dynamic code execution, no reaching into
Python internals via __dunder__ attributes.

How it works: we parse the code into an abstract syntax tree (AST) with
Python's own `ast` module and walk every node. Parsing never runs the code,
so checking hostile code is safe.

This is ONE layer of defence, not the boundary. Static checks on Python can
be bypassed by clever enough code, which is why the harness also restricts
builtins at runtime and the Docker sandbox removes the network and the
filesystem. Each layer catches what the others miss.

A violation is reported to the agent like any other error ("the code was not
run because ..."), so the model rewrites the code without the forbidden part.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass

# Modules generated code may import. Everything an analysis needs is already
# preloaded (pd, np, px, go), so imports are rare; these are the harmless extras.
ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        "pandas",
        "numpy",
        "plotly",
        "math",
        "statistics",
        "datetime",
        "calendar",
        "re",
        "collections",
        "itertools",
        "functools",
        "operator",
        "decimal",
        "fractions",
        "string",
        "textwrap",
        "json",
        "random",
    }
)

# Runtime backstop (used by the harness, not by the static check above).
#
# Why a DENYlist at runtime when the static check uses an ALLOWlist? Python
# resolves `__import__` from the builtins of the code that is *currently
# running*, and that includes imports done lazily inside C libraries while
# the generated code is on the stack. E.g. `Timestamp.strftime()` imports the
# harmless `time` module internally. An allowlist at runtime breaks such
# legitimate library calls (the evaluation benchmark caught exactly this), so
# the runtime layer only refuses modules that give file, network, process or
# interpreter access. Code the model *writes* still faces the strict allowlist.
DENIED_RUNTIME_MODULES: frozenset[str] = frozenset(
    {
        "os", "posix", "nt", "sys", "subprocess", "socket", "ssl", "select", "selectors",
        "shutil", "pathlib", "io", "_io", "glob", "tempfile", "fileinput", "builtins",
        "importlib", "ctypes", "_ctypes", "cffi", "multiprocessing", "threading", "_thread",
        "signal", "resource", "fcntl", "pty", "tty", "pickle", "_pickle", "marshal", "shelve",
        "dbm", "sqlite3", "duckdb", "urllib", "urllib3", "http", "httpx", "requests",
        "ftplib", "smtplib", "poplib", "imaplib", "telnetlib", "xmlrpc", "asyncio",
        "webbrowser", "code", "codeop", "runpy", "gc", "inspect",
    }
)  # fmt: skip

# Built-in functions that run code, touch files, or expose interpreter state.
BLOCKED_CALLS: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "input",
        "breakpoint",
        "exit",
        "quit",
        "help",
        "globals",
        "locals",
        "vars",
        "setattr",
        "delattr",
        "memoryview",
    }
)

# Methods/attributes that read or write files, open windows or servers.
# Checked by name on ANY object (we can't know types statically), so the list
# only contains names with no harmless common use in an analysis.
BLOCKED_ATTRIBUTES: frozenset[str] = frozenset(
    {
        # pandas writers (readers are caught by the "read_" prefix below)
        "to_csv",
        "to_parquet",
        "to_pickle",
        "to_excel",
        "to_sql",
        "to_hdf",
        "to_feather",
        "to_stata",
        "to_orc",
        "to_clipboard",
        "to_json",
        "to_xml",
        "ExcelWriter",
        "HDFStore",
        # numpy file I/O
        "load",
        "save",
        "savez",
        "savez_compressed",
        "fromfile",
        "tofile",
        "memmap",
        "loadtxt",
        "savetxt",
        "genfromtxt",
        "fromregex",
        "DataSource",
        "ctypeslib",
        # plotly output to files (fig.show() is allowed: the harness makes it a no-op)
        "write_html",
        "write_image",
        "write_json",
        # process execution, in case a module object leaks in somehow
        "system",
        "popen",
    }
)
BLOCKED_ATTRIBUTE_PREFIXES: tuple[str, ...] = ("read_",)  # pd.read_csv, read_parquet, ...

# pandas .query()/.eval() evaluate a string as an expression. "@name" pulls in
# Python variables and the python engine allows attribute access, so we only
# accept plain string literals without "@" or "__".
STRING_EVAL_METHODS: frozenset[str] = frozenset({"query", "eval"})


@dataclass(frozen=True)
class Violation:
    line: int
    message: str


def _is_dunder(name: str) -> bool:
    return name.startswith("__")


class _PolicyVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.violations: list[Violation] = []

    def _flag(self, node: ast.AST, message: str) -> None:
        self.violations.append(Violation(getattr(node, "lineno", 0), message))

    # --- imports ---------------------------------------------------------
    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._check_module(node, alias.name)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:  # relative import: "from . import x"
            self._flag(node, "relative imports are not allowed")
        else:
            self._check_module(node, node.module or "")
        self.generic_visit(node)

    def _check_module(self, node: ast.AST, module: str) -> None:
        top_level = module.split(".")[0]
        if top_level not in ALLOWED_IMPORTS:
            self._flag(node, f"import of '{module}' is not allowed")

    # --- names and attributes ---------------------------------------------
    def visit_Name(self, node: ast.Name) -> None:
        if _is_dunder(node.id):
            self._flag(node, f"use of '{node.id}' is not allowed")
        elif node.id in BLOCKED_CALLS:
            self._flag(node, f"use of '{node.id}' is not allowed")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        attr = node.attr
        if _is_dunder(attr):
            # e.g. ().__class__.__bases__[0].__subclasses__(): the classic
            # route from any object to dangerous classes.
            self._flag(node, f"access to '{attr}' is not allowed")
        elif attr in BLOCKED_ATTRIBUTES or attr.startswith(BLOCKED_ATTRIBUTE_PREFIXES):
            self._flag(node, f"'.{attr}' (file, network or display I/O) is not allowed")
        self.generic_visit(node)

    # --- calls ---------------------------------------------------------------
    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Name) and func.id in ("getattr", "hasattr"):
            self._check_getattr(node)
        if isinstance(func, ast.Attribute) and func.attr in STRING_EVAL_METHODS:
            self._check_string_eval(node, func.attr)
        self.generic_visit(node)

    def _check_getattr(self, node: ast.Call) -> None:
        if len(node.args) >= 2:
            name = node.args[1]
            if not (isinstance(name, ast.Constant) and isinstance(name.value, str)):
                self._flag(node, "getattr() needs a literal attribute name")
            elif name.value.startswith("_"):
                self._flag(node, f"getattr() of private attribute '{name.value}' is not allowed")

    def _check_string_eval(self, node: ast.Call, method: str) -> None:
        expr = node.args[0] if node.args else None
        if not (isinstance(expr, ast.Constant) and isinstance(expr.value, str)):
            self._flag(
                node,
                f"'.{method}()' needs a plain string literal; use boolean indexing "
                "like df[df['col'] == value] instead",
            )
        elif "@" in expr.value or "__" in expr.value:
            self._flag(node, f"'.{method}()' expressions may not contain '@' or '__'")


def check_code(code: str) -> list[Violation]:
    """Return all policy violations (empty list = allowed).

    Code that doesn't parse returns no violations: it can't run either, and
    the executor reports the SyntaxError with a proper message.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    visitor = _PolicyVisitor()
    visitor.visit(tree)
    return visitor.violations


def format_violations(violations: list[Violation]) -> str:
    """Error text shown in the trace and fed back to the LLM."""
    lines = ["SafetyPolicyError: the code was not run because it breaks the safety policy:"]
    lines += [f"- line {v.line}: {v.message}" for v in violations]
    lines.append(
        "Only compute with the preloaded df, pd, np, px, go (and r1, r2, ...). No file, "
        "network or system access, no eval/exec, no __dunder__ attributes. "
        f"Allowed imports: {', '.join(sorted(ALLOWED_IMPORTS))}."
    )
    return "\n".join(lines)
