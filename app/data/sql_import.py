"""Import a snapshot of a SQL database query as a dataset.

The sandbox has no network on purpose, so generated code can never talk to a
database. Instead the *server* runs one read-only query, saves the rows as a
normal dataset (Parquet), and from then on everything works exactly like a CSV
upload: profiling, agent, sandbox, evaluation.

Security controls (this endpoint receives arbitrary connection URLs):
1. Only PostgreSQL and MySQL/MariaDB. SQLite is refused: a `sqlite:///path`
   URL would read files on the server.
2. SSRF protection: the host is resolved and every address must be public.
   Private, loopback, link-local (e.g. the cloud metadata service at
   169.254.169.254) and other special ranges are refused unless
   SQL_IMPORT_ALLOW_PRIVATE_HOSTS=true (for importing from a database on your
   own machine during development). We then connect to the CHECKED address,
   so DNS can't return a different, internal one a moment later (DNS rebinding).
3. Read-only: the query runs in a READ ONLY transaction, so the database itself
   refuses writes, including tricks like `WITH d AS (DELETE ...) SELECT ...`
   that a "starts with SELECT" check alone would miss. That check is still
   done, for a clear error message.
4. Limits: a statement timeout, a connect timeout and a maximum row count.
5. Secrets: the URL (with its password) is never logged, stored or returned;
   error messages are scrubbed of it.
"""

from __future__ import annotations

import decimal
import ipaddress
import re
import socket
from dataclasses import dataclass
from typing import Any

import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import ArgumentError, SQLAlchemyError
from sqlalchemy.pool import NullPool

# backend name (from the URL scheme) → the driver we install and use
DRIVERS = {"postgresql": "psycopg", "mysql": "pymysql", "mariadb": "pymysql"}
DEFAULT_PORTS = {"postgresql": 5432, "mysql": 3306, "mariadb": 3306}
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]*(\.[A-Za-z_][A-Za-z0-9_$]*)?$")


class SqlImportError(ValueError):
    """Anything wrong with the URL, the query, or the database's answer.
    Messages are safe to show to the user (no password)."""


@dataclass(frozen=True)
class CheckedTarget:
    url: URL  # with our driver
    backend: str
    address: str  # the resolved IP we will actually connect to


def check_url(raw_url: str, allow_private_hosts: bool, blocked_hosts: set[str]) -> CheckedTarget:
    try:
        url = make_url(raw_url.strip())
    except (ArgumentError, ValueError) as exc:
        raise SqlImportError(
            "Not a valid database URL. Example: postgresql://user:password@host:5432/dbname"
        ) from exc

    backend = url.get_backend_name()
    backend = {"postgres": "postgresql"}.get(backend, backend)  # Heroku/Render-style URLs
    if backend not in DRIVERS:
        raise SqlImportError(
            f"Unsupported database '{backend}'. Supported: PostgreSQL, MySQL, MariaDB."
        )
    if not url.host:
        raise SqlImportError("The URL must include a host name.")
    if url.host.lower() in blocked_hosts:
        raise SqlImportError("Importing from this application's own database is not allowed.")

    address = _resolve(url.host, url.port or DEFAULT_PORTS[backend])
    if not allow_private_hosts and not is_public(address):
        raise SqlImportError(
            f"The host '{url.host}' resolves to a private or internal address, which "
            "is blocked for security. (For a database on your own machine during "
            "development, set SQL_IMPORT_ALLOW_PRIVATE_HOSTS=true.)"
        )
    return CheckedTarget(
        url=url.set(drivername=f"{backend}+{DRIVERS[backend]}"), backend=backend, address=address
    )


def is_public(address: str) -> bool:
    """True for globally routable addresses (not private, loopback, link-local, ...)."""
    ip = ipaddress.ip_address(address.split("%", 1)[0])  # drop an IPv6 zone like %eth0
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:  # ::ffff:10.0.0.1
        ip = ip.ipv4_mapped
    return ip.is_global


def _resolve(host: str, port: int) -> str:
    """Resolve to ONE address; refuse if any of the host's addresses is non-public.

    Checking all of them matters: a name can have a public and a private record.
    """
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise SqlImportError(f"Could not resolve the host '{host}'.") from exc
    addresses = sorted({info[4][0] for info in infos})
    non_public = [a for a in addresses if not is_public(a)]
    return non_public[0] if non_public else addresses[0]


def check_query(sql: str) -> str:
    """One SELECT (or WITH ... SELECT) statement. Read-only is enforced by the database."""
    sql = sql.strip().rstrip(";").strip()
    if not sql:
        raise SqlImportError("The query is empty.")
    if ";" in sql:
        raise SqlImportError("Only a single statement is allowed (remove the ';').")
    first_word = sql.split(None, 1)[0].lower()
    if first_word not in ("select", "with"):
        raise SqlImportError("Only SELECT queries are allowed.")
    return sql


def table_query(table: str, backend: str) -> str:
    """`SELECT * FROM <table>` with the table name validated and quoted."""
    table = table.strip()
    if not _IDENTIFIER_RE.fullmatch(table):
        raise SqlImportError("Table names may contain letters, digits, _ and one '.' (schema).")
    quote = "`" if backend in ("mysql", "mariadb") else '"'
    return "SELECT * FROM " + ".".join(f"{quote}{part}{quote}" for part in table.split("."))


def run_query(
    target: CheckedTarget, sql: str, max_rows: int, timeout_seconds: int
) -> tuple[pd.DataFrame, bool]:
    """Run the query read-only. Returns (rows as a DataFrame, truncated?)."""
    timeout_ms = timeout_seconds * 1000
    if target.backend == "postgresql":
        # hostaddr: connect to the address we checked; host stays for TLS verification.
        connect_args: dict[str, Any] = {"hostaddr": target.address, "connect_timeout": 10}
        url = target.url
    else:
        connect_args = {"connect_timeout": 10, "read_timeout": timeout_seconds + 5}
        url = target.url.set(host=target.address)
    # NullPool: one-off connection, closed immediately, never reused for another user.
    engine = create_engine(url, poolclass=NullPool, connect_args=connect_args)
    try:
        with engine.connect() as conn:
            if target.backend == "postgresql":
                conn.exec_driver_sql("SET TRANSACTION READ ONLY")  # first statement in the txn
                conn.exec_driver_sql(f"SET LOCAL statement_timeout = {timeout_ms}")
            else:
                # MySQL and MariaDB name their statement timeout differently, and a
                # mysql:// URL can point at either, so ask the server what it is.
                version = str(conn.exec_driver_sql("SELECT VERSION()").scalar() or "")
                if "mariadb" in version.lower():
                    conn.exec_driver_sql(f"SET SESSION max_statement_time = {timeout_seconds}")
                else:
                    conn.exec_driver_sql(f"SET SESSION MAX_EXECUTION_TIME = {timeout_ms}")
                conn.rollback()  # end the implicit transaction so the next one is read-only
                conn.exec_driver_sql("SET TRANSACTION READ ONLY")
            # exec_driver_sql: the SQL goes to the driver as-is (no ':name' parameter parsing).
            result = conn.exec_driver_sql(sql)
            columns = list(result.keys())
            rows = result.fetchmany(max_rows + 1)
            conn.rollback()  # read-only anyway; never commit
    except SQLAlchemyError as exc:
        raise SqlImportError(_clean_error(exc, target)) from exc
    finally:
        engine.dispose()

    if len(set(columns)) != len(columns):
        raise SqlImportError("The query returns duplicate column names; give them aliases.")
    truncated = len(rows) > max_rows
    frame = pd.DataFrame([tuple(r) for r in rows[:max_rows]], columns=columns)
    return _to_plain_types(frame), truncated


def _to_plain_types(frame: pd.DataFrame) -> pd.DataFrame:
    """Database types pandas can't compute with become plain ones.

    NUMERIC/DECIMAL arrive as Python Decimal objects (arithmetic with floats
    fails); UUIDs, JSON, arrays etc. arrive as objects. Decimals → float,
    other non-text objects → text.
    """
    for col in frame.columns:
        if frame[col].dtype != "object":
            continue
        values = frame[col].dropna()
        if len(values) and all(isinstance(v, decimal.Decimal) for v in values):
            frame[col] = frame[col].astype(float)
        elif len(values) and not all(isinstance(v, str) for v in values):
            frame[col] = frame[col].map(lambda v: None if v is None else str(v))
    return frame


def _clean_error(exc: SQLAlchemyError, target: CheckedTarget) -> str:
    """The database's own message (useful: 'relation does not exist', 'read-only
    transaction'...) without the URL or password."""
    message = str(getattr(exc, "orig", None) or exc).strip().splitlines()[0]
    if target.url.password:
        message = message.replace(str(target.url.password), "***")
    return f"The database reported an error: {message[:300]}"
