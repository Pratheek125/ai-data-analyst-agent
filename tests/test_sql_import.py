"""Database snapshot import: URL/host checks, query checks, and (with a real
PostgreSQL given by TEST_POSTGRES_URL) read-only enforcement and limits."""

import decimal
import os

import pandas as pd
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from app.data.sql_import import (
    SqlImportError,
    _to_plain_types,
    check_query,
    check_url,
    is_public,
    run_query,
    table_query,
)
from app.llm.providers import FakeLLMClient

POSTGRES_URL = os.environ.get("TEST_POSTGRES_URL")  # postgresql+psycopg://...
needs_postgres = pytest.mark.skipif(not POSTGRES_URL, reason="set TEST_POSTGRES_URL")


# --- URL checks (no database needed) -------------------------------------------------


@pytest.mark.parametrize(
    ("url", "message"),
    [
        ("sqlite:////etc/passwd", "Unsupported database 'sqlite'"),
        ("mssql://u:p@db.example.com/x", "Unsupported database"),
        ("not a url", "Not a valid database URL"),
        ("postgresql:///dbname", "must include a host"),
        ("postgresql://u:p@127.0.0.1/db", "private or internal address"),
        ("postgresql://u:p@localhost/db", "private or internal address"),
        ("postgresql://u:p@10.1.2.3/db", "private or internal address"),
        ("postgresql://u:p@169.254.169.254/db", "private or internal address"),  # cloud metadata
        ("mysql://u:p@[::1]/db", "private or internal address"),
        ("postgresql://u:p@[::ffff:192.168.0.1]/db", "private or internal address"),
    ],
)
def test_bad_or_internal_urls_are_rejected(url: str, message: str) -> None:
    with pytest.raises(SqlImportError, match=message.replace("(", r"\(").replace(")", r"\)")):
        check_url(url, allow_private_hosts=False, blocked_hosts=set())


def test_private_hosts_allowed_only_when_enabled() -> None:
    target = check_url("postgres://u:p@127.0.0.1:5433/db", True, set())
    assert target.address == "127.0.0.1"
    assert target.url.drivername == "postgresql+psycopg"  # our driver, whatever was given


def test_own_database_host_is_always_blocked() -> None:
    with pytest.raises(SqlImportError, match="own database"):
        check_url("postgresql://u:p@Postgres/db", True, {"postgres"})


def test_is_public() -> None:
    assert is_public("8.8.8.8")
    assert not is_public("172.17.0.2")
    assert not is_public("fe80::1%eth0")


# --- query checks ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "sql", ["SELECT 1", "  select * from t;  ", "WITH x AS (SELECT 1) SELECT * FROM x"]
)
def test_select_queries_accepted(sql: str) -> None:
    assert check_query(sql).lower().startswith(("select", "with"))


@pytest.mark.parametrize(
    ("sql", "message"),
    [
        ("", "empty"),
        ("DELETE FROM t", "Only SELECT"),
        ("SELECT 1; DROP TABLE t", "single statement"),
        ("update t set a=1", "Only SELECT"),
    ],
)
def test_other_statements_rejected(sql: str, message: str) -> None:
    with pytest.raises(SqlImportError, match=message):
        check_query(sql)


def test_table_names_are_validated_and_quoted() -> None:
    assert table_query("public.orders", "postgresql") == 'SELECT * FROM "public"."orders"'
    assert table_query("orders", "mysql") == "SELECT * FROM `orders`"
    for bad in ["orders; drop table x", "a.b.c", 'x"y', ""]:
        with pytest.raises(SqlImportError):
            table_query(bad, "postgresql")


def test_database_types_become_plain_types() -> None:
    frame = pd.DataFrame(
        {"amount": [decimal.Decimal("1.50"), None], "tags": [["a"], {"k": 1}], "s": ["x", "y"]}
    )
    out = _to_plain_types(frame)
    assert out["amount"].dtype == "float64" and out["amount"][0] == 1.5
    assert out["tags"].tolist() == ["['a']", "{'k': 1}"]
    assert out["s"].tolist() == ["x", "y"]


# --- real PostgreSQL --------------------------------------------------------------------


@pytest.fixture
def pg_target():
    engine = create_engine(POSTGRES_URL)
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS orders"))
        conn.execute(
            text("CREATE TABLE orders (id int, region text, amount numeric(10,2), placed date)")
        )
        conn.execute(
            text(
                "INSERT INTO orders VALUES (1, 'North', 10.50, '2024-01-02'),"
                " (2, 'South', 20.25, '2024-02-03'), (3, 'North', 5.00, '2024-03-04')"
            )
        )
    engine.dispose()
    return check_url(POSTGRES_URL, allow_private_hosts=True, blocked_hosts=set())


@needs_postgres
def test_import_rows_and_types(pg_target) -> None:
    frame, truncated = run_query(pg_target, table_query("orders", "postgresql"), 100, 10)
    assert not truncated and len(frame) == 3
    assert frame["amount"].dtype == "float64"  # NUMERIC → float


@needs_postgres
def test_writes_are_refused_by_the_database(pg_target) -> None:
    # Passes the "starts with WITH" check, but the READ ONLY transaction stops it.
    sneaky = "WITH d AS (DELETE FROM orders RETURNING *) SELECT * FROM d"
    with pytest.raises(SqlImportError, match="read-only transaction"):
        run_query(pg_target, check_query(sneaky), 100, 10)
    frame, _ = run_query(pg_target, "SELECT count(*) AS n FROM orders", 100, 10)
    assert frame["n"][0] == 3  # nothing was deleted


@needs_postgres
def test_statement_timeout(pg_target) -> None:
    with pytest.raises(SqlImportError, match="statement timeout"):
        run_query(pg_target, "SELECT pg_sleep(5)", 100, timeout_seconds=1)


@needs_postgres
def test_row_limit_truncates(pg_target) -> None:
    frame, truncated = run_query(pg_target, "SELECT * FROM orders", 2, 10)
    assert truncated and len(frame) == 2


@needs_postgres
def test_wrong_password_error_does_not_leak_it() -> None:
    url = make_url(POSTGRES_URL).set(password="sup3r-s3cret-pw")
    target = check_url(url.render_as_string(hide_password=False), True, set())
    with pytest.raises(SqlImportError) as info:
        run_query(target, "SELECT 1", 10, 5)
    assert "sup3r-s3cret-pw" not in str(info.value)


@needs_postgres
def test_api_imports_and_agent_can_use_it(make_client, settings, pg_target) -> None:
    settings.sql_import_allow_private_hosts = True
    client = make_client(FakeLLMClient())
    resp = client.post(
        "/datasets/from-sql",
        json={"connection_url": POSTGRES_URL, "query": "SELECT region, amount FROM orders"},
    )
    assert resp.status_code == 201, resp.text
    info = resp.json()
    assert info["n_rows"] == 3 and info["filename"] == "query (postgresql)"
    assert POSTGRES_URL not in resp.text
    ask = client.post("/ask", json={"dataset_id": info["dataset_id"], "question": "Q?"})
    assert ask.status_code == 200


# --- API checks without a database --------------------------------------------------------


def test_api_blocks_internal_hosts_by_default(make_client) -> None:
    resp = make_client(FakeLLMClient()).post(
        "/datasets/from-sql",
        json={"connection_url": "postgresql://u:secret@127.0.0.1/db", "table": "orders"},
    )
    assert resp.status_code == 400
    assert "private or internal" in resp.json()["detail"]
    assert "secret" not in resp.text


def test_api_requires_exactly_one_of_table_or_query(make_client) -> None:
    client = make_client(FakeLLMClient())
    url = "postgresql://u:p@db.example.com/x"
    assert client.post("/datasets/from-sql", json={"connection_url": url}).status_code == 422
    both = {"connection_url": url, "table": "t", "query": "SELECT 1"}
    assert client.post("/datasets/from-sql", json=both).status_code == 422


def test_api_import_can_be_disabled(make_client, settings) -> None:
    settings.sql_import_enabled = False
    resp = make_client(FakeLLMClient()).post(
        "/datasets/from-sql", json={"connection_url": "postgresql://u:p@h/x", "table": "t"}
    )
    assert resp.status_code == 403


# --- real MySQL / MariaDB ------------------------------------------------------------------

MYSQL_URL = os.environ.get("TEST_MYSQL_URL")  # mysql://root:test@localhost:3306/analyst
needs_mysql = pytest.mark.skipif(not MYSQL_URL, reason="set TEST_MYSQL_URL")


@pytest.fixture
def mysql_target():
    target = check_url(MYSQL_URL, allow_private_hosts=True, blocked_hosts=set())
    engine = create_engine(target.url)
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS orders"))
        conn.execute(text("CREATE TABLE orders (id int, region varchar(10), amount decimal(10,2))"))
        conn.execute(text("INSERT INTO orders VALUES (1, 'North', 10.50), (2, 'South', 20.25)"))
    engine.dispose()
    return target


@needs_mysql
def test_mysql_import(mysql_target) -> None:
    frame, truncated = run_query(mysql_target, table_query("orders", "mysql"), 100, 10)
    assert len(frame) == 2 and not truncated
    assert frame["amount"].dtype == "float64"


@needs_mysql
def test_mysql_transaction_is_read_only(mysql_target) -> None:
    # SELECT ... FOR UPDATE takes write locks, which a read-only transaction refuses.
    with pytest.raises(SqlImportError, match="(?i)read.only"):
        run_query(mysql_target, "SELECT * FROM orders FOR UPDATE", 100, 10)


@needs_mysql
def test_mysql_statement_timeout(mysql_target) -> None:
    with pytest.raises(SqlImportError):
        run_query(mysql_target, "SELECT SLEEP(5), id FROM orders", 100, timeout_seconds=1)
