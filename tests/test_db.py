"""The migration runner's SQL splitter.

Splitting on bare semicolons is wrong: the schema contains semicolons inside
string literals and comments. Getting this wrong means a migration that silently
applies half a statement, so it is worth testing on its own.
"""

from __future__ import annotations

from pathlib import Path

from adanos.db import _is_optional_timescale, _split_statements, jsonb


def test_splits_simple_statements() -> None:
    assert _split_statements("SELECT 1; SELECT 2;") == ["SELECT 1", "SELECT 2"]


def test_trailing_statement_without_a_semicolon_is_kept() -> None:
    assert _split_statements("SELECT 1; SELECT 2") == ["SELECT 1", "SELECT 2"]


def test_semicolons_inside_string_literals_do_not_split() -> None:
    sql = "INSERT INTO t VALUES ('a;b'); SELECT 1;"
    assert _split_statements(sql) == ["INSERT INTO t VALUES ('a;b')", "SELECT 1"]


def test_escaped_quotes_inside_literals_are_handled() -> None:
    sql = "INSERT INTO t VALUES ('it''s; fine'); SELECT 1;"
    statements = _split_statements(sql)
    assert len(statements) == 2
    assert "it''s; fine" in statements[0]


def test_semicolons_inside_line_comments_do_not_split() -> None:
    sql = "-- a comment; with a semicolon\nSELECT 1;"
    assert _split_statements(sql) == ["-- a comment; with a semicolon\nSELECT 1"]


def test_comment_only_blocks_are_dropped() -> None:
    assert _split_statements("-- just a comment\n\n-- another\n") == []


def test_blank_fragments_are_dropped() -> None:
    assert _split_statements(";;  ;\n;") == []


def test_the_real_schema_splits_into_statements() -> None:
    """The shipped schema must split cleanly and keep its key objects."""
    sql = Path("sql/001_schema.sql").read_text(encoding="utf-8")
    statements = _split_statements(sql)
    assert len(statements) > 15

    joined = " ".join(s.lower() for s in statements)
    for table in ("tickers", "collector_cursors", "raw_documents", "mentions", "signals"):
        assert f"create table if not exists {table}" in joined

    # No statement may be left holding an unterminated string literal.
    for statement in statements:
        assert statement.count("'") % 2 == 0, statement[:120]


def test_timescale_statements_are_recognised_as_optional() -> None:
    """Plain Postgres must still work for local development."""
    assert _is_optional_timescale("SELECT create_hypertable('mentions', 'created_at')")
    assert _is_optional_timescale("SELECT add_retention_policy('mentions', INTERVAL '1 day')")
    assert _is_optional_timescale("CREATE EXTENSION IF NOT EXISTS timescaledb")
    assert not _is_optional_timescale("CREATE TABLE mentions (id BIGINT)")


def test_every_timescale_statement_in_the_schema_is_optional() -> None:
    """A Timescale-only statement that is not recognised would abort a migration."""
    sql = Path("sql/001_schema.sql").read_text(encoding="utf-8")
    for statement in _split_statements(sql):
        low = statement.lower()
        if "create_hypertable" in low or "add_retention_policy" in low or "continuous" in low:
            assert _is_optional_timescale(statement), statement[:120]


def test_jsonb_serialises_for_a_bind_parameter() -> None:
    assert jsonb({"a": 1}) == '{"a":1}'
    assert jsonb(None) == "{}"
    # Non-JSON types must not raise; they are stringified.
    from datetime import UTC, datetime

    assert "2026" in jsonb({"when": datetime(2026, 1, 1, tzinfo=UTC)})
