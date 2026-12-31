"""Security tests for NL2SQLTool.

Uses an in-memory SQLite database so no external service is needed.
SQLite does not have information_schema, so we patch the schema-introspection
helpers to avoid bootstrap failures and focus purely on the security logic.
"""
import os
from unittest.mock import MagicMock, patch

import pytest

# Skip the entire module if SQLAlchemy is not installed
pytest.importorskip("sqlalchemy")

from sqlalchemy import create_engine, text  # noqa: E402
from sqlalchemy.exc import OperationalError  # noqa: E402

from crewai_tools.tools.nl2sql.nl2sql_tool import (  # noqa: E402
    NL2SQLTool,
    _extract_main_query_after_cte,
)


SQLITE_URI = "sqlite://"  # in-memory
MODULE = "crewai_tools.tools.nl2sql.nl2sql_tool"


def _make_tool(allow_dml: bool = False, **kwargs) -> NL2SQLTool:
    """Return a NL2SQLTool wired to an in-memory SQLite DB.

    Schema-introspection is patched out so we can create the tool without a
    real PostgreSQL information_schema.
    """
    with (
        patch.object(NL2SQLTool, "_fetch_available_tables", return_value=[]),
        patch.object(NL2SQLTool, "_fetch_all_available_columns", return_value=[]),
    ):
        return NL2SQLTool(db_uri=SQLITE_URI, allow_dml=allow_dml, **kwargs)


class TestReadOnlyMode:
    def test_select_allowed_by_default(self):
        tool = _make_tool()
        # SQLite supports SELECT without information_schema
        result = tool.execute_sql("SELECT 1 AS val")
        assert result == [{"val": 1}]

    @pytest.mark.parametrize(
        "stmt",
        [
            "INSERT INTO t VALUES (1)",
            "UPDATE t SET col = 1",
            "DELETE FROM t",
            "DROP TABLE t",
            "ALTER TABLE t ADD col TEXT",
            "CREATE TABLE t (id INTEGER)",
            "TRUNCATE TABLE t",
            "GRANT SELECT ON t TO user1",
            "REVOKE SELECT ON t FROM user1",
            "EXEC sp_something",
            "EXECUTE sp_something",
            "CALL proc()",
        ],
    )
    def test_write_statements_blocked_by_default(self, stmt: str):
        tool = _make_tool(allow_dml=False)
        with pytest.raises(ValueError, match="read-only mode"):
            tool._validate_query(stmt)

    def test_explain_allowed(self):
        tool = _make_tool()
        # Should not raise
        tool._validate_query("EXPLAIN SELECT 1")

    def test_read_only_cte_allowed(self):
        tool = _make_tool()
        tool._validate_query("WITH cte AS (SELECT 1) SELECT * FROM cte")

    def test_show_allowed(self):
        tool = _make_tool()
        tool._validate_query("SHOW TABLES")

    def test_describe_allowed(self):
        tool = _make_tool()
        tool._validate_query("DESCRIBE users")


class TestDMLEnabled:
    def test_insert_allowed_when_dml_enabled(self):
        tool = _make_tool(allow_dml=True)
        # Should not raise
        tool._validate_query("INSERT INTO t VALUES (1)")

    def test_delete_allowed_when_dml_enabled(self):
        tool = _make_tool(allow_dml=True)
        tool._validate_query("DELETE FROM t WHERE id = 1")

    def test_drop_allowed_when_dml_enabled(self):
        tool = _make_tool(allow_dml=True)
        tool._validate_query("DROP TABLE t")

    def test_dml_actually_persists(self):
        """End-to-end: INSERT commits when allow_dml=True."""
        # Use a file-based SQLite so we can verify persistence across sessions
        import tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        uri = f"sqlite:///{db_path}"
        try:
            tool = _make_tool(allow_dml=True)
            tool.db_uri = uri

            engine = create_engine(uri)
            with engine.connect() as conn:
                conn.execute(text("CREATE TABLE items (id INTEGER PRIMARY KEY)"))
                conn.commit()

            tool.execute_sql("INSERT INTO items VALUES (42)")

            with engine.connect() as conn:
                rows = conn.execute(text("SELECT id FROM items")).fetchall()
            assert (42,) in rows
        finally:
            os.unlink(db_path)


# Parameterised query — SQL injection prevention


class TestParameterisedQueries:
    def test_table_name_is_parameterised(self):
        """_fetch_all_available_columns must not interpolate table_name into SQL."""
        tool = _make_tool()
        captured_calls = []

        def recording_execute_sql(self_inner, sql_query, params=None):
            captured_calls.append((sql_query, params))
            return []

        with patch.object(NL2SQLTool, "execute_sql", recording_execute_sql):
            tool._fetch_all_available_columns("users'; DROP TABLE users; --")

        assert len(captured_calls) == 1
        sql, params = captured_calls[0]
        # The raw SQL must NOT contain the injected string
        assert "DROP" not in sql
        # The table name must be passed as a parameter
        assert params is not None
        assert params.get("table_name") == "users'; DROP TABLE users; --"
        # The SQL template must use the :param syntax
        assert ":table_name" in sql

    def test_injection_string_not_in_sql_template(self):
        """The f-string vulnerability is gone — table name never lands in the SQL."""
        tool = _make_tool()
        injection = "'; DROP TABLE users; --"
        captured = {}

        def spy(self_inner, sql_query, params=None):
            captured["sql"] = sql_query
            captured["params"] = params
            return []

        with patch.object(NL2SQLTool, "execute_sql", spy):
            tool._fetch_all_available_columns(injection)

        assert injection not in captured["sql"]
        assert captured["params"]["table_name"] == injection


class TestNoCommitForReadOnly:
    def test_select_does_not_commit(self):
        tool = _make_tool(allow_dml=False)

        mock_session = MagicMock()
        mock_result = MagicMock()
        mock_result.returns_rows = True
        mock_result.keys.return_value = ["val"]
        mock_result.fetchall.return_value = [(1,)]
        mock_session.execute.return_value = mock_result

        mock_session_cls = MagicMock(return_value=mock_session)

        with (
            patch("crewai_tools.tools.nl2sql.nl2sql_tool.create_engine"),
            patch(
                "crewai_tools.tools.nl2sql.nl2sql_tool.sessionmaker",
                return_value=mock_session_cls,
            ),
        ):
            tool.execute_sql("SELECT 1")

        mock_session.commit.assert_not_called()

    def test_write_with_dml_enabled_does_commit(self):
        tool = _make_tool(allow_dml=True)

        mock_session = MagicMock()
        mock_result = MagicMock()
        mock_result.returns_rows = False
        mock_session.execute.return_value = mock_result

        mock_session_cls = MagicMock(return_value=mock_session)

        with (
            patch("crewai_tools.tools.nl2sql.nl2sql_tool.create_engine"),
            patch(
                "crewai_tools.tools.nl2sql.nl2sql_tool.sessionmaker",
                return_value=mock_session_cls,
            ),
        ):
            tool.execute_sql("INSERT INTO t VALUES (1)")

        mock_session.commit.assert_called_once()


class TestEnvVarEscapeHatch:
    def test_env_var_enables_dml(self):
        with patch.dict(os.environ, {"CREWAI_NL2SQL_ALLOW_DML": "true"}):
            tool = _make_tool(allow_dml=False)
        assert tool.allow_dml is True

    def test_env_var_case_insensitive(self):
        with patch.dict(os.environ, {"CREWAI_NL2SQL_ALLOW_DML": "TRUE"}):
            tool = _make_tool(allow_dml=False)
        assert tool.allow_dml is True

    def test_env_var_absent_keeps_default(self):
        env = {k: v for k, v in os.environ.items() if k != "CREWAI_NL2SQL_ALLOW_DML"}
        with patch.dict(os.environ, env, clear=True):
            tool = _make_tool(allow_dml=False)
        assert tool.allow_dml is False

    def test_env_var_false_does_not_enable_dml(self):
        with patch.dict(os.environ, {"CREWAI_NL2SQL_ALLOW_DML": "false"}):
            tool = _make_tool(allow_dml=False)
        assert tool.allow_dml is False

    def test_dml_write_blocked_without_env_var(self):
        env = {k: v for k, v in os.environ.items() if k != "CREWAI_NL2SQL_ALLOW_DML"}
        with patch.dict(os.environ, env, clear=True):
            tool = _make_tool(allow_dml=False)
        with pytest.raises(ValueError, match="read-only mode"):
            tool._validate_query("DROP TABLE sensitive_data")


class TestRunValidation:
    def test_run_raises_on_blocked_query(self):
        tool = _make_tool(allow_dml=False)
        with pytest.raises(ValueError, match="read-only mode"):
            tool._run("DELETE FROM users")

    def test_run_returns_results_for_select(self):
        tool = _make_tool(allow_dml=False)
        result = tool._run("SELECT 1 AS n")
        assert result == [{"n": 1}]


# Multi-statement / semicolon injection prevention


class TestSemicolonInjection:
    def test_multi_statement_blocked_in_read_only_mode(self):
        """SELECT 1; DROP TABLE users must be rejected when allow_dml=False."""
        tool = _make_tool(allow_dml=False)
        with pytest.raises(ValueError, match="multi-statement"):
            tool._validate_query("SELECT 1; DROP TABLE users")

    def test_multi_statement_blocked_even_with_only_selects(self):
        """Two SELECT statements are still rejected in read-only mode."""
        tool = _make_tool(allow_dml=False)
        with pytest.raises(ValueError, match="multi-statement"):
            tool._validate_query("SELECT 1; SELECT 2")

    def test_trailing_semicolon_allowed_single_statement(self):
        """A single statement with a trailing semicolon should pass."""
        tool = _make_tool(allow_dml=False)
        # Should not raise — the part after the semicolon is empty
        tool._validate_query("SELECT 1;")

    def test_multi_statement_allowed_when_dml_enabled(self):
        """Multiple statements are permitted when allow_dml=True."""
        tool = _make_tool(allow_dml=True)
        # Should not raise
        tool._validate_query("SELECT 1; INSERT INTO t VALUES (1)")

    def test_multi_statement_write_still_blocked_individually(self):
        """Even with allow_dml=False, a single write statement is blocked."""
        tool = _make_tool(allow_dml=False)
        with pytest.raises(ValueError, match="read-only mode"):
            tool._validate_query("DROP TABLE users")


class TestWritableCTE:
    def test_writable_cte_delete_blocked_in_read_only(self):
        """WITH d AS (DELETE FROM users RETURNING *) SELECT * FROM d — blocked."""
        tool = _make_tool(allow_dml=False)
        with pytest.raises(ValueError, match="read-only mode"):
            tool._validate_query(
                "WITH deleted AS (DELETE FROM users RETURNING *) SELECT * FROM deleted"
            )

    def test_writable_cte_insert_blocked_in_read_only(self):
        tool = _make_tool(allow_dml=False)
        with pytest.raises(ValueError, match="read-only mode"):
            tool._validate_query(
                "WITH ins AS (INSERT INTO t VALUES (1) RETURNING id) SELECT * FROM ins"
            )

    def test_writable_cte_update_blocked_in_read_only(self):
        tool = _make_tool(allow_dml=False)
        with pytest.raises(ValueError, match="read-only mode"):
            tool._validate_query(
                "WITH upd AS (UPDATE t SET x=1 RETURNING id) SELECT * FROM upd"
            )

    def test_writable_cte_allowed_when_dml_enabled(self):
        tool = _make_tool(allow_dml=True)
        # Should not raise
        tool._validate_query(
            "WITH deleted AS (DELETE FROM users RETURNING *) SELECT * FROM deleted"
        )

    def test_plain_read_only_cte_still_allowed(self):
        tool = _make_tool(allow_dml=False)
        # No write commands in the CTE body — must pass
        tool._validate_query("WITH cte AS (SELECT id FROM users) SELECT * FROM cte")

    def test_cte_with_comment_column_not_false_positive(self):
        """Column named 'comment' should NOT trigger writable CTE detection."""
        tool = _make_tool(allow_dml=False)
        # 'comment' is a column name, not a SQL command
        tool._validate_query(
            "WITH cte AS (SELECT comment FROM posts) SELECT * FROM cte"
        )

    def test_cte_with_set_column_not_false_positive(self):
        """Column named 'set' should NOT trigger writable CTE detection."""
        tool = _make_tool(allow_dml=False)
        tool._validate_query(
            "WITH cte AS (SELECT set, reset FROM config) SELECT * FROM cte"
        )


    def test_cte_with_write_main_query_blocked(self):
        """WITH cte AS (SELECT 1) DELETE FROM users — main query must be caught."""
        tool = _make_tool(allow_dml=False)
        with pytest.raises(ValueError, match="read-only mode"):
            tool._validate_query(
                "WITH cte AS (SELECT 1) DELETE FROM users"
            )

    def test_cte_with_write_main_query_allowed_with_dml(self):
        """Main query write after CTE should pass when allow_dml=True."""
        tool = _make_tool(allow_dml=True)
        tool._validate_query(
            "WITH cte AS (SELECT id FROM users) INSERT INTO archive SELECT * FROM cte"
        )

    def test_cte_with_newline_before_paren_blocked(self):
        """AS followed by newline then ( should still detect writable CTE."""
        tool = _make_tool(allow_dml=False)
        with pytest.raises(ValueError, match="read-only mode"):
            tool._validate_query(
                "WITH cte AS\n(DELETE FROM users RETURNING *) SELECT * FROM cte"
            )

    def test_cte_with_tab_before_paren_blocked(self):
        """AS followed by tab then ( should still detect writable CTE."""
        tool = _make_tool(allow_dml=False)
        with pytest.raises(ValueError, match="read-only mode"):
            tool._validate_query(
                "WITH cte AS\t(DELETE FROM users RETURNING *) SELECT * FROM cte"
            )


class TestExplainAnalyze:
    def test_explain_analyze_delete_blocked_in_read_only(self):
        """EXPLAIN ANALYZE DELETE actually runs the delete — block it."""
        tool = _make_tool(allow_dml=False)
        with pytest.raises(ValueError, match="read-only mode"):
            tool._validate_query("EXPLAIN ANALYZE DELETE FROM users")

    def test_explain_analyse_delete_blocked_in_read_only(self):
        """British spelling ANALYSE is also caught."""
        tool = _make_tool(allow_dml=False)
        with pytest.raises(ValueError, match="read-only mode"):
            tool._validate_query("EXPLAIN ANALYSE DELETE FROM users")

    def test_explain_analyze_drop_blocked_in_read_only(self):
        tool = _make_tool(allow_dml=False)
        with pytest.raises(ValueError, match="read-only mode"):
            tool._validate_query("EXPLAIN ANALYZE DROP TABLE users")

    def test_explain_analyze_select_allowed_in_read_only(self):
        """EXPLAIN ANALYZE on a SELECT is safe — must be permitted."""
        tool = _make_tool(allow_dml=False)
        tool._validate_query("EXPLAIN ANALYZE SELECT * FROM users")

    def test_explain_without_analyze_allowed(self):
        tool = _make_tool(allow_dml=False)
        tool._validate_query("EXPLAIN SELECT * FROM users")

    def test_explain_analyze_delete_allowed_when_dml_enabled(self):
        tool = _make_tool(allow_dml=True)
        tool._validate_query("EXPLAIN ANALYZE DELETE FROM users")

    def test_explain_paren_analyze_delete_blocked_in_read_only(self):
        """EXPLAIN (ANALYZE) DELETE actually runs the delete — block it."""
        tool = _make_tool(allow_dml=False)
        with pytest.raises(ValueError, match="read-only mode"):
            tool._validate_query("EXPLAIN (ANALYZE) DELETE FROM users")

    def test_explain_paren_analyze_verbose_delete_blocked_in_read_only(self):
        """EXPLAIN (ANALYZE, VERBOSE) DELETE actually runs the delete — block it."""
        tool = _make_tool(allow_dml=False)
        with pytest.raises(ValueError, match="read-only mode"):
            tool._validate_query("EXPLAIN (ANALYZE, VERBOSE) DELETE FROM users")

    def test_explain_paren_verbose_select_allowed_in_read_only(self):
        """EXPLAIN (VERBOSE) SELECT is safe — no ANALYZE means no execution."""
        tool = _make_tool(allow_dml=False)
        tool._validate_query("EXPLAIN (VERBOSE) SELECT * FROM users")


class TestMultiStatementCommit:
    def test_select_then_insert_triggers_commit(self):
        """SELECT 1; INSERT … — commit must happen because INSERT is a write."""
        tool = _make_tool(allow_dml=True)

        mock_session = MagicMock()
        mock_result = MagicMock()
        mock_result.returns_rows = False
        mock_session.execute.return_value = mock_result
        mock_session_cls = MagicMock(return_value=mock_session)

        with (
            patch("crewai_tools.tools.nl2sql.nl2sql_tool.create_engine"),
            patch(
                "crewai_tools.tools.nl2sql.nl2sql_tool.sessionmaker",
                return_value=mock_session_cls,
            ),
        ):
            tool.execute_sql("SELECT 1; INSERT INTO t VALUES (1)")

        mock_session.commit.assert_called_once()

    def test_select_only_multi_statement_does_not_commit(self):
        """Two SELECTs must not trigger a commit even when allow_dml=True."""
        tool = _make_tool(allow_dml=True)

        mock_session = MagicMock()
        mock_result = MagicMock()
        mock_result.returns_rows = True
        mock_result.keys.return_value = ["v"]
        mock_result.fetchall.return_value = [(1,)]
        mock_session.execute.return_value = mock_result
        mock_session_cls = MagicMock(return_value=mock_session)

        with (
            patch("crewai_tools.tools.nl2sql.nl2sql_tool.create_engine"),
            patch(
                "crewai_tools.tools.nl2sql.nl2sql_tool.sessionmaker",
                return_value=mock_session_cls,
            ),
        ):
            tool.execute_sql("SELECT 1; SELECT 2")

    def test_writable_cte_triggers_commit(self):
        """WITH d AS (DELETE ...) must trigger commit when allow_dml=True."""
        tool = _make_tool(allow_dml=True)

        mock_session = MagicMock()
        mock_result = MagicMock()
        mock_result.returns_rows = True
        mock_result.keys.return_value = ["id"]
        mock_result.fetchall.return_value = [(1,)]
        mock_session.execute.return_value = mock_result
        mock_session_cls = MagicMock(return_value=mock_session)

        with (
            patch("crewai_tools.tools.nl2sql.nl2sql_tool.create_engine"),
            patch(
                "crewai_tools.tools.nl2sql.nl2sql_tool.sessionmaker",
                return_value=mock_session_cls,
            ),
        ):
            tool.execute_sql(
                "WITH d AS (DELETE FROM users RETURNING *) SELECT * FROM d"
            )
            mock_session.commit.assert_called_once()


class TestExtendedWriteCommands:
    @pytest.mark.parametrize(
        "stmt",
        [
            "UPSERT INTO t VALUES (1)",
            "LOAD DATA INFILE 'f.csv' INTO TABLE t",
            "COPY t FROM '/tmp/f.csv'",
            "VACUUM ANALYZE t",
            "ANALYZE t",
            "ANALYSE t",
            "REINDEX TABLE t",
            "CLUSTER t USING idx",
            "REFRESH MATERIALIZED VIEW v",
            "COMMENT ON TABLE t IS 'desc'",
            "SET search_path = myschema",
            "RESET search_path",
        ],
    )
    def test_extended_write_commands_blocked_by_default(self, stmt: str):
        tool = _make_tool(allow_dml=False)
        with pytest.raises(ValueError, match="read-only mode"):
            tool._validate_query(stmt)


class TestExplainAnalyzeVerbose:
    def test_explain_analyze_verbose_select_allowed(self):
        """EXPLAIN ANALYZE VERBOSE SELECT should be allowed (read-only)."""
        tool = _make_tool(allow_dml=False)
        tool._validate_query("EXPLAIN ANALYZE VERBOSE SELECT * FROM users")

    def test_explain_analyze_verbose_delete_blocked(self):
        """EXPLAIN ANALYZE VERBOSE DELETE should be blocked."""
        tool = _make_tool(allow_dml=False)
        with pytest.raises(ValueError, match="read-only mode"):
            tool._validate_query("EXPLAIN ANALYZE VERBOSE DELETE FROM users")

    def test_explain_verbose_select_allowed(self):
        """EXPLAIN VERBOSE SELECT (no ANALYZE) should be allowed."""
        tool = _make_tool(allow_dml=False)
        tool._validate_query("EXPLAIN VERBOSE SELECT * FROM users")


class TestCTEStringLiteralParens:
    def test_cte_string_paren_does_not_bypass(self):
        """Parens inside string literals should not confuse the paren walker."""
        tool = _make_tool(allow_dml=False)
        with pytest.raises(ValueError, match="read-only mode"):
            tool._validate_query(
                "WITH cte AS (SELECT '(' FROM t) DELETE FROM users"
            )

    def test_cte_string_paren_read_only_allowed(self):
        """Read-only CTE with string literal parens should be allowed."""
        tool = _make_tool(allow_dml=False)
        tool._validate_query(
            "WITH cte AS (SELECT '(' FROM t) SELECT * FROM cte"
        )


class TestExplainAnalyzeCommit:
    def test_explain_analyze_delete_triggers_commit(self):
        """EXPLAIN ANALYZE DELETE should trigger commit when allow_dml=True."""
        tool = _make_tool(allow_dml=True)

        mock_session = MagicMock()
        mock_result = MagicMock()
        mock_result.returns_rows = True
        mock_result.keys.return_value = ["QUERY PLAN"]
        mock_result.fetchall.return_value = [("Delete on users",)]
        mock_session.execute.return_value = mock_result
        mock_session_cls = MagicMock(return_value=mock_session)

        with (
            patch("crewai_tools.tools.nl2sql.nl2sql_tool.create_engine"),
            patch(
                "crewai_tools.tools.nl2sql.nl2sql_tool.sessionmaker",
                return_value=mock_session_cls,
            ),
        ):
            tool.execute_sql("EXPLAIN ANALYZE DELETE FROM users")
            mock_session.commit.assert_called_once()


# AS( inside string literals must not confuse CTE detection


class TestCTEStringLiteralAS:
    def test_as_paren_inside_string_does_not_bypass(self):
        """'AS (' inside a string literal must not be treated as a CTE body."""
        tool = _make_tool(allow_dml=False)
        with pytest.raises(ValueError, match="read-only mode"):
            tool._validate_query(
                "WITH cte AS (SELECT 'AS (' FROM t) DELETE FROM users"
            )

    def test_as_paren_inside_string_read_only_ok(self):
        """Read-only CTE with 'AS (' in a string should be allowed."""
        tool = _make_tool(allow_dml=False)
        tool._validate_query(
            "WITH cte AS (SELECT 'AS (' FROM t) SELECT * FROM cte"
        )


# Unknown command after CTE should be blocked


class TestCTEUnknownCommand:
    def test_unknown_command_after_cte_blocked(self):
        """WITH cte AS (SELECT 1) FOOBAR should be blocked as unknown."""
        tool = _make_tool(allow_dml=False)
        with pytest.raises(ValueError, match="unrecognised"):
            tool._validate_query("WITH cte AS (SELECT 1) FOOBAR")


# SQL comment injection bypass tests


class TestCTENamedWindow:
    """``WINDOW w AS (...)`` looks like a CTE definition but is not one."""

    @pytest.mark.parametrize(
        "query",
        [
            "WITH c AS (SELECT 1 AS a) SELECT a, SUM(a) OVER w AS t FROM c "
            "WINDOW w AS (ORDER BY a) ORDER BY a",
            "WITH c AS (SELECT a, SUM(a) OVER w AS t FROM (SELECT 1 AS a) "
            "WINDOW w AS (ORDER BY a)) SELECT a, t FROM c",
            "WITH b AS (SELECT 1 AS a), c AS (SELECT a FROM b) "
            "SELECT a, SUM(a) OVER w AS t FROM c WINDOW w AS (ORDER BY a) LIMIT 5",
        ],
        ids=["main_query", "cte_body", "several_ctes"],
    )
    def test_read_runs_in_read_only_mode(self, query: str):
        assert _make_tool()._run(query) == [{"a": 1, "t": 1}]

    def test_write_before_window_blocked(self):
        with pytest.raises(ValueError, match="'INSERT' statement after a CTE"):
            _make_tool()._validate_query(
                "WITH c AS (SELECT 1 AS a) INSERT INTO t "
                "SELECT SUM(a) OVER w FROM c WINDOW w AS (ORDER BY a)"
            )

    @pytest.mark.parametrize(
        "query",
        [
            "WITH c AS (SELECT 1 AS a) INSERT INTO t "
            "SELECT SUM(a) OVER w FROM c WINDOW w AS (ORDER BY a)",
            "WITH c AS (WITH b AS (SELECT 1 AS a) SELECT a FROM b) "
            "INSERT INTO t SELECT a FROM c",
            "WITH RECURSIVE c AS (SELECT 1 AS a UNION ALL SELECT a + 1 FROM c "
            "WHERE a < 3) SEARCH BREADTH FIRST BY a SET ord "
            "INSERT INTO t SELECT SUM(a) OVER w FROM c WINDOW w AS (ORDER BY a)",
        ],
        ids=["named_window", "nested_cte", "search_and_named_window"],
    )
    def test_write_is_committed(self, query: str):
        tool = _make_tool(allow_dml=True)
        session = MagicMock()
        session.execute.return_value.returns_rows = False

        with (
            patch(f"{MODULE}.create_engine"),
            patch(f"{MODULE}.sessionmaker", return_value=lambda: session),
        ):
            tool.execute_sql(query)

        session.commit.assert_called_once()


class TestCTESearchAndCycle:
    """PostgreSQL allows SEARCH and CYCLE clauses after a recursive CTE's body."""

    CTE = (
        "WITH RECURSIVE c(a, b) AS "
        "(SELECT 1, 1 UNION ALL SELECT a + 1, b FROM c WHERE a < 3) "
    )
    WINDOW = "SELECT SUM(a) OVER w FROM c WINDOW w AS (ORDER BY a)"
    CLAUSES = pytest.mark.parametrize(
        "clause",
        [
            "SEARCH BREADTH FIRST BY a SET ord",
            "SEARCH DEPTH FIRST BY a, b SET ord",
            "CYCLE a, b SET is_cycle USING path",
            "CYCLE a SET is_cycle TO 'Y' DEFAULT 'N' USING path",
            'SEARCH DEPTH FIRST BY "a" SET ord CYCLE a SET is_cycle USING path',
        ],
        ids=["search", "search_columns", "cycle", "cycle_values", "both"],
    )

    @CLAUSES
    @pytest.mark.parametrize("next_cte", ["", ", d AS (SELECT 1)"])
    def test_main_query_is_found(self, clause: str, next_cte: str):
        main = f"INSERT INTO t {self.WINDOW}"
        query = f"{self.CTE}{clause}{next_cte} {main}"
        assert _extract_main_query_after_cte(query) == main

    @CLAUSES
    def test_read_allowed_and_write_blocked(self, clause: str):
        tool = _make_tool()
        tool._validate_query(f"{self.CTE}{clause} {self.WINDOW} ORDER BY 1")
        with pytest.raises(ValueError, match="'INSERT' statement after a CTE"):
            tool._validate_query(f"{self.CTE}{clause} INSERT INTO t {self.WINDOW}")


class TestSQLCommentInjection:
    """Read-only mode refuses commented statements instead of stripping comments."""

    @pytest.mark.parametrize(
        "query",
        [
            "/* SELECT */ DELETE FROM users",
            "-- comment\nDELETE FROM users",
            "WITH d AS (/* read */ DELETE FROM users) SELECT 1",
            "WITH d AS (\n-- safe\nDELETE FROM users\n) SELECT 1",
            "WITH cte AS (SELECT 1) /* read */ DELETE FROM users",
            "WITH d AS /* x */ (DELETE FROM users) SELECT 1",
            "/* plan */ EXPLAIN ANALYZE DELETE FROM users",
            "EXPLAIN /* plan */ ANALYZE DELETE FROM users",
            "/*!50000 DROP TABLE users */ SELECT 1",
            "/*M!100000 DROP TABLE users */ SELECT 1",
            # Comment markers inside identifiers or dollar quotes: a stripper
            # that missed these quoting rules truncated the statement here.
            'WITH "a--" AS (SELECT 1) DELETE FROM users',
            "WITH `a--` AS (SELECT 1) DELETE FROM users",
            "WITH x AS (SELECT $$--$$) DELETE FROM users",
            'WITH "a/*" AS (SELECT 1) DELETE FROM users WHERE "*/" = 1',
            # A quote inside an identifier must not hide a real comment.
            'WITH "q\'" AS (SELECT 1 --\') SELECT 1\n) DELETE FROM users',
        ],
    )
    def test_commented_statement_is_blocked(self, query):
        tool = _make_tool(allow_dml=False)
        with pytest.raises(ValueError, match="query containing SQL comments"):
            tool._validate_query(query)

    @pytest.mark.parametrize(
        "query",
        ["/* get data */ SELECT * FROM users", "-- fetch\nSELECT 1"],
    )
    def test_commented_read_query_is_also_blocked(self, query):
        tool = _make_tool(allow_dml=False)
        with pytest.raises(ValueError, match="Remove the comments and retry"):
            tool._validate_query(query)

    def test_comment_markers_inside_string_literals_are_also_blocked(self):
        """Literal-aware scanning disagreed with identifier quoting; refuse instead."""
        tool = _make_tool(allow_dml=False)
        with pytest.raises(ValueError, match="query containing SQL comments"):
            tool._validate_query("SELECT 'a -- b' AS v")

    def test_hash_comment_is_blocked_on_mysql(self):
        tool = _make_tool(allow_dml=False)
        tool.db_uri = "mysql+pymysql://user@localhost/db"
        with pytest.raises(ValueError, match="query containing SQL comments"):
            tool._validate_query("WITH a AS (SELECT 1 #) SELECT 1\n) DELETE FROM users")

    def test_hash_is_an_operator_on_postgres(self):
        tool = _make_tool(allow_dml=False)
        tool.db_uri = "postgresql://user@localhost/db"
        tool._validate_query("SELECT data #> '{a,b}' FROM docs")

    def test_comments_are_allowed_when_dml_is_allowed(self):
        tool = _make_tool(allow_dml=True)
        tool._validate_query("-- note\nSELECT 1")

    def test_commented_write_is_committed_when_dml_is_allowed(self, tmp_path):
        """DELETE/**/FROM is a DELETE, so allow_dml=True must commit it."""
        uri = f"sqlite:///{tmp_path / 'items.db'}"
        engine = create_engine(uri)
        with engine.connect() as conn:
            conn.execute(text("CREATE TABLE items (id INTEGER PRIMARY KEY)"))
            conn.execute(text("INSERT INTO items VALUES (1)"))
            conn.commit()
        tool = _make_tool(allow_dml=True)
        tool.db_uri = uri

        tool.execute_sql("DELETE/**/FROM items")

        with engine.connect() as conn:
            assert conn.execute(text("SELECT id FROM items")).fetchall() == []


def _file_tool(path, **kwargs) -> NL2SQLTool:
    """Return a tool on a SQLite file holding three users."""
    uri = f"sqlite:///{path}"
    engine = create_engine(uri)
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE users (id INTEGER)"))
        conn.execute(text("INSERT INTO users VALUES (1), (2), (3)"))
    engine.dispose()
    with patch.object(NL2SQLTool, "_fetch_available_tables", return_value=[]):
        return NL2SQLTool(db_uri=uri, **kwargs)


def _user_ids(tool: NL2SQLTool) -> list[int]:
    engine = create_engine(tool.db_uri)
    with engine.connect() as conn:
        ids = [row[0] for row in conn.execute(text("SELECT id FROM users"))]
    engine.dispose()
    return ids


def _tool_for(db_uri: str) -> NL2SQLTool:
    tool = _make_tool()
    tool.db_uri = db_uri
    return tool


class TestDatabaseRefusesWrites:
    """The database refuses writes even when the text check is not involved."""

    @pytest.mark.parametrize(
        "query",
        [
            "DELETE FROM users",
            "WITH d AS MATERIALIZED (SELECT 1) DELETE FROM users",
            "UPDATE users SET id = 0",
            "CREATE TABLE other (id INTEGER)",
            "DROP TABLE users",
        ],
    )
    def test_sqlite_refuses_writes(self, tmp_path, query):
        tool = _file_tool(tmp_path / "users.db")
        with pytest.raises(OperationalError, match="readonly database"):
            tool.execute_sql(query)
        assert _user_ids(tool) == [1, 2, 3]

    def test_sqlite_still_reads(self, tmp_path):
        tool = _file_tool(tmp_path / "users.db")
        assert tool.run("SELECT count(*) AS n FROM users") == [{"n": 3}]

    def test_sqlite_writes_when_dml_is_allowed(self, tmp_path):
        tool = _file_tool(tmp_path / "users.db", allow_dml=True)
        tool.run("WITH d AS MATERIALIZED (SELECT 1) DELETE FROM users WHERE id = 1")
        assert _user_ids(tool) == [2, 3]

    @pytest.mark.parametrize("allow_dml", [False, True])
    def test_postgresql_connections_are_read_only(self, allow_dml):
        """The option SQLAlchemy turns into a read-only PostgreSQL transaction."""
        engines = []

        def recording_create_engine(*args, **kwargs):
            engines.append(create_engine(*args, **kwargs))
            return engines[-1]

        tool = _make_tool(allow_dml=allow_dml)
        with patch(f"{MODULE}.create_engine", recording_create_engine):
            tool.execute_sql("SELECT 1")
        options = engines[0].get_execution_options()
        assert options["postgresql_readonly"] is not allow_dml


class _FakeMySQL:
    """A session that records statements and can refuse the read-only one."""

    def __init__(self, error_code: int | None = None):
        self.statements: list[str] = []
        self.error_code = error_code

    def connection(self):
        return self

    def execute(self, statement, params=None):
        sql = str(statement)
        if sql.startswith("START") and self.error_code:
            raise OperationalError(sql, {}, Exception(self.error_code, "refused"))
        self.statements.append(sql)
        return MagicMock(returns_rows=False)

    def rollback(self):
        pass

    def close(self):
        pass


@pytest.mark.parametrize("scheme", ["mysql+pymysql", "mariadb+mysqldb"])
class TestMySQLReadOnlyTransaction:
    def _run(self, scheme, session, allow_dml=False):
        tool = _tool_for(f"{scheme}://localhost/db")
        tool.allow_dml = allow_dml
        with (
            patch(f"{MODULE}.create_engine"),
            patch(f"{MODULE}.sessionmaker", return_value=lambda: session),
        ):
            tool.execute_sql("SELECT 1")

    def test_starts_before_the_query(self, scheme):
        session = _FakeMySQL()
        self._run(scheme, session)
        assert session.statements == ["START TRANSACTION READ ONLY", "SELECT 1"]

    def test_is_not_used_when_dml_is_allowed(self, scheme):
        session = _FakeMySQL()
        self._run(scheme, session, allow_dml=True)
        assert session.statements == ["SELECT 1"]

    def test_a_database_without_them_still_reads_with_a_warning(self, scheme, caplog):
        session = _FakeMySQL(error_code=1235)
        self._run(scheme, session)
        assert session.statements == ["SELECT 1"]
        assert "no read-only transactions" in caplog.text

    def test_any_other_failure_stops_the_query(self, scheme):
        session = _FakeMySQL(error_code=2013)
        with pytest.raises(OperationalError, match="refused"):
            self._run(scheme, session)
        assert session.statements == []


class TestHiddenWrites:
    """Writes that do not start the statement, on databases of every kind."""

    @pytest.mark.parametrize(
        ("db_uri", "query", "found"),
        [
            (
                "snowflake://x",
                "WITH d AS MATERIALIZED (DELETE FROM users RETURNING id) SELECT 1",
                "DELETE",
            ),
            (
                "snowflake://x",
                "WITH d AS NOT MATERIALIZED (SELECT 1) DELETE FROM users",
                "DELETE",
            ),
            (
                "snowflake://x",
                "WITH a AS (SELECT 1) UPDATE users SET id = "
                "(WITH b AS (SELECT 1) SELECT 1)",
                "UPDATE",
            ),
            ("postgresql://x", "EXPLAIN (ANALYZE true) DELETE FROM users", "DELETE"),
            (
                "postgresql://x",
                "EXPLAIN (VERBOSE, ANALYZE on) DELETE FROM users",
                "DELETE",
            ),
            ("postgresql://x", "SELECT * INTO copied FROM users", "INTO"),
            ("postgresql://x", "EXPLAIN ANALYZE SELECT 1 INTO copied", "INTO"),
            ("mysql://x", "DESC ANALYZE DELETE FROM users", "DELETE"),
            ("mysql://x", "SELECT * FROM users INTO OUTFILE '/tmp/x'", "INTO"),
            ("mysql://x", r"SELECT 'a\'' INTO OUTFILE '/tmp/x'", "INTO"),
            ("mssql+pyodbc://x", "SELECT 1 DROP TABLE users", "DROP"),
            ("mssql+pyodbc://x", "SELECT 1 EXEC('DROP TABLE users')", "EXEC"),
            ("mssql+pyodbc://x", "SELECT 'a' DELETE users", "DELETE"),
            ("mssql+pyodbc://x", "SELECT 1 DISABLE TRIGGER ALL ON t", "TRIGGER"),
            ("mssql+pyodbc://x", "SELECT 1 UPDATETEXT t.a @p 0 0 'x'", "UPDATETEXT"),
            ("mssql+pyodbc://x", "SELECT 1 WRITETEXT t.a @p 'x'", "WRITETEXT"),
            ("mssql+pyodbc://x", "SELECT 1 RECONFIGURE", "RECONFIGURE"),
            (
                "mssql+pyodbc://x",
                "SELECT * FROM OPENQUERY(s, 'DELETE FROM users')",
                "OPENQUERY",
            ),
            (
                "mssql+pyodbc://x",
                "SELECT * FROM OPENROWSET('p', 'c', 'DELETE FROM users')",
                "OPENROWSET",
            ),
            (
                "mssql+pyodbc://x",
                "SELECT * FROM OPENDATASOURCE('p', 'c').db.dbo.users",
                "OPENDATASOURCE",
            ),
            (
                "postgresql://x",
                "SELECT dblink_exec('dbname=b', 'DELETE FROM users')",
                "dblink_exec",
            ),
            (
                "postgresql+psycopg://x",
                'SELECT * FROM public."dblink" ('
                "'dbname=b', 'DELETE FROM users') AS t(a int)",
                "dblink",
            ),
            (
                "redshift+psycopg2://x",
                "WITH d AS (SELECT DBLINK_SEND_QUERY ('c', 'x')) SELECT * FROM d",
                "DBLINK_SEND_QUERY",
            ),
            (
                "postgresql://x",
                """SELECT 1 AS "'", dblink_exec('dbname=b', 'x') AS "'" """,
                "dblink_exec",
            ),
            (
                "postgresql://x",
                r"""SELECT U&"dblink\005Fexec"('dbname=b', 'DELETE FROM users')""",
                "U&",
            ),
            (
                "postgresql://x",
                "SELECT query_to_xml('SELECT dblink' || '_exec(1)', true, false, '')",
                "query_to_xml",
            ),
            (
                "postgresql://x",
                "SELECT * FROM ts_stat('SELECT dblink' || '_exec(1)')",
                "ts_stat",
            ),
            (
                "postgresql://x",
                "SELECT ts_rewrite('a'::tsquery, 'SELECT dblink' || '_exec(1)')",
                "ts_rewrite",
            ),
        ],
    )
    def test_is_blocked(self, db_uri, query, found):
        with pytest.raises(ValueError, match=f"read-only mode and blocked.*'{found}'"):
            _tool_for(db_uri)._validate_query(query)

    @pytest.mark.parametrize(
        ("db_uri", "query"),
        [
            ("postgresql://x", "WITH d AS (SELECT 1 AS update) SELECT d.update FROM d"),
            ("postgresql://x", "WITH d AS MATERIALIZED (SELECT 1) SELECT * FROM d"),
            ("postgresql://x", "EXPLAIN (ANALYZE true) SELECT * FROM users"),
            ("postgresql://x", "EXPLAIN DELETE FROM users"),
            ("postgresql://x", "SELECT dblink_id FROM dblink_runs"),
            ("mysql://x", "WITH d AS (SELECT 1.5 AS n) SELECT TRUNCATE(n, 0) FROM d"),
            ("mysql://x", "DESCRIBE users"),
            ("mysql://x", "SELECT `into` FROM users"),
            ("mssql+pyodbc://x", "SELECT [update], \"drop\" FROM users"),
            ("mssql+pyodbc://x", "SELECT updated_at FROM users WHERE a = 'delete me'"),
            ("snowflake://x", "WITH d AS (SELECT 'it''s into' AS s) SELECT s FROM d"),
        ],
    )
    def test_reads_are_not_blocked(self, db_uri, query):
        _tool_for(db_uri)._validate_query(query)
