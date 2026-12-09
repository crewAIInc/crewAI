import importlib
from unittest.mock import MagicMock

import pytest
from crewai_tools.rag.source_content import SourceContent


@pytest.mark.parametrize(
    ("driver", "module_name", "class_name", "uri"),
    [
        (
            "pymysql",
            "mysql_loader",
            "MySQLLoader",
            "mysql://user:password@localhost/catalog",
        ),
        (
            "psycopg2",
            "postgres_loader",
            "PostgresLoader",
            "postgresql://user:password@localhost/catalog",
        ),
    ],
)
@pytest.mark.parametrize("rows", [[], [{"id": 1, "title": "entry"}]])
def test_database_loader_keeps_query_source(
    driver: str,
    module_name: str,
    class_name: str,
    uri: str,
    rows: list[dict[str, object]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip(driver)
    module = importlib.import_module("crewai_tools.rag.loaders." + module_name)
    connection = MagicMock()
    cursor = connection.cursor.return_value.__enter__.return_value
    cursor.fetchall.return_value = rows
    connect = MagicMock(return_value=connection)
    monkeypatch.setattr(module, "connect", connect)
    source = SourceContent("SELECT id, title FROM notes")

    result = getattr(module, class_name)().load(source, metadata={"db_uri": uri})

    assert result.source == source.source_ref
    assert result.metadata["source"] == source.source
    assert result.metadata["row_count"] == len(rows)
    assert result.doc_id
    cursor.execute.assert_called_once_with(source.source)
    connection.close.assert_called_once_with()
