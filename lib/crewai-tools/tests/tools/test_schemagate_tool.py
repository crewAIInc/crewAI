"""Tests for SchemagateTool.

They run the real ``schemagate`` package against its bundled demo schema and a
small SQLite file: no network, no model call and no API key.
"""

from importlib.metadata import requires
import sqlite3
import subprocess
import sys

from crewai.tools import ToolFailure
import crewai_tools
from crewai_tools import SchemagateTool
from crewai_tools.generate_tool_specs import ToolSpecExtractor
from crewai_tools.tools.schemagate_tool.schemagate_tool import (
    NOTHING_VISIBLE,
    SchemagateToolSchema,
)
import pytest


RESTRICT = {"hr_compensation": ["payroll"]}
SALARY_QUESTION = "What is each employee's salary?"


def demo_tool(**kwargs) -> SchemagateTool:
    pytest.importorskip("schemagate", reason="crewai-tools[schemagate]")
    return SchemagateTool(database_url="demo", restrict=RESTRICT, **kwargs)


@pytest.fixture
def shop_db(tmp_path) -> str:
    path = tmp_path / "shop.db"
    with sqlite3.connect(path) as db:
        db.executescript(
            """
            CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, city TEXT);
            CREATE TABLE orders (
                id INTEGER PRIMARY KEY,
                customer_id INTEGER REFERENCES customers(id),
                total REAL
            );
            CREATE TABLE payroll (employee TEXT, salary REAL);
            """
        )
    return f"sqlite:///{path.as_posix()}"


def test_returns_only_the_tables_the_question_needs() -> None:
    result = demo_tool().run(question="Which customers placed the most orders?")

    assert isinstance(result, str)
    assert "sales_order" in result
    assert "crm_customer" in result
    assert "hr_compensation" not in result


def test_restricted_table_is_hidden_without_the_role() -> None:
    result = demo_tool(subject="okta:analyst", roles=["analyst"]).run(
        question=SALARY_QUESTION
    )

    assert "hr_compensation" not in result


def test_restricted_table_is_shown_with_the_role() -> None:
    result = demo_tool(subject="okta:payroll-lead", roles=["payroll"]).run(
        question=SALARY_QUESTION
    )

    assert "hr_compensation" in result


def test_the_model_cannot_choose_who_it_is_asking_as() -> None:
    schema = SchemagateToolSchema.model_json_schema()

    assert list(schema["properties"]) == ["question"]
    assert schema["required"] == ["question"]
    with pytest.raises(ValueError):
        SchemagateToolSchema(question=SALARY_QUESTION, roles=["payroll"])


def test_same_words_when_nothing_is_visible(shop_db: str) -> None:
    pytest.importorskip("schemagate")
    tool = SchemagateTool(
        database_url=shop_db,
        restrict={"customers": ["sales"], "orders": ["sales"], "payroll": ["hr"]},
    )

    assert tool.run(question="Who earns the most?") == NOTHING_VISIBLE


def test_database_url_from_the_environment(
    shop_db: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("schemagate")
    monkeypatch.setenv("SCHEMAGATE_DATABASE_URL", shop_db)
    tool = SchemagateTool(restrict={"payroll": ["hr"]})

    result = tool.run(question="Total order value by customer city")

    assert "orders" in result
    assert "customers" in result
    assert "payroll" not in result


def test_catalog_is_built_once_and_reused(shop_db: str) -> None:
    pytest.importorskip("schemagate")
    tool = SchemagateTool(database_url=shop_db)

    tool.run(question="orders by customer")
    first = tool._catalog
    tool.run(question="customers by city")

    assert first is not None
    assert tool._catalog is first


def test_a_catalog_can_be_passed_in() -> None:
    schemagate = pytest.importorskip("schemagate")
    from schemagate.demo_schema import demo_catalog

    catalog = demo_catalog()
    tool = SchemagateTool(catalog=catalog)

    assert isinstance(catalog, schemagate.Catalog)
    assert "sales_order" in tool.run(question="How many orders were placed?")
    assert tool._catalog is catalog


def test_missing_database_url_is_a_tool_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("schemagate")
    monkeypatch.delenv("SCHEMAGATE_DATABASE_URL", raising=False)

    result = SchemagateTool()._run(question="How many orders?")

    assert isinstance(result, ToolFailure)
    assert result.code == "ValueError"
    assert "SCHEMAGATE_DATABASE_URL" in result.message


def test_unreachable_database_is_a_tool_failure(tmp_path) -> None:
    pytest.importorskip("schemagate")
    missing = tmp_path / "no" / "such" / "dir" / "x.db"

    result = SchemagateTool(database_url=f"sqlite:///{missing.as_posix()}")._run(
        question="How many orders?"
    )

    assert isinstance(result, ToolFailure)
    assert result.message.startswith("Schema selection failed:")


def test_schemagate_is_an_optional_extra() -> None:
    requirement = [r for r in requires("crewai-tools") or [] if r.startswith("schemagate")]

    assert requirement
    assert all("extra == 'schemagate'" in r.replace('"', "'") for r in requirement)


def test_missing_package_error_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "schemagate", None)

    with pytest.raises(ImportError, match=r"crewai-tools\[schemagate\]"):
        SchemagateTool(database_url="demo")


@pytest.mark.timeout(180)  # a fresh interpreter importing every tool is slow under load
def test_crewai_tools_imports_without_schemagate() -> None:
    code = (
        "import sys; sys.modules['schemagate'] = None; "
        "import crewai_tools; crewai_tools.SchemagateTool"
    )

    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert done.returncode == 0, done.stderr


def test_tool_is_exported_and_described_for_tool_specs() -> None:
    assert crewai_tools.tools.SchemagateTool is SchemagateTool
    assert "SchemagateTool" in crewai_tools.__all__
    assert "SchemagateTool" in crewai_tools.tools.__all__

    extractor = ToolSpecExtractor()
    extractor.extract_tool_info(SchemagateTool)
    (spec,) = extractor.tools_spec

    assert spec["package_dependencies"] == ["schemagate"]
    (env_var,) = spec["env_vars"]
    assert (env_var["name"], env_var["required"]) == ("SCHEMAGATE_DATABASE_URL", False)
    assert spec["run_params_schema"]["required"] == ["question"]
