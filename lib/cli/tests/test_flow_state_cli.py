from __future__ import annotations

from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import sqlite3

from click.testing import CliRunner
from crewai_cli import flow_state_cli
from crewai_cli.cli import crewai, flow_state, flow_states
import pytest


FLOW_UUID = "11111111-1111-4111-8111-111111111111"
OTHER_UUID = "22222222-2222-4222-8222-222222222222"

_SCHEMA = """
CREATE TABLE flow_states (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    flow_uuid TEXT NOT NULL,
    method_name TEXT NOT NULL,
    timestamp DATETIME NOT NULL,
    state_json TEXT NOT NULL
)
"""


def _create_store(
    path: Path, rows: list[tuple[str, str, str, str]] | None = None
) -> Path:
    """Write a flow_states store the way SQLiteFlowPersistence lays it out."""
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(_SCHEMA)
        conn.executemany(
            "INSERT INTO flow_states (flow_uuid, method_name, timestamp, state_json) "
            "VALUES (?, ?, ?, ?)",
            rows or [],
        )
    return path


@pytest.fixture
def store(tmp_path: Path) -> Path:
    return _create_store(
        tmp_path / "flow_states.db",
        [
            (
                FLOW_UUID,
                "draft",
                "2026-11-15T10:00:00+00:00",
                json.dumps({"id": FLOW_UUID, "topic": "café", "count": 1}),
            ),
            (
                OTHER_UUID,
                "review",
                "2026-11-15T10:05:00+00:00",
                json.dumps({"id": OTHER_UUID, "approved": None}),
            ),
        ],
    )


def _invoke(*args: str) -> tuple[int, str]:
    result = CliRunner().invoke(flow_state, list(args))
    return result.exit_code, result.output


def _invoke_db(db: Path | str, *args: str) -> tuple[int, str]:
    return _invoke("--db", str(db), *args)


def test_json_output_is_the_stored_record(store: Path) -> None:
    exit_code, output = _invoke_db(store, FLOW_UUID, "1", "--json")

    assert exit_code == 0
    assert json.loads(output) == {
        "storage": "flow_states",
        "db": str(store),
        "flow_uuid": FLOW_UUID,
        "record_id": 1,
        "method_name": "draft",
        "timestamp": "2026-11-15T10:00:00+00:00",
        "state": {"id": FLOW_UUID, "topic": "café", "count": 1},
    }


@pytest.fixture
def value_store(tmp_path: Path, value: object) -> Path:
    return _create_store(
        tmp_path / "flow_states.db",
        [
            (FLOW_UUID, "draft", "2026-11-15T10:00:00+00:00", '{"value": 0}'),
            (
                FLOW_UUID,
                "review",
                "2026-11-15T10:05:00+00:00",
                json.dumps({"value": value}),
            ),
        ],
    )


@pytest.mark.parametrize(
    "value, expected, warnings",
    [
        pytest.param(float("nan"), None, [("", "NaN")], id="nan"),
        pytest.param(float("inf"), None, [("", "Infinity")], id="positive-infinity"),
        pytest.param(-float("inf"), None, [("", "-Infinity")], id="negative-infinity"),
        pytest.param(
            {"nested": {"score": float("nan")}},
            {"nested": {"score": None}},
            [(".nested.score", "NaN")],
            id="nested-dict",
        ),
        pytest.param(
            [0, [float("inf")]], [0, [None]], [("[1][0]", "Infinity")], id="nested-list"
        ),
        pytest.param(
            {"a.b": [float("nan"), None, "NaN"], "x[0]": -float("inf")},
            {"a.b": [None, None, "NaN"], "x[0]": None},
            [('["a.b"][0]', "NaN"), ('["x[0]"]', "-Infinity")],
            id="multiple-values-and-literal-keys",
        ),
    ],
)
@pytest.mark.parametrize(
    "command, record_ids",
    [
        pytest.param("state", ("2",), id="state"),
        pytest.param("diff", ("2", "1"), id="diff-before"),
        pytest.param("diff", ("1", "2"), id="diff-after"),
    ],
)
def test_json_replaces_non_finite_state_values(
    value_store: Path,
    command: str,
    record_ids: tuple[str, ...],
    expected: object,
    warnings: list[tuple[str, str]],
) -> None:
    before = value_store.read_bytes()
    result = CliRunner().invoke(
        crewai,
        ["flow", command, FLOW_UUID, *record_ids, "--db", str(value_store), "--json"],
        catch_exceptions=False,
    )

    assert result.exit_code == 0, result.output
    assert result.exception is None
    output = json.loads(result.stdout, parse_constant=_reject_json_constant)
    if command == "state":
        assert output["record_id"] == 2
        assert output["state"] == {"value": expected}
        path = "state.value"
    else:
        side = "before" if record_ids[0] == "2" else "after"
        other_side = "after" if side == "before" else "before"
        assert output[side]["record_id"] == 2
        assert output["identical"] is False
        assert output["changes"] == [
            {"path": ["value"], "kind": "changed", side: expected, other_side: 0}
        ]
        path = f"changes[0].{side}"
    assert result.stderr.splitlines() == [
        f"Warning: Replaced {token} at {path}{suffix} with null in JSON output."
        for suffix, token in warnings
    ]
    assert value_store.read_bytes() == before


def _reject_json_constant(token: str) -> None:
    pytest.fail(f"Unexpected non-JSON constant: {token}")


def test_flow_json_fallback_does_not_mutate_payload(
    capsys: pytest.CaptureFixture,
) -> None:
    payload = {"state": [float("nan"), {"score": float("inf")}]}
    original = json.dumps(payload)

    flow_state_cli._echo_flow_json(payload)

    assert json.dumps(payload) == original
    assert (
        capsys.readouterr().out
        == '{\n  "state": [\n    null,\n    {\n      "score": null\n    }\n  ]\n}\n'
    )


def test_flow_json_skips_fallback_for_valid_payload(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    def unexpected_walk(*args: object) -> None:
        pytest.fail("Valid output should not use the fallback")

    monkeypatch.setattr(
        flow_state_cli, "_replace_non_finite", unexpected_walk, raising=False
    )
    payload = {"state": [1, None, "NaN"]}

    flow_state_cli._echo_flow_json(payload)

    captured = capsys.readouterr()
    assert captured.out == json.dumps(payload, indent=2, allow_nan=False) + "\n"
    assert captured.err == ""


@pytest.mark.parametrize(
    "failure", [TypeError("unsupported object"), ValueError("unrelated error")]
)
def test_flow_json_reports_unrelated_serialization_failure(
    failure: Exception, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    def fail(*args: object, **kwargs: object) -> str:
        raise failure

    monkeypatch.setattr(flow_state_cli.json, "dumps", fail)
    flow_state_cli._echo_flow_json({"state": [1]})

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == f"Error: Cannot write Flow JSON: {failure}\n"


@pytest.mark.parametrize("value", [17, 3.5, None, "NaN or Infinity"])
@pytest.mark.parametrize("command", ["state", "diff"])
def test_json_preserves_valid_state_values(
    value_store: Path, value: object, command: str
) -> None:
    record_ids = ["2"] if command == "state" else ["1", "2"]
    result = CliRunner().invoke(
        crewai,
        ["flow", command, FLOW_UUID, *record_ids, "--db", str(value_store), "--json"],
    )

    assert result.exit_code == 0, result.output
    assert result.stderr == ""
    output = json.loads(result.stdout, parse_constant=_reject_json_constant)
    common = {
        "storage": "flow_states",
        "db": str(value_store),
        "flow_uuid": FLOW_UUID,
    }
    review = {
        "record_id": 2,
        "method_name": "review",
        "timestamp": "2026-11-15T10:05:00+00:00",
    }
    if command == "state":
        assert output == {**common, **review, "state": {"value": value}}
    else:
        assert output == {
            **common,
            "before": {
                "record_id": 1,
                "method_name": "draft",
                "timestamp": "2026-11-15T10:00:00+00:00",
            },
            "after": review,
            "identical": False,
            "changes": [
                {"path": ["value"], "kind": "changed", "before": 0, "after": value}
            ],
        }


@pytest.mark.parametrize("value", [float("nan")], ids=["nan"])
def test_json_diff_omits_unchanged_non_finite_values(value_store: Path) -> None:
    result = CliRunner().invoke(
        crewai,
        ["flow", "diff", FLOW_UUID, "2", "2", "--db", str(value_store), "--json"],
    )

    assert result.exit_code == 0, result.output
    assert result.stderr == ""
    output = json.loads(result.stdout, parse_constant=_reject_json_constant)
    assert output["identical"] is True
    assert output["changes"] == []


@pytest.mark.parametrize("value", [float("nan")], ids=["nan"])
@pytest.mark.parametrize(
    "command, record_ids, expected",
    [
        ("state", ("2",), '"value": NaN'),
        ("diff", ("1", "2"), "~ value: 0 -> NaN"),
    ],
)
def test_text_still_displays_non_finite_state_values(
    value_store: Path, command: str, record_ids: tuple[str, ...], expected: str
) -> None:
    result = CliRunner().invoke(
        crewai, ["flow", command, FLOW_UUID, *record_ids, "--db", str(value_store)]
    )

    assert result.exit_code == 0, result.output
    assert result.stderr == ""
    assert expected in result.stdout


def test_text_output_names_the_storage_kind_and_the_record(store: Path) -> None:
    exit_code, output = _invoke_db(store, OTHER_UUID, "2")

    assert exit_code == 0
    assert "flow state history (flow_states), not a checkpoint" in output
    assert f"Source:    {store}" in output
    assert f"Flow UUID: {OTHER_UUID}" in output
    assert "Record:    2" in output
    assert "Method:    review" in output
    assert "Time:      2026-11-15T10:05:00+00:00" in output
    assert '"approved": null' in output


def test_record_of_another_flow_is_not_shown(store: Path) -> None:
    exit_code, output = _invoke_db(store, FLOW_UUID, "2")

    assert exit_code == 1
    assert f"No state with record id 2 for flow {FLOW_UUID}" in output
    assert "approved" not in output


def test_unknown_record_id_fails(store: Path) -> None:
    exit_code, output = _invoke_db(store, FLOW_UUID, "99", "--json")

    assert exit_code == 1
    assert "No state with record id 99" in output


def test_empty_store_reports_no_state(tmp_path: Path) -> None:
    store = _create_store(tmp_path / "empty.db")

    exit_code, output = _invoke_db(store, FLOW_UUID, "1")

    assert exit_code == 1
    assert "No state with record id 1" in output


def test_missing_database_is_not_created(tmp_path: Path) -> None:
    missing = tmp_path / "missing.db"

    exit_code, output = _invoke_db(missing, FLOW_UUID, "1")

    assert exit_code == 1
    assert f"Flow state database not found: {missing}" in output
    assert list(tmp_path.iterdir()) == []


def test_file_that_is_not_sqlite_is_rejected(tmp_path: Path) -> None:
    text_file = tmp_path / "notes.db"
    text_file.write_text("not a database", encoding="utf-8")

    exit_code, output = _invoke_db(text_file, FLOW_UUID, "1")

    assert exit_code == 1
    assert f"Not a SQLite database: {text_file}" in output


def test_sqlite_file_without_flow_states_is_unsupported(tmp_path: Path) -> None:
    other = tmp_path / "checkpoints.db"
    with closing(sqlite3.connect(other)) as conn, conn:
        conn.execute("CREATE TABLE checkpoints (id TEXT PRIMARY KEY, data BLOB)")

    exit_code, output = _invoke_db(other, FLOW_UUID, "1")

    assert exit_code == 1
    assert f"Unsupported flow state database {other}" in output
    assert "flow_states" in output


@pytest.mark.parametrize("state_json", ["[1, 2]", '"text"', "{broken"])
def test_state_that_is_not_a_json_object_is_rejected(
    tmp_path: Path, state_json: str
) -> None:
    store = _create_store(
        tmp_path / "flow_states.db",
        [(FLOW_UUID, "draft", "2026-11-15T10:00:00+00:00", state_json)],
    )

    exit_code, output = _invoke_db(store, FLOW_UUID, "1", "--json")

    assert exit_code == 1
    assert "Record 1 does not hold" in output


@pytest.mark.parametrize("record_id", ["0", "-1", "abc", "1.5"])
def test_invalid_record_id_is_a_usage_error(store: Path, record_id: str) -> None:
    exit_code, output = _invoke_db(store, FLOW_UUID, "--", record_id)

    assert exit_code == 2
    assert "RECORD_ID" in output


def test_inspection_leaves_the_store_untouched(store: Path) -> None:
    before_bytes = store.read_bytes()
    before_files = sorted(path.name for path in store.parent.iterdir())

    for args in (
        (FLOW_UUID, "1"),
        (FLOW_UUID, "1", "--json"),
        (FLOW_UUID, "99"),
    ):
        _invoke_db(store, *args)

    assert store.read_bytes() == before_bytes
    assert sorted(path.name for path in store.parent.iterdir()) == before_files
    with closing(sqlite3.connect(store)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)


def test_state_still_in_the_write_ahead_log_is_shown(store: Path) -> None:
    """A flow that is still running keeps its newest states in the -wal file."""
    with closing(sqlite3.connect(store)) as writer:
        writer.execute(
            "INSERT INTO flow_states (flow_uuid, method_name, timestamp, state_json) "
            "VALUES (?, ?, ?, ?)",
            (FLOW_UUID, "publish", "2026-11-15T10:10:00+00:00", '{"count": 2}'),
        )
        writer.commit()
        before_files = sorted(path.name for path in store.parent.iterdir())

        exit_code, output = _invoke_db(store, FLOW_UUID, "3", "--json")

        assert before_files == [store.name, f"{store.name}-shm", f"{store.name}-wal"]
        assert sorted(path.name for path in store.parent.iterdir()) == before_files
    assert exit_code == 0
    assert json.loads(output)["state"] == {"count": 2}


def test_reads_a_store_written_by_sqlite_flow_persistence(tmp_path: Path) -> None:
    sqlite_persistence = pytest.importorskip("crewai.flow.persistence.sqlite")
    db_path = tmp_path / "flow_states.db"
    persistence = sqlite_persistence.SQLiteFlowPersistence(str(db_path))
    persistence.save_state(FLOW_UUID, "draft", {"id": FLOW_UUID, "count": 1})
    persistence.save_state(FLOW_UUID, "review", {"id": FLOW_UUID, "count": 2})

    exit_code, output = _invoke_db(db_path, FLOW_UUID, "2", "--json")

    assert exit_code == 0
    record = json.loads(output)
    assert record["method_name"] == "review"
    assert record["state"] == persistence.load_state_from_history(FLOW_UUID, 2)


@pytest.fixture
def default_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the default store at tmp_path the way appdirs would resolve it."""
    calls: list[tuple[str, str]] = []

    def fake_user_data_dir(app_name: str, app_author: str) -> str:
        calls.append((app_name, app_author))
        return str(tmp_path / "data" / app_author / app_name)

    monkeypatch.setenv("CREWAI_STORAGE_DIR", "my_project")
    monkeypatch.setattr("crewai_core.paths.appdirs.user_data_dir", fake_user_data_dir)
    return tmp_path / "data" / "CrewAI" / "my_project"


def test_db_defaults_to_the_sqlite_flow_persistence_store(
    default_data_dir: Path,
) -> None:
    default_data_dir.mkdir(parents=True)
    store = _create_store(
        default_data_dir / "flow_states.db",
        [(FLOW_UUID, "draft", "2026-11-15T10:00:00+00:00", '{"count": 1}')],
    )

    exit_code, output = _invoke(FLOW_UUID, "1", "--json")

    assert exit_code == 0
    record = json.loads(output)
    assert record["db"] == str(store)
    assert record["state"] == {"count": 1}


def test_missing_default_store_names_the_path_and_creates_nothing(
    default_data_dir: Path,
) -> None:
    exit_code, output = _invoke(FLOW_UUID, "1")

    assert exit_code == 1
    expected = default_data_dir / "flow_states.db"
    assert f"Flow state database not found: {expected}" in output
    assert "pass --db" in output
    assert not default_data_dir.exists()
    assert not default_data_dir.parent.exists()


def test_default_matches_sqlite_flow_persistence(default_data_dir: Path) -> None:
    sqlite_persistence = pytest.importorskip("crewai.flow.persistence.sqlite")
    persistence = sqlite_persistence.SQLiteFlowPersistence()
    persistence.save_state(FLOW_UUID, "draft", {"id": FLOW_UUID, "count": 1})

    exit_code, output = _invoke(FLOW_UUID, "1", "--json")

    assert exit_code == 0
    assert json.loads(output)["db"] == persistence.db_path


# --- crewai flow states -------------------------------------------------------


@pytest.fixture
def history_store(tmp_path: Path) -> Path:
    """Four saved states: three for FLOW_UUID, with one for OTHER_UUID between."""
    return _create_store(
        tmp_path / "flow_states.db",
        [
            (FLOW_UUID, "start", "2026-11-15T10:00:00+00:00", '{"step": 1}'),
            (OTHER_UUID, "review", "2026-11-15T10:01:00+00:00", '{"step": 1}'),
            (FLOW_UUID, "research", "2026-11-15T10:02:00+00:00", '{"step": 2}'),
            (FLOW_UUID, "write_draft", "2026-11-15T10:03:00+00:00", '{"step": 3}'),
        ],
    )


def _list(*args: str) -> tuple[int, str]:
    result = CliRunner().invoke(flow_states, list(args))
    return result.exit_code, result.output


def _list_db(db: Path | str, *args: str) -> tuple[int, str]:
    return _list("--db", str(db), *args)


def test_states_json_lists_only_this_flow_oldest_first(history_store: Path) -> None:
    exit_code, output = _list_db(history_store, FLOW_UUID, "--json")

    assert exit_code == 0
    assert json.loads(output) == {
        "storage": "flow_states",
        "db": str(history_store),
        "flow_uuid": FLOW_UUID,
        "limit": 50,
        "offset": 0,
        "records": [
            {
                "record_id": 1,
                "method_name": "start",
                "timestamp": "2026-11-15T10:00:00+00:00",
            },
            {
                "record_id": 3,
                "method_name": "research",
                "timestamp": "2026-11-15T10:02:00+00:00",
            },
            {
                "record_id": 4,
                "method_name": "write_draft",
                "timestamp": "2026-11-15T10:03:00+00:00",
            },
        ],
    }


def test_states_text_is_a_table_without_the_state(history_store: Path) -> None:
    exit_code, output = _list_db(history_store, FLOW_UUID)

    assert exit_code == 0
    assert "flow state history (flow_states), not a checkpoint" in output
    assert f"Source:    {history_store}" in output
    assert f"Flow UUID: {FLOW_UUID}" in output
    assert "States:    3 shown (offset 0, limit 50)" in output
    assert "Record  Method       Time" in output
    assert "     1  start        2026-11-15T10:00:00+00:00" in output
    assert "     4  write_draft  2026-11-15T10:03:00+00:00" in output
    assert "review" not in output
    assert "step" not in output
    assert f"Show one: crewai flow state {FLOW_UUID} RECORD_ID" in output
    assert "More may follow" not in output


def test_states_limit_and_offset_page_through_the_history(
    history_store: Path,
) -> None:
    pages = [
        json.loads(
            _list_db(history_store, FLOW_UUID, "--limit", "2", *args, "--json")[1]
        )
        for args in ((), ("--offset", "2"))
    ]

    assert [[r["record_id"] for r in page["records"]] for page in pages] == [
        [1, 3],
        [4],
    ]
    assert [(page["limit"], page["offset"]) for page in pages] == [(2, 0), (2, 2)]


def test_a_full_page_points_to_the_next_offset(history_store: Path) -> None:
    exit_code, output = _list_db(
        history_store, FLOW_UUID, "--limit", "2", "--offset", "1"
    )

    assert exit_code == 0
    assert "States:    2 shown (offset 1, limit 2)" in output
    assert "More may follow: pass --offset 3 for the next page." in output


def test_a_flow_with_no_states_is_not_an_error(history_store: Path) -> None:
    unknown = "33333333-3333-4333-8333-333333333333"

    exit_code, output = _list_db(history_store, unknown)
    json_code, json_output = _list_db(history_store, unknown, "--json")

    assert exit_code == 0
    assert "No saved states for this flow." in output
    assert json_code == 0
    assert json.loads(json_output)["records"] == []


def test_an_offset_past_the_end_says_so(history_store: Path) -> None:
    exit_code, output = _list_db(history_store, FLOW_UUID, "--offset", "3")

    assert exit_code == 0
    assert "No saved states after the first 3." in output


@pytest.mark.parametrize(
    "args",
    [
        ("--limit", "0"),
        ("--limit", "1001"),
        ("--limit", "ten"),
        ("--offset", "-1"),
        ("--offset", str(2**63)),
    ],
)
def test_states_rejects_out_of_range_paging(
    history_store: Path, args: tuple[str, str]
) -> None:
    exit_code, output = _list_db(history_store, FLOW_UUID, *args)

    assert exit_code == 2
    assert args[0] in output


def test_states_missing_database_is_not_created(tmp_path: Path) -> None:
    missing = tmp_path / "missing.db"

    exit_code, output = _list_db(missing, FLOW_UUID)

    assert exit_code == 1
    assert f"Flow state database not found: {missing}" in output
    assert not missing.exists()


def test_states_rejects_a_file_that_is_not_sqlite(tmp_path: Path) -> None:
    not_sqlite = tmp_path / "notes.db"
    not_sqlite.write_text("not a database")

    exit_code, output = _list_db(not_sqlite, FLOW_UUID)

    assert exit_code == 1
    assert f"Not a SQLite database: {not_sqlite}" in output


def test_states_sqlite_file_without_flow_states_is_unsupported(
    tmp_path: Path,
) -> None:
    other = tmp_path / "other.db"
    with closing(sqlite3.connect(other)) as conn, conn:
        conn.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY)")

    exit_code, output = _list_db(other, FLOW_UUID)

    assert exit_code == 1
    assert f"Unsupported flow state database {other}" in output
    assert "flow_states" in output


def test_listing_leaves_the_store_untouched(history_store: Path) -> None:
    before_bytes = history_store.read_bytes()
    before_files = sorted(path.name for path in history_store.parent.iterdir())

    for args in (
        (FLOW_UUID,),
        (FLOW_UUID, "--json"),
        (FLOW_UUID, "--limit", "1", "--offset", "5"),
    ):
        _list_db(history_store, *args)

    assert history_store.read_bytes() == before_bytes
    assert sorted(path.name for path in history_store.parent.iterdir()) == before_files
    with closing(sqlite3.connect(history_store)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)


def test_states_still_in_the_write_ahead_log_are_listed(history_store: Path) -> None:
    with closing(sqlite3.connect(history_store)) as writer:
        writer.execute(
            "INSERT INTO flow_states (flow_uuid, method_name, timestamp, state_json) "
            "VALUES (?, ?, ?, ?)",
            (FLOW_UUID, "publish", "2026-11-15T10:10:00+00:00", '{"step": 4}'),
        )
        writer.commit()
        before_files = sorted(path.name for path in history_store.parent.iterdir())

        exit_code, output = _list_db(history_store, FLOW_UUID, "--json")

        assert sorted(path.name for path in history_store.parent.iterdir()) == (
            before_files
        )
    assert exit_code == 0
    assert json.loads(output)["records"][-1]["method_name"] == "publish"


def test_states_db_defaults_to_the_sqlite_flow_persistence_store(
    default_data_dir: Path,
) -> None:
    default_data_dir.mkdir(parents=True)
    store = _create_store(
        default_data_dir / "flow_states.db",
        [(FLOW_UUID, "start", "2026-11-15T10:00:00+00:00", '{"step": 1}')],
    )

    exit_code, output = _list(FLOW_UUID, "--json")

    assert exit_code == 0
    listing = json.loads(output)
    assert listing["db"] == str(store)
    assert [r["record_id"] for r in listing["records"]] == [1]


def test_states_missing_default_store_creates_nothing(
    default_data_dir: Path,
) -> None:
    exit_code, output = _list(FLOW_UUID)

    assert exit_code == 1
    assert "pass --db" in output
    assert not default_data_dir.parent.exists()


@pytest.mark.parametrize(("limit", "offset"), [(50, 0), (2, 0), (2, 2), (1, 9)])
def test_states_match_list_state_history(
    tmp_path: Path, limit: int, offset: int
) -> None:
    """The listing returns what SQLiteFlowPersistence.list_state_history does."""
    sqlite_persistence = pytest.importorskip("crewai.flow.persistence.sqlite")
    persistence = sqlite_persistence.SQLiteFlowPersistence(
        str(tmp_path / "flow_states.db")
    )
    # Older releases wrote naive UTC timestamps; both sides must read it as UTC.
    with closing(sqlite3.connect(persistence.db_path)) as conn, conn:
        conn.execute(
            "INSERT INTO flow_states (flow_uuid, method_name, timestamp, state_json) "
            "VALUES (?, ?, ?, ?)",
            (FLOW_UUID, "legacy", "2026-11-15T09:59:00.123456", '{"step": 0}'),
        )
    for method in ("start", "research", "write_draft", "review", "publish"):
        persistence.save_state(FLOW_UUID, method, {"id": FLOW_UUID, "step": method})
    persistence.save_state(OTHER_UUID, "start", {"id": OTHER_UUID})

    exit_code, output = _list_db(
        persistence.db_path,
        FLOW_UUID,
        "--limit",
        str(limit),
        "--offset",
        str(offset),
        "--json",
    )

    assert exit_code == 0
    expected = persistence.list_state_history(FLOW_UUID, limit=limit, offset=offset)
    listed = json.loads(output)["records"]
    assert [(r["record_id"], r["method_name"]) for r in listed] == [
        (record.id, record.method_name) for record in expected
    ]
    assert [datetime.fromisoformat(r["timestamp"]) for r in listed] == [
        record.timestamp for record in expected
    ]
