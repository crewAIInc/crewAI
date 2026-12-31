"""Tests for the project_id used to link OSS usage to an enterprise account."""

import os
import uuid
from pathlib import Path

import pytest

from crewai_core.project import (
    get_or_create_project_id,
    get_project_id,
    parse_toml,
)


CREW_PYPROJECT = """\
[project]
name = "my_crew"
version = "0.1.0"
dependencies = ["crewai"]

[tool.crewai]
type = "crew"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
"""


@pytest.fixture
def pyproject(tmp_path):
    path = tmp_path / "pyproject.toml"
    path.write_text(CREW_PYPROJECT)
    return path


def test_returns_none_when_no_id_configured(pyproject):
    assert get_project_id(pyproject) is None


def test_mints_and_persists_an_id(pyproject):
    project_id = get_or_create_project_id(pyproject)

    assert uuid.UUID(project_id)
    assert get_project_id(pyproject) == project_id


def test_id_is_stable_across_calls(pyproject):
    first = get_or_create_project_id(pyproject)
    second = get_or_create_project_id(pyproject)

    assert first == second, "must not mint a second id"
    assert uuid.UUID(first)


def test_id_lands_in_the_tool_crewai_table(pyproject):
    project_id = get_or_create_project_id(pyproject)

    data = parse_toml(pyproject.read_text())
    assert data["tool"]["crewai"]["project_id"] == project_id
    assert data["tool"]["crewai"]["type"] == "crew", "existing keys must survive"


def test_other_tables_are_preserved(pyproject):
    get_or_create_project_id(pyproject)

    data = parse_toml(pyproject.read_text())
    assert data["project"]["name"] == "my_crew"
    assert data["project"]["dependencies"] == ["crewai"]
    assert data["build-system"]["build-backend"] == "hatchling.build"


def test_comments_and_formatting_are_preserved(tmp_path):
    """Raw-text editing rather than a TOML round-trip, so comments survive."""
    path = tmp_path / "pyproject.toml"
    path.write_text(
        '# top comment\n[project]\nname = "x"  # inline comment\n\n[tool.crewai]\ntype = "flow"\n'
    )

    get_or_create_project_id(path)

    content = path.read_text()
    assert "# top comment" in content
    assert "# inline comment" in content


@pytest.mark.parametrize(
    ("source", "label"),
    [
        ('[project]\nname = "x"\n\n[tool.crewai]\ntype = "crew"\n', "table then EOF"),
        ('[tool.crewai]\ntype = "crew"', "no trailing newline"),
        ('[project]\nname = "x"\n[tool.crewai]\n[other]\na = 1\n', "empty table"),
        (
            '[tool.crewai]\ntype = "crew"\n\n\n[build-system]\nrequires = []\n',
            "blank lines before next table",
        ),
    ],
)
def test_produces_valid_toml_for_varied_layouts(tmp_path, source, label):
    path = tmp_path / "pyproject.toml"
    path.write_text(source)

    project_id = get_or_create_project_id(path)

    assert project_id is not None, label
    data = parse_toml(path.read_text())
    assert data["tool"]["crewai"]["project_id"] == project_id, label


def test_id_does_not_leak_into_a_neighbouring_table(tmp_path):
    """The key must never land under [build-system]."""
    path = tmp_path / "pyproject.toml"
    path.write_text(
        '[tool.crewai]\ntype = "crew"\n\n[build-system]\nrequires = ["hatchling"]\n'
    )

    get_or_create_project_id(path)

    data = parse_toml(path.read_text())
    assert "project_id" in data["tool"]["crewai"]
    assert "project_id" not in data["build-system"]


def test_absent_tool_crewai_table_is_never_created(tmp_path):
    """Refuse to mint rather than rewrite a non-CrewAI project's pyproject.toml.

    `crewai run` in any directory that merely happens to have a pyproject.toml
    must not gain a [tool.crewai] table as a side effect.
    """
    path = tmp_path / "pyproject.toml"
    original = '[project]\nname = "unrelated"\n'
    path.write_text(original)

    assert get_or_create_project_id(path) is None
    assert path.read_text() == original, "unrelated project was modified"


def test_missing_file_is_not_an_error(tmp_path):
    assert get_or_create_project_id(tmp_path / "nope.toml") is None


def test_malformed_toml_is_not_an_error(tmp_path):
    path = tmp_path / "pyproject.toml"
    path.write_text("this is not [valid toml")

    assert get_project_id(path) is None


def test_read_only_file_is_not_an_error(pyproject):
    """A read-only checkout must not break the command that called this."""
    pyproject.chmod(0o444)
    try:
        project_id = get_or_create_project_id(pyproject)
    finally:
        pyproject.chmod(0o644)

    assert project_id is None


def test_get_project_id_never_creates_anything(pyproject):
    """Library code calls the read-only variant; it must not mutate the file."""
    before = pyproject.read_text()

    assert get_project_id(pyproject) is None

    assert pyproject.read_text() == before


@pytest.mark.parametrize("blank", ['""', "'   '", '"\\t"'])
def test_blank_or_whitespace_id_is_treated_as_absent(tmp_path, blank):
    """Whitespace is truthy in Python but is not an identity.

    Accepting it would propagate a useless value into login payloads and
    tracing context.
    """
    path = tmp_path / "pyproject.toml"
    path.write_text(f'[tool.crewai]\ntype = "crew"\nproject_id = {blank}\n')

    assert get_project_id(path) is None


def test_malformed_toml_is_never_written_to(tmp_path):
    """Appending to a file we cannot parse would corrupt it further."""
    path = tmp_path / "pyproject.toml"
    original = 'this is not [valid toml\nproject_id = "x'
    path.write_text(original)

    assert get_or_create_project_id(path) is None
    assert path.read_text() == original, "malformed file must be left untouched"


@pytest.mark.parametrize("blank", ['""', "''", '"   "', '"\\t\\t"'])
def test_blank_existing_id_is_replaced_not_duplicated(tmp_path, blank):
    """A blank id reads as absent; appending would make a duplicate key."""
    path = tmp_path / "pyproject.toml"
    path.write_text(f'[tool.crewai]\ntype = "crew"\nproject_id = {blank}\n')

    project_id = get_or_create_project_id(path)

    content = path.read_text()
    assert content.count("project_id") == 1, f"duplicate key: {content!r}"
    data = parse_toml(content)  # would raise on a duplicate key
    assert data["tool"]["crewai"]["project_id"] == project_id
    assert data["tool"]["crewai"]["type"] == "crew"
    assert uuid.UUID(project_id), "must mint a real id, not keep the blank one"


def test_non_string_existing_id_is_replaced(tmp_path):
    path = tmp_path / "pyproject.toml"
    path.write_text("[tool.crewai]\nproject_id = 42\n")

    project_id = get_or_create_project_id(path)

    data = parse_toml(path.read_text())
    assert data["tool"]["crewai"]["project_id"] == project_id
    assert isinstance(project_id, str)


@pytest.mark.parametrize(
    "header",
    [
        "[tool.crewai]  # crewai config",
        "[tool.crewai]# no space",
        "[tool.crewai]\t# tab then comment",
    ],
)
def test_table_header_with_trailing_comment_is_found(tmp_path, header):
    """A commented header is valid TOML; missing it appends a duplicate table."""
    path = tmp_path / "pyproject.toml"
    path.write_text(f'{header}\ntype = "crew"\n')

    project_id = get_or_create_project_id(path)

    content = path.read_text()
    assert content.count("[tool.crewai]") == 1, f"duplicate table: {content!r}"
    data = parse_toml(content)  # would raise on a redefined table
    assert data["tool"]["crewai"]["project_id"] == project_id
    assert data["tool"]["crewai"]["type"] == "crew"


def test_similar_table_names_are_not_matched(tmp_path):
    """[tool.crewai-extra] must not be mistaken for [tool.crewai]."""
    path = tmp_path / "pyproject.toml"
    path.write_text('[tool.crewai-extra]\nfoo = 1\n\n[tool.crewai]\ntype = "crew"\n')

    project_id = get_or_create_project_id(path)

    data = parse_toml(path.read_text())
    assert data["tool"]["crewai"]["project_id"] == project_id
    assert "project_id" not in data["tool"]["crewai-extra"]


def test_crlf_line_endings_are_preserved(tmp_path):
    """read_text/write_text would silently rewrite the whole file as LF."""
    path = tmp_path / "pyproject.toml"
    path.write_bytes(b'[project]\r\nname = "x"\r\n\r\n[tool.crewai]\r\ntype = "crew"\r\n')

    project_id = get_or_create_project_id(path)

    raw = path.read_bytes()
    assert b"\r\n" in raw
    assert raw.count(b"\n") == raw.count(b"\r\n"), "mixed line endings introduced"
    assert parse_toml(raw.decode())["tool"]["crewai"]["project_id"] == project_id


def test_lf_file_stays_lf(tmp_path):
    path = tmp_path / "pyproject.toml"
    path.write_bytes(b'[tool.crewai]\ntype = "crew"\n')

    get_or_create_project_id(path)

    assert b"\r\n" not in path.read_bytes()


def test_concurrent_minting_converges_on_one_id(tmp_path):
    """Concurrent minters must all return the id that ends up on disk.

    Uses threads in one process, so it covers the read-modify-write race rather
    than the cross-process lock backend itself.
    """
    import threading

    workers = 8
    path = tmp_path / "pyproject.toml"
    path.write_text(CREW_PYPROJECT)

    returned: list[str | None] = []
    results_lock = threading.Lock()
    # Timed out rather than unbounded: a thread dying before the barrier, or
    # blocking on the lock, would otherwise hang CI instead of failing.
    start = threading.Barrier(workers, timeout=30)

    def mint() -> None:
        start.wait()
        project_id = get_or_create_project_id(path)
        with results_lock:
            returned.append(project_id)

    threads = [threading.Thread(target=mint) for _ in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert not [t for t in threads if t.is_alive()], "thread did not finish in time"
    assert len(returned) == workers, f"only {len(returned)}/{workers} threads returned"

    persisted = parse_toml(path.read_text())["tool"]["crewai"]["project_id"]
    assert set(returned) == {persisted}, (
        f"callers disagreed with disk: returned={set(returned)} persisted={persisted}"
    )


def test_file_mode_is_preserved(tmp_path):
    """The atomic replace must not widen permissions on pyproject.toml."""
    path = tmp_path / "pyproject.toml"
    path.write_text(CREW_PYPROJECT)
    path.chmod(0o600)

    get_or_create_project_id(path)

    assert path.stat().st_mode & 0o777 == 0o600


def test_no_temp_files_left_behind(tmp_path):
    path = tmp_path / "pyproject.toml"
    path.write_text(CREW_PYPROJECT)

    get_or_create_project_id(path)

    assert [p.name for p in tmp_path.iterdir()] == ["pyproject.toml"]


def test_ids_are_unique_across_projects(tmp_path):
    ids = set()
    for name in ("a", "b", "c"):
        path = tmp_path / name / "pyproject.toml"
        path.parent.mkdir()
        path.write_text(CREW_PYPROJECT)
        project_id = get_or_create_project_id(path)
        ids.add(project_id)

    assert len(ids) == 3


def test_multiline_string_header_blocks_the_write(tmp_path):
    path = tmp_path / "pyproject.toml"
    original = '[tool.crewai]\ndescription = """\n[note]\n"""\n'
    path.write_text(original)

    assert get_or_create_project_id(path) is None
    assert path.read_text() == original


def test_project_id_inside_a_multiline_string_is_not_replaced(tmp_path):
    path = tmp_path / "pyproject.toml"
    original = (
        '[tool.crewai]\ndescription = """\nproject_id = "from-the-description"\n"""\n'
    )
    path.write_text(original)

    assert get_or_create_project_id(path) is None
    assert path.read_text() == original


def _write(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    return path


@pytest.fixture
def no_env_project_id(monkeypatch):
    monkeypatch.delenv("CREWAI_PROJECT_ID", raising=False)
    return monkeypatch


def test_discovery_walks_up_to_the_nearest_crewai_project(tmp_path, no_env_project_id):
    """A run started from a subdirectory still reports its project."""
    _write(tmp_path / "pyproject.toml", '[tool.crewai]\nproject_id = "root-id"\n')
    nested = tmp_path / "src" / "pkg"
    nested.mkdir(parents=True)
    no_env_project_id.chdir(nested)

    assert get_project_id() == "root-id"


def test_discovery_skips_pyprojects_that_are_not_crewai(tmp_path, no_env_project_id):
    _write(tmp_path / "pyproject.toml", '[tool.crewai]\nproject_id = "root-id"\n')
    _write(tmp_path / "sub" / "pyproject.toml", '[project]\nname = "other"\n')
    no_env_project_id.chdir(tmp_path / "sub")

    assert get_project_id() == "root-id"


def test_discovery_stops_at_the_nearest_crewai_project(tmp_path, no_env_project_id):
    """A nested project without an id must not borrow its parent's."""
    _write(tmp_path / "pyproject.toml", '[tool.crewai]\nproject_id = "parent-id"\n')
    _write(tmp_path / "child" / "pyproject.toml", '[tool.crewai]\ntype = "flow"\n')
    no_env_project_id.chdir(tmp_path / "child")

    assert get_project_id() is None


def test_explicit_path_does_not_walk_up(tmp_path, no_env_project_id):
    _write(tmp_path / "pyproject.toml", '[tool.crewai]\nproject_id = "root-id"\n')

    assert get_project_id(tmp_path / "sub" / "pyproject.toml") is None


def test_env_var_supplies_the_id_without_a_pyproject(tmp_path, monkeypatch):
    project_id = str(uuid.uuid4())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CREWAI_PROJECT_ID", f"  {project_id}  ")

    assert get_project_id() == project_id


def test_env_var_wins_over_the_pyproject_id(tmp_path, monkeypatch):
    """`deploy` and `eval --models` read the id through different functions, and
    the second finds the deployment by what the first sent."""
    pyproject = _write(
        tmp_path / "pyproject.toml", '[tool.crewai]\nproject_id = "file-id"\n'
    )
    project_id = str(uuid.uuid4())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CREWAI_PROJECT_ID", project_id)

    assert get_project_id() == project_id
    assert get_or_create_project_id() == project_id
    assert get_project_id(pyproject) == "file-id"
    assert get_or_create_project_id(pyproject) == "file-id"


def test_env_var_stops_an_id_from_being_minted(tmp_path, monkeypatch):
    pyproject = _write(tmp_path / "pyproject.toml", '[tool.crewai]\ntype = "crew"\n')
    before = pyproject.read_text()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CREWAI_PROJECT_ID", str(uuid.uuid4()))

    get_or_create_project_id()

    assert pyproject.read_text() == before


def test_env_var_that_is_not_a_uuid_does_not_hide_the_pyproject_id(
    tmp_path, monkeypatch
):
    _write(tmp_path / "pyproject.toml", '[tool.crewai]\nproject_id = "file-id"\n')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CREWAI_PROJECT_ID", "my-company-prod")

    assert get_project_id() == "file-id"
    assert get_or_create_project_id() == "file-id"


def test_unparsable_nested_project_does_not_borrow_its_parents_id(
    tmp_path, no_env_project_id
):
    _write(tmp_path / "pyproject.toml", '[tool.crewai]\nproject_id = "parent-id"\n')
    _write(tmp_path / "child" / "pyproject.toml", "[tool.crewai]\nbroken = \n")
    no_env_project_id.chdir(tmp_path / "child")

    assert get_project_id() is None


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="needs POSIX permissions that apply to this user",
)
def test_unsearchable_parent_directory_is_not_an_error(tmp_path, no_env_project_id):
    """Raising here made the trace batch give up and drop the run's trace."""
    locked = tmp_path / "locked"
    work = locked / "work"
    work.mkdir(parents=True)
    # Linux getcwd() succeeds in here and macOS's does not, so pin the answer.
    no_env_project_id.setattr(Path, "cwd", lambda: work)
    locked.chmod(0)
    try:
        assert get_project_id() is None
    finally:
        locked.chmod(0o755)


def test_missing_working_directory_is_not_an_error(no_env_project_id):
    def deleted():
        raise FileNotFoundError("No such file or directory")

    no_env_project_id.setattr(Path, "cwd", deleted)

    assert get_project_id() is None


@pytest.mark.parametrize("value", ["my-company-prod", "/home/alice/app", ""])
def test_env_var_that_is_not_a_uuid_is_ignored(tmp_path, monkeypatch, value):
    """Anything but a UUID could carry a name or path into telemetry."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CREWAI_PROJECT_ID", value)

    assert get_project_id() is None
