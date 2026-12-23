"""Tests for the framework-owned deferred-result reader."""

from pathlib import Path

import pytest

from crewai.tools.agent_tools.deferred_tool_result_reader import (
    DeferredToolResultReader,
)
from crewai.utilities.tool_result_artifacts import (
    MAX_ARTIFACT_LINE_CHARS,
    ToolResultArtifactStore,
)


def test_reads_only_an_allowed_artifact(tmp_path):
    artifact = tmp_path / "result.md"
    artifact.write_text("first\nsecond\nthird\n")
    other_file = tmp_path / "other.md"
    other_file.write_text("must not be readable")
    reader = DeferredToolResultReader()
    reader.allow_file(str(artifact), "artifact/result.md")

    assert reader.run(
        file_path="artifact/result.md", start_line=2, line_count=1
    ) == "second\n"
    assert "not available" in reader.run(file_path=str(other_file))


def test_revokes_an_artifact_alias(tmp_path):
    artifact = tmp_path / "result.md"
    artifact.write_text("content")
    reader = DeferredToolResultReader()
    reader.allow_file(str(artifact), "artifact/result.md")

    reader.disallow_file("artifact/result.md")

    assert "not available" in reader.run(file_path="artifact/result.md")


def test_wrong_path_lists_the_readable_artifact_paths(tmp_path):
    artifact = tmp_path / "result.md"
    artifact.write_text("artifact content")
    reader = DeferredToolResultReader()
    reader.allow_file(str(artifact), "tool-result-abc/result.md")

    message = reader.run(file_path="./tool-result-abc/result.md")

    assert message == (
        "Error: This temporary tool-result artifact is not available. "
        "Pass one of these paths exactly as given: `tool-result-abc/result.md`. "
        "Artifacts from earlier runs are deleted."
    )


def test_path_with_nothing_readable_says_artifacts_end_with_their_run(tmp_path):
    artifact = tmp_path / "result.md"
    artifact.write_text("artifact content")
    reader = DeferredToolResultReader()
    reader.allow_file(str(artifact), "tool-result-abc/result.md")
    reader.disallow_file("tool-result-abc/result.md")

    message = reader.run(file_path="tool-result-abc/result.md")

    assert message == (
        "Error: This temporary tool-result artifact is not available. "
        "Artifacts are deleted when the run that created them ends."
    )


def test_a_single_line_artifact_is_read_in_bounded_sections(tmp_path: Path) -> None:
    store = ToolResultArtifactStore(base_dir=tmp_path)
    try:
        content = "x" * 500_000
        artifact = store.store(content, estimated_token_count=125_000)
        reader = DeferredToolResultReader()
        alias = artifact.relative_path.as_posix()
        reader.allow_file(str(artifact.file_path), alias)

        section = reader.run(file_path=alias, start_line=1, line_count=1)

        assert 0 < len(section) <= MAX_ARTIFACT_LINE_CHARS
    finally:
        store.cleanup()


def test_wrapped_line_count_matches_the_reader(tmp_path: Path) -> None:
    store = ToolResultArtifactStore(base_dir=tmp_path)
    try:
        content = "".join(f"{index % 10}" for index in range(50_000))
        artifact = store.store(content, estimated_token_count=12_500)
        reader = DeferredToolResultReader()
        alias = artifact.relative_path.as_posix()
        reader.allow_file(str(artifact.file_path), alias)

        pages = [
            reader.run(file_path=alias, start_line=line_no, line_count=1)
            for line_no in range(1, artifact.line_count + 1)
        ]

        assert artifact.line_count > 1
        assert len(pages) == artifact.line_count
        assert all(len(page) <= MAX_ARTIFACT_LINE_CHARS for page in pages)
        assert (
            reader.run(
                file_path=alias,
                start_line=artifact.line_count + 1,
                line_count=1,
            )
            == f"Error: Start line {artifact.line_count + 1} exceeds the number of lines in the artifact."
        )
        assert "".join(page.removesuffix("\n") for page in pages) == content
    finally:
        store.cleanup()


def test_short_lines_are_stored_unchanged(tmp_path: Path) -> None:
    store = ToolResultArtifactStore(base_dir=tmp_path)
    try:
        content = "first line\nsecond line\r\n" + "a" * MAX_ARTIFACT_LINE_CHARS
        artifact = store.store(content, estimated_token_count=1_006)

        assert artifact.file_path.read_bytes() == content.encode("utf-8")
        assert artifact.line_count == 3
    finally:
        store.cleanup()


@pytest.mark.parametrize(
    ("separator", "reader_splits"),
    [
        ("\n", True),
        ("\r\n", True),
        ("\r", True),
        ("\u2028", False),
        ("\u2029", False),
        ("\x85", False),
        ("\x0b", False),
        ("\x0c", False),
        ("\x1c", False),
        ("\x1d", False),
        ("\x1e", False),
    ],
    ids=ascii,
)
def test_line_breaks_are_counted_the_way_the_reader_reads_them(
    tmp_path: Path, separator: str, reader_splits: bool
) -> None:
    store = ToolResultArtifactStore(base_dir=tmp_path)
    try:
        # Each piece is short, but joined they are far over the line limit.
        content = separator.join(["x" * 1_000] * 12)
        artifact = store.store(content, estimated_token_count=3_000)
        reader = DeferredToolResultReader()
        alias = artifact.relative_path.as_posix()
        reader.allow_file(str(artifact.file_path), alias)

        pages = [
            reader.run(file_path=alias, start_line=line_no, line_count=1)
            for line_no in range(1, artifact.line_count + 1)
        ]

        # The reader has nothing after the last counted line, and no page is
        # longer than the limit.
        assert reader.run(
            file_path=alias, start_line=artifact.line_count + 1, line_count=1
        ).startswith("Error: Start line")
        assert all(0 < len(page) <= MAX_ARTIFACT_LINE_CHARS for page in pages)

        if reader_splits:
            assert artifact.line_count == 12
            assert artifact.file_path.read_bytes() == content.encode("utf-8")
        else:
            assert "".join(page.removesuffix("\n") for page in pages) == content
    finally:
        store.cleanup()
