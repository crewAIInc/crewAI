"""The file tools run on every call, also when tool caching is on."""

from collections.abc import Callable
from io import BytesIO
import json
from pathlib import Path
import sys
from types import ModuleType
from typing import Any
import zipfile

from crewai.agents.cache.cache_handler import CacheHandler
from crewai.agents.tools_handler import ToolsHandler
from crewai.tools import BaseTool
from crewai.utilities.agent_utils import execute_single_native_tool_call
from crewai.utilities.string_utils import sanitize_tool_name
import pytest

from crewai_tools import (
    DirectoryReadTool,
    FileCompressorTool,
    FileReadTool,
    FileWriterTool,
    S3ReaderTool,
    S3WriterTool,
)


CallTool = Callable[..., str]


@pytest.fixture
def call_tool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CallTool:
    """Run a tool the way an agent of a ``Crew(cache=True)`` does."""
    monkeypatch.chdir(tmp_path)
    tools_handler = ToolsHandler(cache=CacheHandler())

    def call(tool: BaseTool, **arguments: Any) -> str:
        name = sanitize_tool_name(tool.name)
        return execute_single_native_tool_call(
            {
                "id": "c1",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            },
            available_functions={name: tool.run},
            original_tools=[tool],
            structured_tools=[tool.to_structured_tool()],
            tools_handler=tools_handler,
            agent=None,
            task=None,
            crew=None,
            event_source=tool,
        ).result

    return call


def test_read_returns_the_content_written_since_the_last_read(
    call_tool: CallTool,
) -> None:
    reader, writer = FileReadTool(), FileWriterTool()
    Path("report.md").write_text("draft", encoding="utf-8")

    assert call_tool(reader, file_path="report.md") == "draft"
    call_tool(writer, filename="report.md", content="final", overwrite=True)

    assert call_tool(reader, file_path="report.md") == "final"


def test_write_is_repeated_after_the_file_changed(call_tool: CallTool) -> None:
    writer = FileWriterTool()

    for content in ("A", "B", "A"):
        call_tool(writer, filename="notes.md", content=content, overwrite=True)

    assert Path("notes.md").read_text(encoding="utf-8") == "A"


def test_listing_includes_a_file_added_since_the_last_listing(
    call_tool: CallTool,
) -> None:
    lister = DirectoryReadTool()
    Path("docs").mkdir()

    assert "new.txt" not in call_tool(lister, directory="docs")
    Path("docs/new.txt").touch()

    assert "new.txt" in call_tool(lister, directory="docs")


def test_archive_is_rebuilt_after_the_input_changed(call_tool: CallTool) -> None:
    compressor = FileCompressorTool()

    for content in ("draft", "final"):
        Path("report.md").write_text(content, encoding="utf-8")
        call_tool(
            compressor,
            input_path="report.md",
            output_path="report.zip",
            overwrite=True,
        )

    with zipfile.ZipFile("report.zip") as archive:
        assert archive.read("report.md") == b"final"


def test_s3_read_returns_the_object_written_since_the_last_read(
    call_tool: CallTool, monkeypatch: pytest.MonkeyPatch
) -> None:
    objects: dict[str, bytes] = {}

    class S3Client:
        def put_object(self, Bucket: str, Key: str, Body: bytes) -> None:
            objects[Key] = Body

        def get_object(self, Bucket: str, Key: str) -> dict[str, BytesIO]:
            return {"Body": BytesIO(objects[Key])}

    boto3, botocore, exceptions = map(
        ModuleType, ("boto3", "botocore", "botocore.exceptions")
    )
    monkeypatch.setattr(boto3, "client", lambda *_, **__: S3Client(), raising=False)
    monkeypatch.setattr(exceptions, "ClientError", OSError, raising=False)
    for module in (boto3, botocore, exceptions):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    reader, writer = S3ReaderTool(), S3WriterTool()

    for content in ("A", "B", "A"):
        call_tool(writer, file_path="s3://bucket/notes.md", content=content)

        assert call_tool(reader, file_path="s3://bucket/notes.md") == content
