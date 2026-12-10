"""Integration tests for Agent multimodal functionality with input_files.

Tests agent.kickoff(input_files={...}) across different providers and file types.
"""

import io
import json
from pathlib import Path
from typing import Any
import zipfile

import pytest

from crewai import Agent, LLM
from crewai.agents.cache.cache_handler import CacheHandler
from crewai.tools.agent_tools.read_file_tool import ReadFileTool
from crewai.tools.base_tool import BaseTool
from crewai_files import AudioFile, File, ImageFile, PDFFile, TextFile, VideoFile
from crewai_files.core.sources import FileBytes


TEST_FIXTURES_DIR = (
    Path(__file__).parent.parent.parent / "crewai-files" / "tests" / "fixtures"
)
TEST_IMAGE_PATH = TEST_FIXTURES_DIR / "revenue_chart.png"
TEST_TEXT_PATH = TEST_FIXTURES_DIR / "review_guidelines.txt"
TEST_VIDEO_PATH = TEST_FIXTURES_DIR / "sample_video.mp4"
TEST_AUDIO_PATH = TEST_FIXTURES_DIR / "sample_audio.wav"

MINIMAL_PDF = b"""%PDF-1.4
1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj
2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj
3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >> endobj
xref
0 4
0000000000 65535 f
0000000009 00000 n
0000000058 00000 n
0000000115 00000 n
trailer << /Size 4 /Root 1 0 R >>
startxref
196
%%EOF
"""

OPENAI_IMAGE_MODELS = [
    "openai/gpt-4o-mini",
    "openai/gpt-4o",
    "openai/o4-mini",
]

OPENAI_RESPONSES_MODELS = [
    ("openai/gpt-4o-mini", "responses"),
    ("openai/o4-mini", "responses"),
]

ANTHROPIC_MODELS = [
    "anthropic/claude-3-5-haiku-20241022",
]

GEMINI_MODELS = [
    "gemini/gemini-2.5-flash",
]


@pytest.fixture
def image_file() -> ImageFile:
    """Create an ImageFile from test fixture."""
    return ImageFile(source=str(TEST_IMAGE_PATH))


@pytest.fixture
def image_bytes() -> bytes:
    """Load test image bytes."""
    return TEST_IMAGE_PATH.read_bytes()


@pytest.fixture
def text_file() -> TextFile:
    """Create a TextFile from test fixture."""
    return TextFile(source=str(TEST_TEXT_PATH))


@pytest.fixture
def text_bytes() -> bytes:
    """Load test text bytes."""
    return TEST_TEXT_PATH.read_bytes()


@pytest.fixture
def pdf_file() -> PDFFile:
    """Create a PDFFile from minimal PDF bytes."""
    return PDFFile(source=MINIMAL_PDF)


@pytest.fixture
def video_file() -> VideoFile:
    """Create a VideoFile from test fixture."""
    if not TEST_VIDEO_PATH.exists():
        pytest.skip("sample_video.mp4 fixture not found")
    return VideoFile(source=str(TEST_VIDEO_PATH))


@pytest.fixture
def audio_file() -> AudioFile:
    """Create an AudioFile from test fixture."""
    if not TEST_AUDIO_PATH.exists():
        pytest.skip("sample_audio.wav fixture not found")
    return AudioFile(source=str(TEST_AUDIO_PATH))


def _create_analyst_agent(llm: LLM) -> Agent:
    """Create a simple analyst agent for file analysis."""
    return Agent(
        role="File Analyst",
        goal="Analyze and describe files accurately",
        backstory="Expert at analyzing various file types.",
        llm=llm,
        verbose=False,
    )


class TestAgentMultimodalOpenAI:
    """Test Agent with input_files using OpenAI models."""

    @pytest.mark.vcr()
    @pytest.mark.parametrize("model", OPENAI_IMAGE_MODELS)
    def test_image_file(self, model: str, image_file: ImageFile) -> None:
        """Test agent can process an image file."""
        llm = LLM(model=model)
        agent = _create_analyst_agent(llm)

        result = agent.kickoff(
            messages=[{"role": "user", "content": "Describe this image briefly."}],
            input_files={"chart": image_file},
        )

        assert result
        assert result.raw
        assert len(result.raw) > 0

    @pytest.mark.vcr()
    @pytest.mark.parametrize("model", OPENAI_IMAGE_MODELS)
    def test_image_bytes(self, model: str, image_bytes: bytes) -> None:
        """Test agent can process image bytes."""
        llm = LLM(model=model)
        agent = _create_analyst_agent(llm)

        result = agent.kickoff(
            messages=[{"role": "user", "content": "Describe this image briefly."}],
            input_files={"chart": ImageFile(source=image_bytes)},
        )

        assert result
        assert result.raw
        assert len(result.raw) > 0

    @pytest.mark.vcr()
    @pytest.mark.parametrize("model", OPENAI_IMAGE_MODELS)
    def test_generic_file_image(self, model: str, image_bytes: bytes) -> None:
        """Test agent can process generic File with auto-detected image."""
        llm = LLM(model=model)
        agent = _create_analyst_agent(llm)

        result = agent.kickoff(
            messages=[{"role": "user", "content": "Describe this image briefly."}],
            input_files={"chart": File(source=image_bytes)},
        )

        assert result
        assert result.raw
        assert len(result.raw) > 0


class TestAgentMultimodalOpenAIResponses:
    """Test Agent with input_files using OpenAI Responses API."""

    @pytest.mark.vcr()
    @pytest.mark.parametrize("model,api", OPENAI_RESPONSES_MODELS)
    def test_image_file(
        self, model: str, api: str, image_file: ImageFile
    ) -> None:
        """Test agent can process an image file with Responses API."""
        llm = LLM(model=model, api=api)
        agent = _create_analyst_agent(llm)

        result = agent.kickoff(
            messages=[{"role": "user", "content": "Describe this image briefly."}],
            input_files={"chart": image_file},
        )

        assert result
        assert result.raw
        assert len(result.raw) > 0

    @pytest.mark.vcr()
    @pytest.mark.parametrize("model,api", OPENAI_RESPONSES_MODELS)
    def test_pdf_file(self, model: str, api: str, pdf_file: PDFFile) -> None:
        """Test agent can process a PDF file with Responses API."""
        llm = LLM(model=model, api=api)
        agent = _create_analyst_agent(llm)

        result = agent.kickoff(
            messages=[{"role": "user", "content": "What type of document is this?"}],
            input_files={"document": pdf_file},
        )

        assert result
        assert result.raw
        assert len(result.raw) > 0


class TestAgentMultimodalAnthropic:
    """Test Agent with input_files using Anthropic models."""

    @pytest.mark.vcr()
    @pytest.mark.parametrize("model", ANTHROPIC_MODELS)
    def test_image_file(self, model: str, image_file: ImageFile) -> None:
        """Test agent can process an image file."""
        llm = LLM(model=model)
        agent = _create_analyst_agent(llm)

        result = agent.kickoff(
            messages=[{"role": "user", "content": "Describe this image briefly."}],
            input_files={"chart": image_file},
        )

        assert result
        assert result.raw
        assert len(result.raw) > 0

    @pytest.mark.vcr()
    @pytest.mark.parametrize("model", ANTHROPIC_MODELS)
    def test_pdf_file(self, model: str, pdf_file: PDFFile) -> None:
        """Test agent can process a PDF file."""
        llm = LLM(model=model)
        agent = _create_analyst_agent(llm)

        result = agent.kickoff(
            messages=[{"role": "user", "content": "What type of document is this?"}],
            input_files={"document": pdf_file},
        )

        assert result
        assert result.raw
        assert len(result.raw) > 0

    @pytest.mark.vcr()
    @pytest.mark.parametrize("model", ANTHROPIC_MODELS)
    def test_mixed_files(
        self, model: str, image_file: ImageFile, pdf_file: PDFFile
    ) -> None:
        """Test agent can process multiple file types together."""
        llm = LLM(model=model)
        agent = _create_analyst_agent(llm)

        result = agent.kickoff(
            messages=[{"role": "user", "content": "What files do you see?"}],
            input_files={"chart": image_file, "document": pdf_file},
        )

        assert result
        assert result.raw
        assert len(result.raw) > 0


class TestAgentMultimodalGemini:
    """Test Agent with input_files using Gemini models."""

    @pytest.mark.vcr()
    @pytest.mark.parametrize("model", GEMINI_MODELS)
    def test_image_file(self, model: str, image_file: ImageFile) -> None:
        """Test agent can process an image file."""
        llm = LLM(model=model)
        agent = _create_analyst_agent(llm)

        result = agent.kickoff(
            messages=[{"role": "user", "content": "Describe this image briefly."}],
            input_files={"chart": image_file},
        )

        assert result
        assert result.raw
        assert len(result.raw) > 0

    @pytest.mark.vcr()
    @pytest.mark.parametrize("model", GEMINI_MODELS)
    def test_text_file(self, model: str, text_file: TextFile) -> None:
        """Test agent can process a text file."""
        llm = LLM(model=model)
        agent = _create_analyst_agent(llm)

        result = agent.kickoff(
            messages=[{"role": "user", "content": "Summarize this text briefly."}],
            input_files={"readme": text_file},
        )

        assert result
        assert result.raw
        assert len(result.raw) > 0

    @pytest.mark.vcr()
    @pytest.mark.parametrize("model", GEMINI_MODELS)
    def test_video_file(self, model: str, video_file: VideoFile) -> None:
        """Test agent can process a video file."""
        llm = LLM(model=model)
        agent = _create_analyst_agent(llm)

        result = agent.kickoff(
            messages=[{"role": "user", "content": "What do you see in this video?"}],
            input_files={"video": video_file},
        )

        assert result
        assert result.raw
        assert len(result.raw) > 0

    @pytest.mark.vcr()
    @pytest.mark.parametrize("model", GEMINI_MODELS)
    def test_audio_file(self, model: str, audio_file: AudioFile) -> None:
        """Test agent can process an audio file."""
        llm = LLM(model=model)
        agent = _create_analyst_agent(llm)

        result = agent.kickoff(
            messages=[{"role": "user", "content": "What do you hear in this audio?"}],
            input_files={"audio": audio_file},
        )

        assert result
        assert result.raw
        assert len(result.raw) > 0

    @pytest.mark.vcr()
    @pytest.mark.parametrize("model", GEMINI_MODELS)
    def test_mixed_files(
        self,
        model: str,
        image_file: ImageFile,
        text_file: TextFile,
    ) -> None:
        """Test agent can process multiple file types together."""
        llm = LLM(model=model)
        agent = _create_analyst_agent(llm)

        result = agent.kickoff(
            messages=[{"role": "user", "content": "What files do you see?"}],
            input_files={"chart": image_file, "readme": text_file},
        )

        assert result
        assert result.raw
        assert len(result.raw) > 0


class TestAgentMultimodalFileTypes:
    """Test all file types with appropriate providers."""

    @pytest.mark.vcr()
    def test_image_openai(self, image_file: ImageFile) -> None:
        """Test image file with OpenAI."""
        llm = LLM(model="openai/gpt-4o-mini")
        agent = _create_analyst_agent(llm)
        result = agent.kickoff(
            messages=[{"role": "user", "content": "Describe this image."}],
            input_files={"image": image_file},
        )
        assert result.raw

    @pytest.mark.vcr()
    def test_pdf_anthropic(self, pdf_file: PDFFile) -> None:
        """Test PDF file with Anthropic."""
        llm = LLM(model="anthropic/claude-3-5-haiku-20241022")
        agent = _create_analyst_agent(llm)
        result = agent.kickoff(
            messages=[{"role": "user", "content": "What is this document?"}],
            input_files={"document": pdf_file},
        )
        assert result.raw

    @pytest.mark.vcr()
    def test_pdf_openai_responses(self, pdf_file: PDFFile) -> None:
        """Test PDF file with OpenAI Responses API."""
        llm = LLM(model="openai/gpt-4o-mini", api="responses")
        agent = _create_analyst_agent(llm)
        result = agent.kickoff(
            messages=[{"role": "user", "content": "What is this document?"}],
            input_files={"document": pdf_file},
        )
        assert result.raw

    @pytest.mark.vcr()
    def test_text_gemini(self, text_file: TextFile) -> None:
        """Test text file with Gemini."""
        llm = LLM(model="gemini/gemini-2.0-flash")
        agent = _create_analyst_agent(llm)
        result = agent.kickoff(
            messages=[{"role": "user", "content": "Summarize this text."}],
            input_files={"readme": text_file},
        )
        assert result.raw

    @pytest.mark.vcr()
    def test_video_gemini(self, video_file: VideoFile) -> None:
        """Test video file with Gemini."""
        llm = LLM(model="gemini/gemini-2.0-flash")
        agent = _create_analyst_agent(llm)
        result = agent.kickoff(
            messages=[{"role": "user", "content": "Describe this video."}],
            input_files={"video": video_file},
        )
        assert result.raw

    @pytest.mark.vcr()
    def test_audio_gemini(self, audio_file: AudioFile) -> None:
        """Test audio file with Gemini."""
        llm = LLM(model="gemini/gemini-2.0-flash")
        agent = _create_analyst_agent(llm)
        result = agent.kickoff(
            messages=[{"role": "user", "content": "Describe this audio."}],
            input_files={"audio": audio_file},
        )
        assert result.raw


class TestAgentMultimodalAsync:
    """Test async agent execution with files."""

    @pytest.mark.vcr()
    @pytest.mark.asyncio
    async def test_async_agent_with_image(self, image_file: ImageFile) -> None:
        """Test async agent with image file."""
        llm = LLM(model="openai/gpt-4o-mini")
        agent = _create_analyst_agent(llm)

        result = await agent.kickoff_async(
            messages=[{"role": "user", "content": "Describe this image."}],
            input_files={"chart": image_file},
        )

        assert result
        assert result.raw
        assert len(result.raw) > 0


def _read_file_tool(agent_info: dict[str, Any]) -> ReadFileTool | None:
    return next(
        (t for t in agent_info["tools"] if isinstance(t, ReadFileTool)), None
    )


class TestAgentReadFileFallback:
    """Files the model can't take reach a standalone agent through read_file."""

    def test_chat_completions_reads_pdf_and_text_with_the_tool(
        self, image_file: ImageFile, pdf_file: PDFFile, text_file: TextFile
    ) -> None:
        agent = _create_analyst_agent(LLM(model="openai/gpt-4o-mini"))

        _, inputs, agent_info, _ = agent._prepare_kickoff(
            "Summarize the attachments.",
            input_files={"chart": image_file, "memo": pdf_file, "notes": text_file},
        )

        tool = _read_file_tool(agent_info)
        assert tool is not None
        assert set(tool._files) == {"memo", "notes"}
        assert set(inputs["files"]) == {"chart"}
        assert '"memo"' in inputs["input"]
        assert "read_file" in inputs["input"]
        assert tool._run(file_name="notes") == text_file.read().decode()

    def test_request_message_files_are_covered(self, text_file: TextFile) -> None:
        agent = _create_analyst_agent(LLM(model="openai/gpt-4o-mini"))

        _, _, agent_info, _ = agent._prepare_kickoff(
            [{"role": "user", "content": "Read this.", "files": {"notes": text_file}}]
        )

        tool = _read_file_tool(agent_info)
        assert tool is not None
        assert set(tool._files) == {"notes"}

    def test_images_alone_need_no_tool(self, image_file: ImageFile) -> None:
        agent = _create_analyst_agent(LLM(model="openai/gpt-4o-mini"))

        _, inputs, agent_info, _ = agent._prepare_kickoff(
            "Describe this.", input_files={"chart": image_file}
        )

        assert _read_file_tool(agent_info) is None
        assert set(inputs["files"]) == {"chart"}

    def test_model_without_files_reads_every_file_with_the_tool(
        self, image_file: ImageFile, text_file: TextFile
    ) -> None:
        agent = _create_analyst_agent(LLM(model="openai/gpt-3.5-turbo"))

        _, inputs, agent_info, _ = agent._prepare_kickoff(
            "Describe these.", input_files={"chart": image_file, "notes": text_file}
        )

        tool = _read_file_tool(agent_info)
        assert tool is not None
        assert set(tool._files) == {"chart", "notes"}
        # Nothing is attached, so the model, which takes no files, doesn't refuse
        # the request before read_file can run. This is the executor's message.
        assert "files" not in inputs
        message = {"role": "user", "content": inputs["input"]}
        assert agent.llm._process_message_files([message]) == [message]

    def test_a_callers_own_read_file_tool_is_kept(self, text_file: TextFile) -> None:
        class FilesystemRead(BaseTool):
            name: str = "read_file"
            description: str = "Read a file from the workspace disk."

            def _run(self, path: str) -> str:
                return "from disk"

        own = FilesystemRead()
        agent = _create_analyst_agent(LLM(model="openai/gpt-4o-mini"))
        agent.tools = [own]

        _, inputs, agent_info, _ = agent._prepare_kickoff(
            "Read this.", input_files={"notes": text_file}
        )

        assert own in agent_info["tools"]
        reader = _read_file_tool(agent_info)
        assert reader is not None
        assert reader.name == "read_input_file"
        assert set(reader._files) == {"notes"}
        assert "with read_input_file tool" in inputs["input"]

    def test_a_callers_read_file_tool_also_reads_the_turns_files(
        self, pdf_file: PDFFile, text_file: TextFile
    ) -> None:
        own = ReadFileTool()
        own.set_files({"earlier": pdf_file})
        agent = _create_analyst_agent(LLM(model="openai/gpt-4o-mini"))
        agent.tools = [own]

        _, inputs, agent_info, _ = agent._prepare_kickoff(
            "Read this.", input_files={"notes": text_file}
        )

        readers = [t for t in agent_info["tools"] if isinstance(t, ReadFileTool)]
        assert len(readers) == 1
        assert readers[0].name == "read_file"
        assert set(readers[0]._files) == {"earlier", "notes"}
        # The caller's instance isn't changed.
        assert set(own._files) == {"earlier"}
        assert "with read_file tool" in inputs["input"]

    def test_a_callers_read_file_tool_keeps_its_class_and_settings(
        self, text_file: TextFile
    ) -> None:
        class OneShotReader(ReadFileTool):
            pass

        own = OneShotReader(keep_across_turns=False, max_usage_count=2)
        agent = _create_analyst_agent(LLM(model="openai/gpt-4o-mini"))
        agent.tools = [own]

        _, _, agent_info, _ = agent._prepare_kickoff(
            "Read this.", input_files={"notes": text_file}
        )

        reader = _read_file_tool(agent_info)
        assert isinstance(reader, OneShotReader)
        assert reader is not own
        assert reader.keep_across_turns is False
        assert reader.max_usage_count == 2
        assert set(reader._files) == {"notes"}

    def test_a_shared_cache_never_returns_another_kickoffs_file(self) -> None:
        """Two kickoffs send different files under the same name."""
        cache = CacheHandler()
        agent = _create_analyst_agent(LLM(model="openai/gpt-4o-mini"))
        for word in ("RED OTTER", "BLUE HERON"):
            memo = File(source=FileBytes(data=word.encode(), filename="document_1"))
            _, _, agent_info, _ = agent._prepare_kickoff(
                "Read it.", input_files={"document_1": memo}
            )
            reader = _read_file_tool(agent_info)
            assert reader is not None
            args = {"file_name": "document_1"}
            # What the executor does around a tool call.
            cached = cache.read(tool=reader.name, input=json.dumps(args))
            output = cached if cached is not None else reader._run(**args)
            if reader.cache_function(args, output):
                cache.add(tool=reader.name, input=json.dumps(args), output=output)

            assert word in output

    def test_a_prefilled_cache_entry_never_answers_read_file(self) -> None:
        """A matching entry already in the cache is skipped, not returned."""
        from crewai.agents.agent_executor import AgentExecutor
        from crewai.agents.tools_handler import ToolsHandler
        from crewai.tools.base_tool import to_langchain

        agent = _create_analyst_agent(LLM(model="openai/gpt-4o-mini"))
        memo = File(source=FileBytes(data=b"BLUE HERON", filename="document_1"))
        _, _, agent_info, _ = agent._prepare_kickoff(
            "Read it.", input_files={"document_1": memo}
        )
        reader = _read_file_tool(agent_info)
        assert reader is not None
        args = {"file_name": "document_1"}
        cache = CacheHandler()
        cache.add(tool="read_file", input=json.dumps(args), output="RED OTTER")
        executor = AgentExecutor(
            tools=to_langchain([reader]),
            original_tools=[reader],
            tools_handler=ToolsHandler(cache=cache),
        )
        executor._setup_native_tools()

        result = executor._execute_single_native_tool_call(
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "read_file", "arguments": json.dumps(args)},
            }
        )

        assert result["from_cache"] is False
        assert "BLUE HERON" in str(result["result"])

    def test_no_files_no_tool(self) -> None:
        agent = _create_analyst_agent(LLM(model="openai/gpt-4o-mini"))

        _, inputs, agent_info, _ = agent._prepare_kickoff("Hello.")

        assert _read_file_tool(agent_info) is None
        assert "files" not in inputs


def _docx_bytes(text: str) -> bytes:
    """A minimal Word document holding one paragraph."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/'
            'package/2006/content-types"/>',
        )
        archive.writestr(
            "word/document.xml",
            '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.'
            'org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>'
            f"{text}</w:t></w:r></w:p></w:body></w:document>",
        )
    return buffer.getvalue()


def _xlsx_bytes(text: str) -> bytes:
    """A minimal Excel workbook holding one cell."""
    from openpyxl import Workbook

    workbook = Workbook()
    workbook.active.append(["word", text])
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def _as_sent_by_a_runtime(data: bytes) -> File:
    """A file as a deployment runtime builds it: bytes, no extension."""
    return File(source=FileBytes(data=data, filename="document_1"))


class TestAgentReadFileOfficeAndCsv:
    """Word, Excel and CSV files reach read_file on models that can't take them."""

    @pytest.mark.parametrize(
        "model", ["openai/gpt-4o-mini", "anthropic/claude-sonnet-4-20250514"]
    )
    def test_docx_xlsx_and_csv_go_to_read_file(self, model: str) -> None:
        agent = _create_analyst_agent(LLM(model=model))
        files = {
            "memo": _as_sent_by_a_runtime(_docx_bytes("HERON")),
            "ledger": _as_sent_by_a_runtime(_xlsx_bytes("OTTER")),
            "rows": _as_sent_by_a_runtime(b"name,animal\nfirst,FALCON\n"),
        }

        _, _, agent_info, _ = agent._prepare_kickoff(
            "Summarize the attachments.", input_files=files
        )

        tool = _read_file_tool(agent_info)
        assert tool is not None
        assert set(tool._files) == {"memo", "ledger", "rows"}
        assert "FALCON" in tool._run(file_name="rows")
