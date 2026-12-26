"""Tests for RagTool.add() method with various data_type values."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, Mock, patch

import pytest

from crewai_tools.rag.data_types import DataType
from crewai_tools.tools.rag.rag_tool import RagTool


@pytest.fixture(autouse=True)
def allow_tmp_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow absolute paths outside CWD (e.g. /tmp/) for these data-type tests.

    Path validation is tested separately in test_rag_tool_path_validation.py.
    """
    monkeypatch.setenv("CREWAI_TOOLS_ALLOW_UNSAFE_PATHS", "true")


@pytest.fixture
def mock_rag_client() -> MagicMock:
    """Create a mock RAG client for testing."""
    mock_client = MagicMock()
    mock_client.get_or_create_collection = MagicMock(return_value=None)
    mock_client.add_documents = MagicMock(return_value=None)
    mock_client.search = MagicMock(return_value=[])
    return mock_client


@pytest.fixture
def rag_tool(mock_rag_client: MagicMock) -> RagTool:
    """Create a RagTool instance with mocked client."""
    with (
        patch(
            "crewai_tools.adapters.crewai_rag_adapter.get_rag_client",
            return_value=mock_rag_client,
        ),
        patch(
            "crewai_tools.adapters.crewai_rag_adapter.create_client",
            return_value=mock_rag_client,
        ),
    ):
        return RagTool()


class TestDataTypeFileAlias:
    """Tests for data_type='file' alias."""

    def test_file_alias_with_existing_file(
        self, rag_tool: RagTool, mock_rag_client: MagicMock
    ) -> None:
        """Test that data_type='file' works with existing files."""
        with TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.txt"
            test_file.write_text("Test content for file alias.")

            rag_tool.add(path=str(test_file), data_type="file")

            assert mock_rag_client.add_documents.called

    def test_file_alias_with_nonexistent_file_raises_error(
        self, rag_tool: RagTool
    ) -> None:
        """Test that data_type='file' raises FileNotFoundError for missing files."""
        with pytest.raises(FileNotFoundError, match="File does not exist"):
            rag_tool.add(path="nonexistent/path/to/file.pdf", data_type="file")

    def test_file_alias_with_path_keyword(
        self, rag_tool: RagTool, mock_rag_client: MagicMock
    ) -> None:
        """Test that path keyword argument works with data_type='file'."""
        with TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "document.txt"
            test_file.write_text("Content via path keyword.")

            rag_tool.add(data_type="file", path=str(test_file))

            assert mock_rag_client.add_documents.called

    def test_file_alias_with_file_path_keyword(
        self, rag_tool: RagTool, mock_rag_client: MagicMock
    ) -> None:
        """Test that file_path keyword argument works with data_type='file'."""
        with TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "document.txt"
            test_file.write_text("Content via file_path keyword.")

            rag_tool.add(data_type="file", file_path=str(test_file))

            assert mock_rag_client.add_documents.called


class TestDataTypeStringValues:
    """Tests for data_type as string values matching DataType enum."""

    def test_pdf_file_string(
        self, rag_tool: RagTool, mock_rag_client: MagicMock
    ) -> None:
        """Test data_type='pdf_file' with existing PDF file."""
        with TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.pdf"
            test_file.write_bytes(
                b"%PDF-1.4\n1 0 obj\n<<\n/Type /Catalog\n>>\nendobj\ntrailer\n"
                b"<<\n/Root 1 0 R\n>>\n%%EOF"
            )

            # Mock the PDF loader to avoid actual PDF parsing
            with patch(
                "crewai_tools.adapters.crewai_rag_adapter.DataType.get_loader"
            ) as mock_loader:
                mock_loader_instance = MagicMock()
                mock_loader_instance.load.return_value = MagicMock(
                    content="PDF content", metadata={}, doc_id="test-id"
                )
                mock_loader.return_value = mock_loader_instance

                rag_tool.add(path=str(test_file), data_type="pdf_file")

                assert mock_rag_client.add_documents.called

    def test_text_file_string(
        self, rag_tool: RagTool, mock_rag_client: MagicMock
    ) -> None:
        """Test data_type='text_file' with existing text file."""
        with TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.txt"
            test_file.write_text("Plain text content.")

            rag_tool.add(path=str(test_file), data_type="text_file")

            assert mock_rag_client.add_documents.called

    def test_csv_string(self, rag_tool: RagTool, mock_rag_client: MagicMock) -> None:
        """Test data_type='csv' with existing CSV file."""
        with TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.csv"
            test_file.write_text("name,value\nfoo,1\nbar,2")

            rag_tool.add(path=str(test_file), data_type="csv")

            assert mock_rag_client.add_documents.called

    def test_json_string(self, rag_tool: RagTool, mock_rag_client: MagicMock) -> None:
        """Test data_type='json' with existing JSON file."""
        with TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.json"
            test_file.write_text('{"key": "value", "items": [1, 2, 3]}')

            rag_tool.add(path=str(test_file), data_type="json")

            assert mock_rag_client.add_documents.called

    def test_xml_string(self, rag_tool: RagTool, mock_rag_client: MagicMock) -> None:
        """Test data_type='xml' with existing XML file."""
        with TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.xml"
            test_file.write_text('<?xml version="1.0"?><root><item>value</item></root>')

            rag_tool.add(path=str(test_file), data_type="xml")

            assert mock_rag_client.add_documents.called

    def test_mdx_string(self, rag_tool: RagTool, mock_rag_client: MagicMock) -> None:
        """Test data_type='mdx' with existing MDX file."""
        with TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.mdx"
            test_file.write_text("# Heading\n\nSome markdown content.")

            rag_tool.add(path=str(test_file), data_type="mdx")

            assert mock_rag_client.add_documents.called

    def test_text_string(self, rag_tool: RagTool, mock_rag_client: MagicMock) -> None:
        """Test data_type='text' with raw text content."""
        rag_tool.add("This is raw text content.", data_type="text")

        assert mock_rag_client.add_documents.called

    def test_directory_string(
        self, rag_tool: RagTool, mock_rag_client: MagicMock
    ) -> None:
        """Test data_type='directory' with existing directory."""
        with TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "file1.txt").write_text("Content 1")
            (Path(tmpdir) / "file2.txt").write_text("Content 2")

            rag_tool.add(path=tmpdir, data_type="directory")

            assert mock_rag_client.add_documents.called


class TestDataTypeEnumValues:
    """Tests for data_type as DataType enum values."""

    def test_datatype_file_enum_with_existing_file(
        self, rag_tool: RagTool, mock_rag_client: MagicMock
    ) -> None:
        """Test data_type=DataType.FILE with existing file (auto-detect)."""
        with TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.txt"
            test_file.write_text("File enum auto-detect content.")

            rag_tool.add(str(test_file), data_type=DataType.FILE)

            assert mock_rag_client.add_documents.called

    def test_datatype_file_enum_with_nonexistent_file_raises_error(
        self, rag_tool: RagTool
    ) -> None:
        """Test data_type=DataType.FILE raises FileNotFoundError for missing files."""
        with pytest.raises(FileNotFoundError, match="File does not exist"):
            rag_tool.add("nonexistent/file.pdf", data_type=DataType.FILE)

    def test_datatype_pdf_file_enum(
        self, rag_tool: RagTool, mock_rag_client: MagicMock
    ) -> None:
        """Test data_type=DataType.PDF_FILE with existing file."""
        with TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.pdf"
            test_file.write_bytes(
                b"%PDF-1.4\n1 0 obj\n<<\n/Type /Catalog\n>>\nendobj\ntrailer\n"
                b"<<\n/Root 1 0 R\n>>\n%%EOF"
            )

            with patch(
                "crewai_tools.adapters.crewai_rag_adapter.DataType.get_loader"
            ) as mock_loader:
                mock_loader_instance = MagicMock()
                mock_loader_instance.load.return_value = MagicMock(
                    content="PDF content", metadata={}, doc_id="test-id"
                )
                mock_loader.return_value = mock_loader_instance

                rag_tool.add(str(test_file), data_type=DataType.PDF_FILE)

                assert mock_rag_client.add_documents.called

    def test_datatype_text_file_enum(
        self, rag_tool: RagTool, mock_rag_client: MagicMock
    ) -> None:
        """Test data_type=DataType.TEXT_FILE with existing file."""
        with TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.txt"
            test_file.write_text("Text file content.")

            rag_tool.add(str(test_file), data_type=DataType.TEXT_FILE)

            assert mock_rag_client.add_documents.called

    def test_datatype_text_enum(
        self, rag_tool: RagTool, mock_rag_client: MagicMock
    ) -> None:
        """Test data_type=DataType.TEXT with raw text."""
        rag_tool.add("Raw text using enum.", data_type=DataType.TEXT)

        assert mock_rag_client.add_documents.called

    def test_datatype_directory_enum(
        self, rag_tool: RagTool, mock_rag_client: MagicMock
    ) -> None:
        """Test data_type=DataType.DIRECTORY with existing directory."""
        with TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "file.txt").write_text("Directory file content.")

            rag_tool.add(tmpdir, data_type=DataType.DIRECTORY)

            assert mock_rag_client.add_documents.called


class TestInvalidDataType:
    """Tests for invalid data_type values."""

    def test_invalid_string_data_type_raises_error(self, rag_tool: RagTool) -> None:
        """Test that invalid string data_type raises ValueError."""
        with pytest.raises(ValueError, match="Invalid data_type"):
            rag_tool.add("some content", data_type="invalid_type")

    def test_invalid_data_type_error_message_contains_valid_values(
        self, rag_tool: RagTool
    ) -> None:
        """Test that error message lists valid data_type values."""
        with pytest.raises(ValueError) as exc_info:
            rag_tool.add("some content", data_type="not_a_type")

        error_message = str(exc_info.value)
        assert "file" in error_message
        assert "pdf_file" in error_message
        assert "text_file" in error_message


class TestFileExistenceValidation:
    """Tests for file existence validation."""

    def test_pdf_file_not_found_raises_error(self, rag_tool: RagTool) -> None:
        """Test that non-existent PDF file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="File does not exist"):
            rag_tool.add(path="nonexistent.pdf", data_type="pdf_file")

    def test_text_file_not_found_raises_error(self, rag_tool: RagTool) -> None:
        """Test that non-existent text file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="File does not exist"):
            rag_tool.add(path="nonexistent.txt", data_type="text_file")

    def test_csv_file_not_found_raises_error(self, rag_tool: RagTool) -> None:
        """Test that non-existent CSV file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="File does not exist"):
            rag_tool.add(path="nonexistent.csv", data_type="csv")

    def test_json_file_not_found_raises_error(self, rag_tool: RagTool) -> None:
        """Test that non-existent JSON file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="File does not exist"):
            rag_tool.add(path="nonexistent.json", data_type="json")

    def test_xml_file_not_found_raises_error(self, rag_tool: RagTool) -> None:
        """Test that non-existent XML file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="File does not exist"):
            rag_tool.add(path="nonexistent.xml", data_type="xml")

    def test_docx_file_not_found_raises_error(self, rag_tool: RagTool) -> None:
        """Test that non-existent DOCX file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="File does not exist"):
            rag_tool.add(path="nonexistent.docx", data_type="docx")

    def test_mdx_file_not_found_raises_error(self, rag_tool: RagTool) -> None:
        """Test that non-existent MDX file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="File does not exist"):
            rag_tool.add(path="nonexistent.mdx", data_type="mdx")

    def test_directory_not_found_raises_error(self, rag_tool: RagTool) -> None:
        """Test that non-existent directory raises ValueError."""
        with pytest.raises(ValueError, match="Directory does not exist"):
            rag_tool.add(path="nonexistent/directory", data_type="directory")


class TestKeywordArgumentVariants:
    """Tests for different keyword argument combinations."""

    def test_positional_argument_with_data_type(
        self, rag_tool: RagTool, mock_rag_client: MagicMock
    ) -> None:
        """Test positional argument with data_type."""
        with TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.txt"
            test_file.write_text("Positional arg content.")

            rag_tool.add(str(test_file), data_type="text_file")

            assert mock_rag_client.add_documents.called

    def test_path_keyword_with_data_type(
        self, rag_tool: RagTool, mock_rag_client: MagicMock
    ) -> None:
        """Test path keyword argument with data_type."""
        with TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.txt"
            test_file.write_text("Path keyword content.")

            rag_tool.add(path=str(test_file), data_type="text_file")

            assert mock_rag_client.add_documents.called

    def test_file_path_keyword_with_data_type(
        self, rag_tool: RagTool, mock_rag_client: MagicMock
    ) -> None:
        """Test file_path keyword argument with data_type."""
        with TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.txt"
            test_file.write_text("File path keyword content.")

            rag_tool.add(file_path=str(test_file), data_type="text_file")

            assert mock_rag_client.add_documents.called

    def test_directory_path_keyword(
        self, rag_tool: RagTool, mock_rag_client: MagicMock
    ) -> None:
        """Test directory_path keyword argument."""
        with TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "file.txt").write_text("Directory content.")

            rag_tool.add(directory_path=tmpdir)

            assert mock_rag_client.add_documents.called


class TestAutoDetection:
    """Tests for auto-detection of data type from content."""

    def test_auto_detect_nonexistent_file_raises_error(self, rag_tool: RagTool) -> None:
        """Test that auto-detection raises FileNotFoundError for missing files."""
        with pytest.raises(FileNotFoundError, match="File does not exist"):
            rag_tool.add("path/to/document.pdf")

    def test_auto_detect_txt_file(
        self, rag_tool: RagTool, mock_rag_client: MagicMock
    ) -> None:
        """Test auto-detection of .txt file type."""
        with TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "auto.txt"
            test_file.write_text("Auto-detected text file.")

            # No data_type specified - should auto-detect
            rag_tool.add(str(test_file))

            assert mock_rag_client.add_documents.called

    def test_auto_detect_csv_file(
        self, rag_tool: RagTool, mock_rag_client: MagicMock
    ) -> None:
        """Test auto-detection of .csv file type."""
        with TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "auto.csv"
            test_file.write_text("col1,col2\nval1,val2")

            rag_tool.add(str(test_file))

            assert mock_rag_client.add_documents.called

    def test_auto_detect_json_file(
        self, rag_tool: RagTool, mock_rag_client: MagicMock
    ) -> None:
        """Test auto-detection of .json file type."""
        with TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "auto.json"
            test_file.write_text('{"auto": "detected"}')

            rag_tool.add(str(test_file))

            assert mock_rag_client.add_documents.called

    def test_auto_detect_directory(
        self, rag_tool: RagTool, mock_rag_client: MagicMock
    ) -> None:
        """Test auto-detection of directory type."""
        with TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "file.txt").write_text("Auto-detected directory.")

            rag_tool.add(tmpdir)

            assert mock_rag_client.add_documents.called

    def test_auto_detect_raw_text(
        self, rag_tool: RagTool, mock_rag_client: MagicMock
    ) -> None:
        """Test auto-detection of raw text (non-file content)."""
        rag_tool.add("Just some raw text content")

        assert mock_rag_client.add_documents.called


class TestMetadataHandling:
    """Tests for metadata handling with data_type."""

    def test_metadata_passed_to_documents(
        self, rag_tool: RagTool, mock_rag_client: MagicMock
    ) -> None:
        """Test that metadata is properly passed to documents."""
        with TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.txt"
            test_file.write_text("Content with metadata.")

            rag_tool.add(
                path=str(test_file),
                data_type="text_file",
                metadata={"custom_key": "custom_value"},
            )

            assert mock_rag_client.add_documents.called
            call_args = mock_rag_client.add_documents.call_args
            documents = call_args.kwargs.get("documents", call_args.args[0] if call_args.args else [])

            # Check that at least one document has the custom metadata
            assert any(
                doc.get("metadata", {}).get("custom_key") == "custom_value"
                for doc in documents
            )


class TestJSONLIngestion:
    """JSONL registration works through the public RagTool API."""

    @pytest.mark.parametrize(
        ("extension", "data_type"),
        [
            (".jsonl", None),
            (".ndjson", None),
            (".txt", "jsonl"),
            (".txt", DataType.JSONL),
            (".jsonl", "file"),
        ],
    )
    def test_add_records(
        self,
        rag_tool: RagTool,
        mock_rag_client: MagicMock,
        tmp_path: Path,
        extension: str,
        data_type: str | DataType | None,
    ) -> None:
        """Store the real loader's records and metadata, not just a mock result."""
        lines = ['{"name": "first", "active": true}', '{"items": [1, null]}', '"last"']
        path = tmp_path / f"records{extension}"
        path.write_text("\n".join(lines), encoding="utf-8")

        rag_tool.add(path, data_type=data_type, metadata={"dataset": "example"})

        mock_rag_client.add_documents.assert_called_once()
        documents = mock_rag_client.add_documents.call_args.kwargs["documents"]
        assert [
            line
            for document in documents
            for line in document["content"].splitlines()
            if line.strip()
        ] == lines
        for document in documents:
            metadata = document["metadata"]
            assert metadata["data_type"] == str(DataType.JSONL)
            assert metadata["format"] == "jsonl"
            assert metadata["record_count"] == 3
            assert metadata["dataset"] == "example"
            assert metadata["source"] == str(path)

    @pytest.mark.parametrize("extension", [".jsonl", ".ndjson"])
    @pytest.mark.parametrize("data_type", [None, "jsonl", DataType.JSONL])
    def test_missing_file(
        self,
        rag_tool: RagTool,
        tmp_path: Path,
        extension: str,
        data_type: str | DataType | None,
    ) -> None:
        """Missing JSONL paths fail consistently for explicit and inferred types."""
        with pytest.raises(FileNotFoundError, match="File does not exist"):
            rag_tool.add(path=tmp_path / f"missing{extension}", data_type=data_type)

    def test_directory_discovers_jsonl(
        self, rag_tool: RagTool, mock_rag_client: MagicMock, tmp_path: Path
    ) -> None:
        """Directory ingestion uses the same JSONL loader registry."""
        path = tmp_path / "records.ndjson"
        path.write_text('{"first": 1}\n{"second": 2}', encoding="utf-8")

        rag_tool.add(tmp_path)

        mock_rag_client.add_documents.assert_called_once()
        documents = mock_rag_client.add_documents.call_args.kwargs["documents"]
        assert [
            line
            for document in documents
            for line in document["content"].splitlines()
            if line.strip()
        ] == ['{"first": 1}', '{"second": 2}']
        assert all(doc["metadata"]["record_count"] == 2 for doc in documents)


class TestNotebookIngestion:
    """Notebook registration works through the public RagTool API."""

    NOTEBOOK = {
        "nbformat": 4,
        "cells": [
            {"cell_type": "markdown", "source": "# Sales"},
            {"cell_type": "code", "source": ["import pandas as pd\n", "pd.Series()"]},
        ],
    }
    LINES = [
        "[cell 1: markdown]",
        "# Sales",
        "[cell 2: code]",
        "import pandas as pd",
        "pd.Series()",
    ]

    @pytest.mark.parametrize(
        ("extension", "data_type"),
        [
            (".ipynb", None),
            (".txt", "notebook"),
            (".txt", DataType.NOTEBOOK),
            (".ipynb", "file"),
        ],
    )
    def test_add_cells(
        self,
        rag_tool: RagTool,
        mock_rag_client: MagicMock,
        tmp_path: Path,
        extension: str,
        data_type: str | DataType | None,
    ) -> None:
        """Store the real loader's cell markers, source, and metadata."""
        path = tmp_path / f"analysis{extension}"
        path.write_text(json.dumps(self.NOTEBOOK), encoding="utf-8")

        rag_tool.add(path, data_type=data_type, metadata={"project": "example"})

        mock_rag_client.add_documents.assert_called_once()
        documents = mock_rag_client.add_documents.call_args.kwargs["documents"]
        assert [
            line
            for document in documents
            for line in document["content"].splitlines()
            if line.strip()
        ] == self.LINES
        for document in documents:
            metadata = document["metadata"]
            assert metadata["data_type"] == str(DataType.NOTEBOOK)
            assert metadata["format"] == "ipynb"
            assert metadata["cell_count"] == 2
            assert metadata["project"] == "example"
            assert metadata["source"] == str(path)

    @pytest.mark.parametrize("data_type", [None, "notebook", DataType.NOTEBOOK])
    def test_missing_file(
        self,
        rag_tool: RagTool,
        tmp_path: Path,
        data_type: str | DataType | None,
    ) -> None:
        """Missing notebook paths fail consistently for explicit and inferred types."""
        with pytest.raises(FileNotFoundError, match="File does not exist"):
            rag_tool.add(path=tmp_path / "missing.ipynb", data_type=data_type)

    def test_directory_discovers_notebook(
        self, rag_tool: RagTool, mock_rag_client: MagicMock, tmp_path: Path
    ) -> None:
        """Directory ingestion uses the same notebook loader registry."""
        path = tmp_path / "analysis.ipynb"
        path.write_text(json.dumps(self.NOTEBOOK), encoding="utf-8")

        rag_tool.add(tmp_path)

        mock_rag_client.add_documents.assert_called_once()
        documents = mock_rag_client.add_documents.call_args.kwargs["documents"]
        assert [
            line
            for document in documents
            for line in document["content"].splitlines()
            if line.strip()
        ] == self.LINES
        assert all(doc["metadata"]["cell_count"] == 2 for doc in documents)


class TestAutoDetectPerItem:
    """Auto-detection must run for every item, not just the first."""

    def test_mixed_file_types_are_detected_individually(
        self, rag_tool: RagTool, mock_rag_client: MagicMock
    ) -> None:
        """add(txt, csv) must not ingest the CSV as plain text.

        The detected type used to be stored in a variable outside the item
        loop, so every item after the first inherited the first item's type:
        the CSV was stored unformatted with data_type TEXT_FILE.
        """
        with TemporaryDirectory() as tmpdir:
            txt_file = Path(tmpdir) / "a.txt"
            txt_file.write_text("hello text")
            csv_file = Path(tmpdir) / "b.csv"
            csv_file.write_text("name,age\nalice,30\nbob,25\n")

            rag_tool.add(str(txt_file), str(csv_file))

            documents = mock_rag_client.add_documents.call_args.kwargs["documents"]
            by_source = {
                Path(doc["metadata"]["source"]).name: doc for doc in documents
            }
            assert by_source["a.txt"]["metadata"]["data_type"] == str(
                DataType.TEXT_FILE
            )
            assert by_source["b.csv"]["metadata"]["data_type"] == str(DataType.CSV)
            assert by_source["b.csv"]["content"].startswith("Headers: name | age")
