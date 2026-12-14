from pathlib import Path
from unittest.mock import MagicMock, patch
import urllib.error
import xml.etree.ElementTree as ET

from crewai_tools import ArxivPaperTool
import pytest


@pytest.fixture
def tool():
    return ArxivPaperTool(download_pdfs=False)


def mock_arxiv_response():
    return """<?xml version="1.0" encoding="UTF-8"?>
        <feed xmlns="http://www.w3.org/2005/Atom">
            <entry>
                <id>http://arxiv.org/abs/1234.5678</id>
                <title>Sample Paper</title>
                <summary>This is a summary of the sample paper.</summary>
                <published>2022-01-01T00:00:00Z</published>
                <author><name>John Doe</name></author>
                <link title="pdf" href="http://arxiv.org/pdf/1234.5678.pdf"/>
            </entry>
        </feed>"""


@patch("urllib.request.urlopen")
def test_fetch_arxiv_data(mock_urlopen, tool):
    mock_response = MagicMock()
    mock_response.status = 200
    mock_response.read.return_value = mock_arxiv_response().encode("utf-8")
    mock_urlopen.return_value.__enter__.return_value = mock_response

    results = tool.fetch_arxiv_data("transformer", 1)
    assert isinstance(results, list)
    assert results[0]["title"] == "Sample Paper"


@patch("urllib.request.urlopen", side_effect=urllib.error.URLError("Timeout"))
def test_fetch_arxiv_data_network_error(mock_urlopen, tool):
    with pytest.raises(urllib.error.URLError):
        tool.fetch_arxiv_data("transformer", 1)


@patch("urllib.request.urlretrieve")
def test_download_pdf_success(mock_urlretrieve):
    tool = ArxivPaperTool()
    tool.download_pdf("http://arxiv.org/pdf/1234.5678.pdf", Path("test.pdf"))
    mock_urlretrieve.assert_called_once()


@patch("urllib.request.urlretrieve", side_effect=OSError("Permission denied"))
def test_download_pdf_oserror(mock_urlretrieve):
    tool = ArxivPaperTool()
    with pytest.raises(OSError):
        tool.download_pdf(
            "http://arxiv.org/pdf/1234.5678.pdf", Path("/restricted/test.pdf")
        )


@patch("urllib.request.urlopen")
@patch("urllib.request.urlretrieve")
def test_run_with_download(mock_urlretrieve, mock_urlopen):
    mock_response = MagicMock()
    mock_response.status = 200
    mock_response.read.return_value = mock_arxiv_response().encode("utf-8")
    mock_urlopen.return_value.__enter__.return_value = mock_response

    tool = ArxivPaperTool(download_pdfs=True)
    output = tool._run("transformer", 1)
    assert "Title: Sample Paper" in output
    mock_urlretrieve.assert_called_once()


@patch("urllib.request.urlopen")
def test_run_no_download(mock_urlopen):
    mock_response = MagicMock()
    mock_response.status = 200
    mock_response.read.return_value = mock_arxiv_response().encode("utf-8")
    mock_urlopen.return_value.__enter__.return_value = mock_response

    tool = ArxivPaperTool(download_pdfs=False)
    result = tool._run("transformer", 1)
    assert "Title: Sample Paper" in result


@patch("pathlib.Path.mkdir")
def test_validate_save_path_creates_directory(mock_mkdir):
    path = ArxivPaperTool._validate_save_path("new_folder")
    mock_mkdir.assert_called_once_with(parents=True, exist_ok=True)
    assert isinstance(path, Path)


@patch("urllib.request.urlopen")
def test_run_handles_exception(mock_urlopen):
    mock_urlopen.side_effect = Exception("API failure")
    tool = ArxivPaperTool()
    result = tool._run("transformer", 1)
    assert "Failed to fetch or download Arxiv papers" in result


@patch("urllib.request.urlopen")
def test_invalid_xml_response(mock_urlopen, tool):
    mock_response = MagicMock()
    mock_response.read.return_value = b"<invalid><xml>"
    mock_response.status = 200
    mock_urlopen.return_value.__enter__.return_value = mock_response

    with pytest.raises(ET.ParseError):
        tool.fetch_arxiv_data("quantum", 1)


@patch.object(ArxivPaperTool, "fetch_arxiv_data")
def test_run_with_max_results(mock_fetch, tool):
    mock_fetch.return_value = [
        {
            "arxiv_id": f"test_{i}",
            "title": f"Title {i}",
            "summary": "Summary",
            "authors": ["Author"],
            "published_date": "2023-01-01",
            "pdf_url": None,
        }
        for i in range(100)
    ]

    result = tool._run(search_query="test", max_results=100)
    assert result.count("Title:") == 100


@patch.object(ArxivPaperTool, "fetch_arxiv_data")
def test_run_separates_results_with_the_rule(mock_fetch, tool):
    mock_fetch.return_value = [
        {
            "arxiv_id": f"test_{title}",
            "title": title,
            "summary": "Summary",
            "authors": ["Author"],
            "published_date": "2023-01-01",
            "pdf_url": None,
        }
        for title in ("First", "Second")
    ]

    result = tool._run(search_query="test", max_results=2)

    rule = "-" * 80
    between = result.split("Title: First")[1].split("Title: Second")[0]
    assert rule in between
    assert rule + "Title: First" not in result


@pytest.mark.parametrize(
    "title",
    [
        "A " * 200,
        "é" * 150,
        "Исследование мультиагентных систем " * 12,
    ],
)
def test_long_title_pdf_filename_fits_utf8_byte_budget_and_writes(tmp_path, title):
    tool = ArxivPaperTool(
        download_pdfs=True,
        use_title_as_filename=True,
        save_dir=str(tmp_path),
    )
    papers = [
        {
            "arxiv_id": "2501_12345",
            "title": title,
            "summary": "Summary",
            "authors": ["Author"],
            "published_date": "2025-01-01",
            "pdf_url": "http://arxiv.org/pdf/2501.12345.pdf",
        }
    ]

    def fake_download(pdf_url: str, save_path: Path) -> None:
        save_path.write_bytes(b"%PDF-1.4\n")

    with (
        patch.object(ArxivPaperTool, "fetch_arxiv_data", return_value=papers),
        patch.object(ArxivPaperTool, "download_pdf", side_effect=fake_download),
        patch("time.sleep"),
    ):
        output = tool._run("agents", max_results=1)

    assert "Failed to fetch or download Arxiv papers" not in output
    saved_files = list(tmp_path.iterdir())
    assert len(saved_files) == 1
    filename = saved_files[0].name
    assert len(filename.encode("utf-8")) <= 255
    assert filename.endswith("_2501_12345.pdf")


def test_truncated_titles_with_shared_prefix_preserve_distinct_arxiv_ids(tmp_path):
    tool = ArxivPaperTool(
        download_pdfs=True,
        use_title_as_filename=True,
        save_dir=str(tmp_path),
    )
    shared_prefix = "Scaling Multi-Agent Tool Calling Benchmarks " * 8
    papers = [
        {
            "arxiv_id": "2501_00001",
            "title": f"{shared_prefix} Part 1",
            "summary": "Summary 1",
            "authors": ["Author"],
            "published_date": "2025-01-01",
            "pdf_url": "http://arxiv.org/pdf/2501.00001.pdf",
        },
        {
            "arxiv_id": "2501_00002",
            "title": f"{shared_prefix} Part 2",
            "summary": "Summary 2",
            "authors": ["Author"],
            "published_date": "2025-01-02",
            "pdf_url": "http://arxiv.org/pdf/2501.00002.pdf",
        },
    ]

    with (
        patch.object(ArxivPaperTool, "fetch_arxiv_data", return_value=papers),
        patch.object(ArxivPaperTool, "download_pdf") as mock_download,
        patch("time.sleep"),
    ):
        tool._run("agents", max_results=2)

    paths = [call.args[1] for call in mock_download.call_args_list]
    assert len(paths) == 2
    assert paths[0] != paths[1]
    assert all(len(p.name.encode("utf-8")) <= 255 for p in paths)
    assert paths[0].name.endswith("_2501_00001.pdf")
    assert paths[1].name.endswith("_2501_00002.pdf")
