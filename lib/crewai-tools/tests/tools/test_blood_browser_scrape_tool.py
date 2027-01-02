from subprocess import CompletedProcess
from unittest.mock import Mock, patch

import pytest

from crewai_tools import BloodBrowserScrapeTool
from crewai_tools.tools import BloodBrowserScrapeTool as ToolsExport


def test_exports_match():
    assert BloodBrowserScrapeTool is ToolsExport


def test_missing_url_raises():
    tool = BloodBrowserScrapeTool()
    with pytest.raises(ValueError, match="Website URL must be provided"):
        tool._run()


def test_invalid_output_format_raises():
    tool = BloodBrowserScrapeTool(website_url="https://example.com")
    with pytest.raises(ValueError, match="Unsupported output_format"):
        tool._run(output_format="pdf")  # type: ignore[arg-type]


def test_missing_executable_raises(monkeypatch):
    monkeypatch.delenv("BLOOD_BROWSER_PATH", raising=False)
    monkeypatch.setattr(
        "crewai_tools.tools.blood_browser_tool.blood_browser_scrape_tool.shutil.which",
        lambda _name: None,
    )
    tool = BloodBrowserScrapeTool()
    with pytest.raises(RuntimeError, match="Blood Browser executable not found"):
        tool._run(website_url="https://example.com")


def test_server_url_mode_posts_to_endpoint():
    mock_resp = Mock()
    mock_resp.text = "# Example Domain"
    mock_resp.raise_for_status = Mock()

    with (
        patch(
            "crewai_tools.tools.blood_browser_tool.blood_browser_scrape_tool.validate_url",
            return_value="https://example.com",
        ) as mock_validate,
        patch(
            "crewai_tools.tools.blood_browser_tool.blood_browser_scrape_tool.requests.post",
            return_value=mock_resp,
        ) as mock_post,
    ):
        tool = BloodBrowserScrapeTool(server_url="http://127.0.0.1:9222/")
        out = tool._run(website_url="https://example.com", output_format="markdown")

    assert out == "# Example Domain"
    mock_validate.assert_called_once_with("https://example.com")
    mock_post.assert_called_once_with(
        "http://127.0.0.1:9222/v1/markdown",
        json={"url": "https://example.com"},
        timeout=30,
    )


def test_cli_mode_invokes_blood_browser_subprocess():
    completed = CompletedProcess(
        args=["/usr/bin/blood-browser", "html", "https://example.com"],
        returncode=0,
        stdout="<html><body>Hi</body></html>",
        stderr="",
    )
    with (
        patch(
            "crewai_tools.tools.blood_browser_tool.blood_browser_scrape_tool.validate_url",
            return_value="https://example.com",
        ),
        patch(
            "crewai_tools.tools.blood_browser_tool.blood_browser_scrape_tool.subprocess.run",
            return_value=completed,
        ) as mock_run,
    ):
        tool = BloodBrowserScrapeTool(blood_path="/usr/bin/blood-browser")
        out = tool._run(website_url="https://example.com", output_format="html")

    assert out == "<html><body>Hi</body></html>"
    mock_run.assert_called_once_with(
        ["/usr/bin/blood-browser", "html", "https://example.com"],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
