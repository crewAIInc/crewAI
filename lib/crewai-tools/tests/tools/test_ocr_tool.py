import pytest

from crewai_tools import OCRTool


def test_without_an_llm_it_reads_with_gpt_6_luna_at_the_default_temperature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GPT-6 Luna rejects any temperature but the default with a 400."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    llm = OCRTool().llm

    assert llm.model == "gpt-6-luna"
    assert llm.temperature is None


def test_local_png_data_uri_is_labeled_image_png(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A local PNG must not be labeled image/jpeg in the data URI."""
    from unittest.mock import MagicMock

    monkeypatch.chdir(tmp_path)
    (tmp_path / "scan.png").write_bytes(b"fake-image-bytes")
    tool = OCRTool()
    llm = MagicMock()
    llm.call.return_value = "extracted"
    tool.llm = llm

    assert tool._run(image_path_url="scan.png") == "extracted"
    messages = llm.call.call_args.kwargs["messages"]
    url = messages[1]["content"][0]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
