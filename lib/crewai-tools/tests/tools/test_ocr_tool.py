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


@pytest.mark.parametrize(
    ("filename", "signature", "media_type"),
    [
        ("image.png", b"\x89PNG\r\n\x1a\n", "image/png"),
        ("image.gif", b"GIF89a", "image/gif"),
        ("image.webp", b"RIFF\x10\x00\x00\x00WEBP", "image/webp"),
        ("image.jpg", b"\xff\xd8\xff", "image/jpeg"),
    ],
)
def test_local_image_data_url_uses_the_real_media_type(
    tmp_path, monkeypatch: pytest.MonkeyPatch, filename, signature, media_type
) -> None:
    """Local PNG/GIF/WebP files must not be labelled image/jpeg."""
    from unittest.mock import MagicMock

    monkeypatch.chdir(tmp_path)
    (tmp_path / filename).write_bytes(signature + b"\x00" * 16)
    tool = OCRTool()
    tool.llm = MagicMock()
    tool.llm.call.return_value = "text"

    tool._run(image_path_url=filename)

    messages = tool.llm.call.call_args.kwargs["messages"]
    url = messages[1]["content"][0]["image_url"]["url"]
    assert url.startswith(f"data:{media_type};base64,")
