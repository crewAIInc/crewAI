import pytest

from crewai_tools.rag.loaders.youtube_video_loader import YoutubeVideoLoader


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtu.be/dQw4w9WgXcQ",
        "https://www.youtube.com/embed/dQw4w9WgXcQ",
        "https://www.youtube.com/shorts/dQw4w9WgXcQ",
        "https://www.youtube.com/shorts/dQw4w9WgXcQ?feature=share",
        "https://www.youtube.com/live/dQw4w9WgXcQ?feature=share",
    ],
)
def test_extract_video_id_supported_url_formats(url: str) -> None:
    assert YoutubeVideoLoader._extract_video_id(url) == "dQw4w9WgXcQ"


def test_extract_video_id_rejects_non_video_url() -> None:
    assert (
        YoutubeVideoLoader._extract_video_id("https://www.youtube.com/@example")
        is None
    )


@pytest.mark.parametrize(
    "url",
    [
        "https://notyoutube.com/watch?v=dQw4w9WgXcQ",
        "https://evil.example/youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtube.com.evil.example/watch?v=dQw4w9WgXcQ",
        "https://notyoutu.be/dQw4w9WgXcQ",
    ],
)
def test_extract_video_id_rejects_lookalike_hosts(url: str) -> None:
    assert YoutubeVideoLoader._extract_video_id(url) is None
