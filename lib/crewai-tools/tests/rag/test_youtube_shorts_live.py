import pytest

from crewai_tools.rag.loaders.youtube_video_loader import YoutubeVideoLoader


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/shorts/abcdefghijk",
        "https://m.youtube.com/live/abcdefghijk?feature=share",
        "https://www.youtube.com/watch?v=abcdefghijk",
        "https://youtu.be/abcdefghijk",
    ],
)
def test_extract_video_id_from_youtube_urls(url):
    assert YoutubeVideoLoader._extract_video_id(url) == "abcdefghijk"


def test_does_not_accept_unrelated_host_for_short_video_path():
    assert YoutubeVideoLoader._extract_video_id("https://example.com/shorts/abcdefghijk") is None
