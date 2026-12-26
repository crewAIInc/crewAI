import sys
from types import SimpleNamespace
from unittest.mock import Mock

from crewai_tools.rag.loaders.youtube_channel_loader import YoutubeChannelLoader
from crewai_tools.rag.source_content import SourceContent
import pytest


@pytest.mark.parametrize(
    "url",
    [
        "https://notyoutube.com/@crewai",
        "https://evil.example/youtube.com/@crewai",
        "https://youtube.com.evil.example/@crewai",
        "https://www.youtube.com/@",
        "https://www.youtube.com/watch?v=abc",
    ],
)
def test_lookalike_channel_urls_rejected(url: str) -> None:
    """Channel paths on non-YouTube hosts must not pass validation."""
    with pytest.raises(ValueError, match="Invalid YouTube channel URL"):
        YoutubeChannelLoader().load(SourceContent(url))


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/@crewai",
        "https://youtube.com/channel/UC123",
        "https://m.youtube.com/c/crewai",
        "youtube.com/user/crewai",
    ],
)
def test_real_channel_urls_accepted(url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Real YouTube channel URLs (incl. schemeless) still load."""
    channel = Mock()
    channel.channel_name = "CrewAI"
    channel.channel_id = "UC123"
    channel.video_urls = []
    monkeypatch.setitem(
        sys.modules, "pytube", SimpleNamespace(Channel=lambda _url: channel)
    )

    result = YoutubeChannelLoader().load(SourceContent(url))

    assert result.metadata["channel_name"] == "CrewAI"
    assert result.metadata["num_videos_loaded"] == 0


def test_negative_max_videos_rejected() -> None:
    """A negative limit must not slice videos from the end of the list."""
    with pytest.raises(ValueError, match="max_videos must be non-negative"):
        YoutubeChannelLoader().load(
            SourceContent("https://www.youtube.com/@crewai"), max_videos=-1
        )


def test_max_videos_limits_loaded_videos(monkeypatch: pytest.MonkeyPatch) -> None:
    channel = Mock()
    channel.channel_name = "CrewAI"
    channel.channel_id = "UC123"
    channel.video_urls = [
        "https://www.youtube.com/watch?v=aaa",
        "https://www.youtube.com/watch?v=bbb",
        "https://www.youtube.com/watch?v=ccc",
    ]
    monkeypatch.setitem(
        sys.modules, "pytube", SimpleNamespace(Channel=lambda _url: channel)
    )

    result = YoutubeChannelLoader().load(
        SourceContent("https://www.youtube.com/@crewai"), max_videos=2
    )

    assert result.metadata["num_videos_loaded"] == 2
    assert result.metadata["total_videos"] == 3
