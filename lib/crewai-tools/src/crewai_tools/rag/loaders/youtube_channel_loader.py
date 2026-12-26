"""YouTube channel loader for extracting content from YouTube channels."""

import re
from typing import Any
from urllib.parse import urlparse

from crewai_tools.rag.base_loader import BaseLoader, LoaderResult
from crewai_tools.rag.source_content import SourceContent


class YoutubeChannelLoader(BaseLoader):
    """Loader for YouTube channels."""

    def load(self, source: SourceContent, **kwargs: Any) -> LoaderResult:  # type: ignore[override]
        """Load and extract content from a YouTube channel.

        Args:
            source: The source content containing the YouTube channel URL

        Returns:
            LoaderResult with channel content

        Raises:
            ImportError: If required YouTube libraries aren't installed
            ValueError: If the URL is not a valid YouTube channel URL
        """
        channel_url = source.source

        if not self._is_valid_channel_url(channel_url):
            raise ValueError(f"Invalid YouTube channel URL: {channel_url}")

        # A negative limit would slice as "all but the last N" and load
        # nearly the whole channel, so reject it before fetching.
        max_videos = kwargs.get("max_videos", 10)
        if (
            isinstance(max_videos, bool)
            or not isinstance(max_videos, int)
            or max_videos < 0
        ):
            raise ValueError(
                f"max_videos must be a non-negative integer, got {max_videos!r}"
            )

        try:
            from pytube import Channel  # type: ignore[import-untyped]
        except ImportError as e:
            raise ImportError(
                "YouTube channel support requires pytube. Install with: uv add pytube"
            ) from e

        metadata: dict[str, Any] = {
            "source": channel_url,
            "data_type": "youtube_channel",
        }

        try:
            channel = Channel(channel_url)

            metadata["channel_name"] = channel.channel_name
            metadata["channel_id"] = channel.channel_id

            video_urls = list(channel.video_urls)[:max_videos]
            metadata["num_videos_loaded"] = len(video_urls)
            metadata["total_videos"] = len(list(channel.video_urls))

            content_parts = [
                f"YouTube Channel: {channel.channel_name}",
                f"Channel ID: {channel.channel_id}",
                f"Total Videos: {metadata['total_videos']}",
                f"Videos Loaded: {metadata['num_videos_loaded']}",
                "\n--- Video Summaries ---\n",
            ]

            try:
                from pytube import YouTube
                from youtube_transcript_api import YouTubeTranscriptApi

                for i, video_url in enumerate(video_urls, 1):
                    try:
                        video_id = self._extract_video_id(video_url)
                        if not video_id:
                            continue
                        yt = YouTube(video_url)
                        title = yt.title or f"Video {i}"
                        description = (
                            yt.description[:200] if yt.description else "No description"
                        )

                        content_parts.append(f"\n{i}. {title}")
                        content_parts.append(f"   URL: {video_url}")
                        content_parts.append(f"   Description: {description}...")

                        try:
                            api = YouTubeTranscriptApi()
                            transcript_list = api.list(video_id)

                            try:
                                transcript = transcript_list.find_transcript(["en"])
                            except Exception:
                                try:
                                    transcript = (
                                        transcript_list.find_generated_transcript(
                                            ["en"]
                                        )
                                    )
                                except Exception:
                                    transcript = next(iter(transcript_list))

                            if transcript:
                                transcript_data = transcript.fetch()
                                text_parts = []
                                char_count = 0
                                for entry in transcript_data:
                                    text = (
                                        entry.text.strip()
                                        if hasattr(entry, "text")
                                        else ""
                                    )
                                    if text:
                                        text_parts.append(text)
                                        char_count += len(text)
                                        if char_count > 500:
                                            break

                                if text_parts:
                                    preview = " ".join(text_parts)[:500]
                                    content_parts.append(
                                        f"   Transcript Preview: {preview}..."
                                    )
                        except Exception:
                            content_parts.append("   Transcript: Not available")

                    except Exception as e:
                        content_parts.append(f"\n{i}. Error loading video: {e!s}")

            except ImportError:
                for i, video_url in enumerate(video_urls, 1):
                    content_parts.append(f"\n{i}. {video_url}")

            content = "\n".join(content_parts)

        except Exception as e:
            raise ValueError(
                f"Unable to load YouTube channel {channel_url}: {e!s}"
            ) from e

        return LoaderResult(
            content=content,
            source=channel_url,
            metadata=metadata,
            doc_id=self.generate_doc_id(source_ref=channel_url, content=content),
        )

    @staticmethod
    def _is_valid_channel_url(url: str) -> bool:
        """Return True only for channel paths on a real YouTube host.

        A substring check would also accept lookalike hosts such as
        ``notyoutube.com/@handle`` or a ``youtube.com/@handle`` path
        embedded in another site's URL.
        """
        candidate = url if "://" in url else f"https://{url}"
        parsed = urlparse(candidate)
        hostname = (parsed.hostname or "").lower()
        if hostname != "youtube.com" and not hostname.endswith(".youtube.com"):
            return False
        return any(
            parsed.path.startswith(prefix) and len(parsed.path) > len(prefix)
            for prefix in ("/channel/", "/c/", "/@", "/user/")
        )

    @staticmethod
    def _extract_video_id(url: str) -> str | None:
        """Extract video ID from YouTube URL."""
        patterns = [
            r"(?:youtube\.com\/watch\?v=|youtu\.be\/|youtube\.com\/embed\/|youtube\.com\/v\/)([^&\n?#]+)",
        ]

        for pattern in patterns:
            match = re.search(pattern, url)
            if match:
                return match.group(1)

        return None
