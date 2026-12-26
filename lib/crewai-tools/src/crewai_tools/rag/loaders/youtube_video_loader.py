"""YouTube video loader for extracting transcripts from YouTube videos."""

from typing import Any
from urllib.parse import parse_qs, urlparse

from crewai_tools.rag.base_loader import BaseLoader, LoaderResult
from crewai_tools.rag.source_content import SourceContent


class YoutubeVideoLoader(BaseLoader):
    """Loader for YouTube videos."""

    def load(self, source: SourceContent, **kwargs: Any) -> LoaderResult:  # type: ignore[override]
        """Load and extract transcript from a YouTube video.

        Args:
            source: The source content containing the YouTube URL

        Returns:
            LoaderResult with transcript content

        Raises:
            ImportError: If required YouTube libraries aren't installed
            ValueError: If the URL is not a valid YouTube video URL
        """
        try:
            from youtube_transcript_api import YouTubeTranscriptApi
        except ImportError as e:
            raise ImportError(
                "YouTube support requires youtube-transcript-api. "
                "Install with: uv add youtube-transcript-api"
            ) from e

        video_url = source.source
        video_id = self._extract_video_id(video_url)

        if not video_id:
            raise ValueError(f"Invalid YouTube URL: {video_url}")

        metadata: dict[str, Any] = {
            "source": video_url,
            "video_id": video_id,
            "data_type": "youtube_video",
        }

        try:
            api = YouTubeTranscriptApi()
            transcript_list = api.list(video_id)

            try:
                transcript = transcript_list.find_transcript(["en"])
            except Exception:
                try:
                    transcript = transcript_list.find_generated_transcript(["en"])
                except Exception:
                    transcript = next(iter(transcript_list))

            if transcript:
                metadata["language"] = transcript.language
                metadata["is_generated"] = transcript.is_generated

                transcript_data = transcript.fetch()

                text_content = []
                for entry in transcript_data:
                    text = entry.text.strip() if hasattr(entry, "text") else ""
                    if text:
                        text_content.append(text)

                content = " ".join(text_content)

                try:
                    from pytube import YouTube  # type: ignore[import-untyped]

                    yt = YouTube(video_url)
                    metadata["title"] = yt.title
                    metadata["author"] = yt.author
                    metadata["length_seconds"] = yt.length
                    metadata["description"] = (
                        yt.description[:500] if yt.description else None
                    )

                    if yt.title:
                        content = f"Title: {yt.title}\n\nAuthor: {yt.author or 'Unknown'}\n\nTranscript:\n{content}"
                except Exception:  # noqa: S110
                    pass
            else:
                raise ValueError(
                    f"No transcript available for YouTube video: {video_id}"
                )

        except Exception as e:
            raise ValueError(
                f"Unable to extract transcript from YouTube video {video_id}: {e!s}"
            ) from e

        return LoaderResult(
            content=content,
            source=video_url,
            metadata=metadata,
            doc_id=self.generate_doc_id(source_ref=video_url, content=content),
        )

    @staticmethod
    def _extract_video_id(url: str) -> str | None:
        """Extract video ID from various YouTube URL formats.

        The host must be a real YouTube host: a substring/regex search
        also accepts lookalikes such as ``notyoutube.com/watch?v=...``
        or a ``youtube.com/watch`` path embedded in another site's URL
        (the channel loader already validates its host this way).
        """
        candidate = url if "://" in url else f"https://{url}"
        try:
            parsed = urlparse(candidate)
        except Exception:  # noqa: S110
            return None
        hostname = (parsed.hostname or "").lower()
        segments = [segment for segment in parsed.path.split("/") if segment]

        if hostname == "youtu.be":
            return segments[0] if segments else None
        if hostname != "youtube.com" and not hostname.endswith(".youtube.com"):
            return None
        if parsed.path == "/watch":
            values = parse_qs(parsed.query).get("v")
            return values[0] if values and values[0] else None
        if len(segments) >= 2 and segments[0] in ("embed", "v", "shorts", "live"):
            return segments[1]
        return None
