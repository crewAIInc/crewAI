"""Private, temporary storage for deferred tool results."""

from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from secrets import token_urlsafe
from tempfile import TemporaryDirectory


TOOL_RESULT_PREVIEW_LINE_COUNT = 10
TOOL_RESULT_PREVIEW_MAX_CHARS = 2_000
TOOL_RESULT_READ_CONTEXT_WINDOW_RATIO = 0.05
MAX_ARTIFACT_LINE_CHARS = 4_000
_TOOL_RESULT_TEMP_DIR = Path("/tmp")  # noqa: S108 - intentional POSIX temp dir


def _wrap_long_lines(
    lines: list[str], max_chars: int = MAX_ARTIFACT_LINE_CHARS
) -> list[str]:
    """Split lines longer than ``max_chars`` into fixed-width pieces.

    Lines at or below ``max_chars`` (excluding trailing ``\\r``/``\\n``) are
    returned unchanged. Wrapped pieces are separated with ``\\n`` so every
    returned wrapped line fits within ``max_chars`` characters including its
    terminator, while preserving the original line ending on the last piece.
    """
    chunk_width = max_chars - 1
    wrapped: list[str] = []
    for line in lines:
        body = line.rstrip("\r\n")
        if len(body) <= max_chars:
            wrapped.append(line)
            continue
        ending = line[len(body) :]
        for start in range(0, len(body), chunk_width):
            piece = body[start : start + chunk_width]
            is_last = start + chunk_width >= len(body)
            suffix = ending if is_last else "\n"
            wrapped.append(f"{piece}{suffix}")
    return wrapped


@dataclass(frozen=True)
class ToolResultArtifact:
    """An internally-addressable deferred tool result."""

    artifact_id: str
    directory: Path
    relative_path: Path
    file_path: Path
    line_count: int
    estimated_token_count: int
    preview: str
    preview_truncated: bool


class ToolResultArtifactStore:
    """Store tool results outside the conversation for one execution.

    Artifact identifiers are opaque capabilities scoped to this store. Each
    result gets an isolated directory so a pre-bound file tool can expose only
    that result. The temporary directory is removed by :meth:`cleanup` when
    the execution ends.
    """

    def __init__(self, base_dir: Path | None = None) -> None:
        """Create an execution-scoped store under the system temp directory.

        Args:
            base_dir: Parent directory for the private execution directory.
                Intended for tests; production uses ``/tmp`` when available,
                otherwise the platform's system temp directory.
        """
        # Keep potentially large tool output out of the project and user data
        # directories. ``/tmp`` is the conventional ephemeral location on
        # POSIX; retain Python's platform-specific fallback where it is absent.
        directory = (
            str(base_dir)
            if base_dir is not None
            else str(_TOOL_RESULT_TEMP_DIR)
            if _TOOL_RESULT_TEMP_DIR.is_dir()
            else None
        )
        self._temporary_directory = TemporaryDirectory(
            prefix="crewai-tool-results-", dir=directory
        )
        self._directory = Path(self._temporary_directory.name)
        self._artifact_ids: set[str] = set()

    def store(self, content: str, estimated_token_count: int) -> ToolResultArtifact:
        """Persist content and return its internal binding details.

        Args:
            content: Tool result text to store.
            estimated_token_count: Token count already produced for this content.
        """
        artifact_id = f"tool-result-{token_urlsafe(16)}"
        artifact_directory = self._directory / artifact_id
        artifact_directory.mkdir(mode=0o700)
        path = artifact_directory / "result.md"
        # The reader iterates the file, which ends lines only at \n, \r and \r\n.
        # str.splitlines() also breaks at \u2028, \x0c and others, so split the
        # same way the reader does. newline="" keeps the original line endings.
        lines = StringIO(content, newline="").readlines()
        preview = "".join(lines[:TOOL_RESULT_PREVIEW_LINE_COUNT])
        preview_truncated = len(lines) > TOOL_RESULT_PREVIEW_LINE_COUNT
        if len(preview) > TOOL_RESULT_PREVIEW_MAX_CHARS:
            preview = preview[:TOOL_RESULT_PREVIEW_MAX_CHARS]
            preview_truncated = True
        wrapped_lines = _wrap_long_lines(lines)
        path.write_text("".join(wrapped_lines), encoding="utf-8", newline="")
        self._artifact_ids.add(artifact_id)
        line_count = len(wrapped_lines)
        return ToolResultArtifact(
            artifact_id=artifact_id,
            directory=self._directory,
            relative_path=path.relative_to(self._directory),
            file_path=path,
            line_count=line_count,
            estimated_token_count=estimated_token_count,
            preview=preview,
            preview_truncated=preview_truncated,
        )

    @property
    def directory(self) -> Path:
        """Return the private root directory for this execution's artifacts."""
        return self._directory

    def cleanup(self) -> None:
        """Delete every artifact in this execution. Safe to call repeatedly."""
        self._artifact_ids.clear()
        self._temporary_directory.cleanup()
