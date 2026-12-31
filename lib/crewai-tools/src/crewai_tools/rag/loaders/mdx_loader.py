import re
from typing import Any, Final

from crewai_tools.rag.base_loader import BaseLoader, LoaderResult
from crewai_tools.rag.loaders.utils import load_from_url
from crewai_tools.rag.source_content import SourceContent


_IMPORT_PATTERN: Final[re.Pattern[str]] = re.compile(r"^import\s+.*?\n", re.MULTILINE)
_EXPORT_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^export\s+.*?(?:\n|$)", re.MULTILINE
)
_JSX_TAG_PATTERN: Final[re.Pattern[str]] = re.compile(r"<[^>]+>")
_EXTRA_NEWLINES_PATTERN: Final[re.Pattern[str]] = re.compile(r"\n\s*\n\s*\n")
_FENCE_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})(.*)$")
_INLINE_CODE_PATTERN: Final[re.Pattern[str]] = re.compile(r"(`+)(.+?)\1", re.DOTALL)


class MDXLoader(BaseLoader):
    def load(self, source_content: SourceContent, **kwargs: Any) -> LoaderResult:  # type: ignore[override]
        source_ref = source_content.source_ref
        content = source_content.source

        if source_content.is_url():
            content = load_from_url(
                source_ref,
                kwargs,
                accept_header="text/markdown, text/x-markdown, text/plain",
                loader_name="MDXLoader",
            )
        elif source_content.path_exists():
            content = self._load_from_file(source_ref)

        return self._parse_mdx(content, source_ref)

    @staticmethod
    def _load_from_file(path: str) -> str:
        with open(path, encoding="utf-8") as file:
            return file.read()

    @staticmethod
    def _extract_code(content: str) -> tuple[str, list[str], str]:
        """Replace fenced blocks and inline code spans with placeholders.

        Code is content, not MDX scaffolding: an ``import`` line or a
        ``<div>`` inside a code sample must survive the import/export/JSX
        cleanup below verbatim (plain ``.md`` files route through this
        loader too). Returns the placeholder text, the extracted segments,
        and the placeholder marker (chosen absent from the input).
        """
        marker = "\x00crewai-mdx-code\x00"
        while marker in content:
            marker = "\x00" + marker
        segments: list[str] = []

        def placeholder(segment: str) -> str:
            segments.append(segment)
            return f"{marker}{len(segments) - 1}\x00"

        # Fenced blocks first, line by line: a closing fence uses the same
        # character, is at least as long as the opener, and carries no info
        # string. An unclosed fence runs to the end of the input.
        lines = content.split("\n")
        out: list[str] = []
        i = 0
        while i < len(lines):
            match = _FENCE_PATTERN.match(lines[i])
            if match is None or (
                match.group(1).startswith("`") and "`" in match.group(2)
            ):
                out.append(lines[i])
                i += 1
                continue
            fence = match.group(1)
            j = i + 1
            while j < len(lines):
                closing = _FENCE_PATTERN.match(lines[j])
                if (
                    closing is not None
                    and closing.group(1)[0] == fence[0]
                    and len(closing.group(1)) >= len(fence)
                    and not closing.group(2).strip()
                ):
                    break
                j += 1
            end = min(j, len(lines) - 1)
            out.append(placeholder("\n".join(lines[i : end + 1])))
            i = end + 1

        text = _INLINE_CODE_PATTERN.sub(
            lambda m: placeholder(m.group(0)), "\n".join(out)
        )
        return text, segments, marker

    def _parse_mdx(self, content: str, source_ref: str) -> LoaderResult:
        cleaned_content, code_segments, marker = self._extract_code(content)

        cleaned_content = _IMPORT_PATTERN.sub("", cleaned_content)

        cleaned_content = _EXPORT_PATTERN.sub("", cleaned_content)

        cleaned_content = _JSX_TAG_PATTERN.sub("", cleaned_content)

        cleaned_content = _EXTRA_NEWLINES_PATTERN.sub("\n\n", cleaned_content)
        cleaned_content = cleaned_content.strip()

        for index, segment in enumerate(code_segments):
            cleaned_content = cleaned_content.replace(f"{marker}{index}\x00", segment)

        metadata = {"format": "mdx"}
        return LoaderResult(
            content=cleaned_content,
            source=source_ref,
            metadata=metadata,
            doc_id=self.generate_doc_id(source_ref=source_ref, content=cleaned_content),
        )
