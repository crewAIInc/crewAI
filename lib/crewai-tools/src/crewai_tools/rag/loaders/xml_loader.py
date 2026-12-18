from pathlib import Path
import re
from typing import Any
from xml.etree.ElementTree import ParseError, fromstring, parse

from crewai_tools.rag.base_loader import BaseLoader, LoaderResult
from crewai_tools.rag.loaders.utils import load_from_url
from crewai_tools.rag.source_content import SourceContent


# The encoding name sits in the ASCII XML declaration, before any text that
# actually uses that encoding. Only that declaration is consulted.
_XML_DECLARATION_ENCODING = re.compile(
    rb"""encoding\s*=\s*(?P<quote>['"])(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)(?P=quote)"""
)


class XMLLoader(BaseLoader):
    def load(self, source_content: SourceContent, **kwargs: Any) -> LoaderResult:  # type: ignore[override]
        """Load and parse XML content from various sources.

        Args:
            source_content: SourceContent: The source content to load.
            **kwargs: Additional keyword arguments for loading from URL.

        Returns:
            LoaderResult: The result of loading and parsing the XML content.
        """
        source_ref = source_content.source_ref
        content = source_content.source

        if source_content.is_url():
            content = load_from_url(
                source_ref,
                kwargs,
                accept_header="application/xml, text/xml, text/plain",
                loader_name="XMLLoader",
            )
        elif source_content.path_exists():
            content = self._load_from_file(source_ref)

        return self._parse_xml(content, source_ref)

    @staticmethod
    def _load_from_file(path: str) -> str:
        data = Path(path).read_bytes()
        return data.decode(_declared_xml_encoding(data))

    def _parse_xml(self, content: str, source_ref: str) -> LoaderResult:
        try:
            if content.lstrip("\ufeff").strip().startswith("<"):
                root = fromstring(content)  # noqa: S314
            else:
                root = parse(source_ref).getroot()  # noqa: S314

            text_parts = []
            for text_content in root.itertext():
                if text_content and text_content.strip():
                    text_parts.append(text_content.strip())  # noqa: PERF401

            text = "\n".join(text_parts)
            metadata = {"format": "xml", "root_tag": root.tag}
        except ParseError as e:
            text = content
            metadata = {"format": "xml", "parse_error": str(e)}

        return LoaderResult(
            content=text,
            source=source_ref,
            metadata=metadata,
            doc_id=self.generate_doc_id(source_ref=source_ref, content=text),
        )


def _declared_xml_encoding(data: bytes) -> str:
    """Return the encoding an XML document declares, or UTF-8 when it does not.

    A byte-order mark wins, because it identifies the encoding of the
    declaration itself. Otherwise the ``encoding`` attribute of the opening
    ``<?xml`` declaration is used. Expat rejects the raw GBK bytes, so the
    caller decodes to ``str`` and parses that.
    """
    if data.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    prologue = data.lstrip()
    if not prologue.startswith(b"<?xml"):
        return "utf-8"
    end = prologue.find(b"?>")
    declaration = prologue if end < 0 else prologue[:end]
    match = _XML_DECLARATION_ENCODING.search(declaration)
    if match is None:
        return "utf-8"
    return match.group("name").decode("ascii")
