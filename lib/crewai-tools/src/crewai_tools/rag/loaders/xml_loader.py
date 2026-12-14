import re
from typing import Any
from xml.etree.ElementTree import ParseError, fromstring, parse

from crewai_tools.rag.base_loader import BaseLoader, LoaderResult
from crewai_tools.rag.loaders.utils import load_from_url
from crewai_tools.rag.source_content import SourceContent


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
        content: str | bytes = source_content.source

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

    # Encodings an XML declaration may legitimately name. Anything else
    # (e.g. unicode_escape, utf-7) is rejected rather than handed to
    # bytes.decode(), mirroring what browsers accept. UTF-16/32 are
    # omitted: their declaration bytes are not ASCII, so the regex below
    # can never match them.
    _DECLARED_ENCODINGS = (
        frozenset(
            "big5 euc-jp euc-kr gb18030 gb2312 gbk iso-2022-jp koi8-r koi8-u "
            "macintosh shift-jis utf-8".split()
        )
        | {f"iso-8859-{i}" for i in range(1, 17)}
        | {f"windows-125{i}" for i in range(9)}
    )
    _ENCODING_DECL_RE = re.compile(
        rb"<\?xml[^>]*?encoding=[\"']([A-Za-z0-9._-]+)[\"']", re.IGNORECASE
    )
    _ENCODING_ATTR_RE = re.compile(
        r"^(<\?xml[^>]*?)\s+encoding=[\"'][^\"']*[\"']", re.IGNORECASE
    )

    @staticmethod
    def _load_from_file(path: str) -> bytes:
        with open(path, "rb") as file:
            return file.read()

    @classmethod
    def _decode_xml_bytes(cls, raw: bytes) -> str:
        """Decode XML bytes honoring the encoding declaration.

        ElementTree cannot do this itself for multi-byte encodings such
        as GBK (expat raises "multi-byte encodings are not supported"),
        so decode here and drop the declaration before parsing.
        """
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            match = cls._ENCODING_DECL_RE.search(raw[:1024])
            declared = (
                match.group(1).decode("ascii").lower().replace("_", "-")
                if match
                else ""
            )
            if declared not in cls._DECLARED_ENCODINGS:
                raise
            text = raw.decode(declared)
        return cls._ENCODING_ATTR_RE.sub(r"\1", text, count=1)

    def _parse_xml(self, content: str | bytes, source_ref: str) -> LoaderResult:
        if isinstance(content, bytes):
            content = self._decode_xml_bytes(content)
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
