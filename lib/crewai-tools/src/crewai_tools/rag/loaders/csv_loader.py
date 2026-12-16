import csv
from io import StringIO
from typing import Any

from crewai_tools.rag.base_loader import BaseLoader, LoaderResult
from crewai_tools.rag.loaders.utils import load_from_url
from crewai_tools.rag.source_content import SourceContent


class CSVLoader(BaseLoader):
    def load(self, source_content: SourceContent, **kwargs: Any) -> LoaderResult:  # type: ignore[override]
        source_ref = source_content.source_ref

        content_str = source_content.source
        if source_content.is_url():
            content_str = load_from_url(
                content_str,
                kwargs,
                accept_header="text/csv, application/csv, text/plain",
                loader_name="CSVLoader",
            )
        elif source_content.path_exists():
            content_str = self._load_from_file(content_str)

        return self._parse_csv(content_str, source_ref)

    @staticmethod
    def _load_from_file(path: str) -> str:
        with open(path, encoding="utf-8", newline="") as file:
            return file.read()

    def _parse_csv(self, content: str, source_ref: str) -> LoaderResult:
        # Excel and other Windows tools prefix UTF-8 CSVs with a BOM; left in
        # place it becomes part of the first header name.
        content = content.removeprefix("\ufeff")
        try:
            # csv.reader (not DictReader): duplicate header names are legal
            # in exported CSVs, and a dict row would silently keep only the
            # last column sharing a name.
            csv_reader = csv.reader(StringIO(content, newline=""))

            text_parts = []
            headers = next(csv_reader, None)

            if headers:
                text_parts.append("Headers: " + " | ".join(headers))
                text_parts.append("-" * 50)

                row_num = 0
                for row in csv_reader:
                    if not row:
                        continue
                    row_num += 1
                    cells = [
                        f"{header}: {value}"
                        for header, value in zip(headers, row, strict=False)
                        if value
                    ]
                    # Values beyond the header count have no column name;
                    # keep them rather than dropping or labelling them None.
                    cells.extend(value for value in row[len(headers) :] if value)
                    text_parts.append(f"Row {row_num}: {' | '.join(cells)}")

            text = "\n".join(text_parts)

            metadata = {
                "format": "csv",
                "columns": headers,
                "rows": len(text_parts) - 2 if headers else 0,
            }

        except Exception as e:
            text = content
            metadata = {"format": "csv", "parse_error": str(e)}

        return LoaderResult(
            content=text,
            source=source_ref,
            metadata=metadata,
            doc_id=self.generate_doc_id(source_ref=source_ref, content=text),
        )
