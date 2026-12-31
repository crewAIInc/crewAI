import os
import tempfile
from typing import Any
from urllib.parse import urlparse

from crewai_tools.rag.base_loader import BaseLoader, LoaderResult
from crewai_tools.rag.source_content import SourceContent
from crewai_tools.security.safe_requests import safe_get
from crewai_tools.utilities.xlsx_limits import (
    XLSX_MAX_CELLS as _XLSX_MAX_CELLS,
    XLSX_MAX_SCANNED_CELLS as _XLSX_MAX_SCANNED_CELLS,
)


class XLSXLoader(BaseLoader):
    """Loads Excel (.xlsx and .xlsm) workbooks, one block of rows per sheet."""

    def load(self, source_content: SourceContent, **kwargs: Any) -> LoaderResult:  # type: ignore[override]
        try:
            from openpyxl import load_workbook  # type: ignore[import-untyped]
        except ImportError as e:
            raise ImportError(
                "openpyxl is required for XLSX loading. Install with: 'uv pip install openpyxl' or pip install crewai-tools[rag]"
            ) from e

        source_ref = source_content.source_ref

        if source_content.is_url():
            temp_file = self._download_from_url(source_ref, kwargs)
            try:
                return self._load_from_file(temp_file, source_ref, load_workbook)
            finally:
                os.unlink(temp_file)
        elif source_content.path_exists():
            return self._load_from_file(source_ref, source_ref, load_workbook)
        else:
            raise ValueError(
                f"Source must be a valid file path or URL, got: {source_content.source}"
            )

    @staticmethod
    def _download_from_url(url: str, kwargs: dict[str, Any]) -> str:
        headers = kwargs.get(
            "headers",
            {
                "Accept": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                "User-Agent": "Mozilla/5.0 (compatible; crewai-tools XLSXLoader)",
            },
        )

        try:
            response = safe_get(url, headers=headers, timeout=30)
            response.raise_for_status()

            # openpyxl picks the format from the file extension.
            suffix = (
                ".xlsm" if urlparse(url).path.lower().endswith(".xlsm") else ".xlsx"
            )
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
                temp_file.write(response.content)
                return temp_file.name
        except Exception as e:
            raise ValueError(f"Error fetching content from URL {url}: {e!s}") from e

    @staticmethod
    def _cell_text(value: Any) -> str:
        return "" if value is None else str(value)

    def _load_from_file(
        self,
        file_path: str,
        source_ref: str,
        load_workbook: Any,
    ) -> LoaderResult:
        try:
            workbook = load_workbook(file_path, read_only=True, data_only=True)
            try:
                text_parts: list[str] = []
                sheets: list[str] = []
                total_rows = 0
                # Two ceilings, as in URLReadTool: what a hostile sheet can make
                # us scan, and how much of it is handed on to chunking.
                scannable = _XLSX_MAX_SCANNED_CELLS
                emittable = _XLSX_MAX_CELLS
                truncated = False

                for sheet in workbook.worksheets:
                    rows = sheet.iter_rows(values_only=True)
                    header_row = next(rows, None)
                    if header_row is None:
                        continue

                    # Charged before the row is touched: openpyxl pads every row
                    # to the sheet's declared width, so a forged dimension makes
                    # each skipped blank row expensive.
                    if len(header_row) > scannable:
                        truncated = True
                        break
                    scannable -= len(header_row)

                    headers = [
                        self._cell_text(cell) or f"Column {idx}"
                        for idx, cell in enumerate(header_row, 1)
                    ]
                    sheets.append(sheet.title)
                    text_parts.append(f"Sheet: {sheet.title}")
                    text_parts.append("Headers: " + " | ".join(headers))
                    text_parts.append("-" * 50)

                    for row_num, row in enumerate(rows, 1):
                        if len(row) > scannable:
                            truncated = True
                            break
                        scannable -= len(row)

                        cells = [
                            f"{header}: {self._cell_text(cell)}"
                            for header, cell in zip(headers, row, strict=False)
                            if cell not in (None, "")
                        ]
                        if not cells:
                            continue
                        if len(cells) > emittable:
                            truncated = True
                            break
                        emittable -= len(cells)
                        total_rows += 1
                        text_parts.append(f"Row {row_num}: {' | '.join(cells)}")

                    if truncated:
                        break
            finally:
                workbook.close()

            if truncated:
                text_parts.append("[Truncated: workbook is too large to read in full]")

            content = "\n".join(text_parts)
            metadata = {
                "format": "xlsx",
                "sheets": sheets,
                "rows": total_rows,
                "truncated": truncated,
            }

            return LoaderResult(
                content=content,
                source=source_ref,
                metadata=metadata,
                doc_id=self.generate_doc_id(source_ref=source_ref, content=content),
            )

        except Exception as e:
            raise ValueError(f"Error loading XLSX file: {e!s}") from e
