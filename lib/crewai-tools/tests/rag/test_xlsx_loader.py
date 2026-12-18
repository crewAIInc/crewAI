from pathlib import Path

from crewai_tools.rag.base_loader import LoaderResult
from crewai_tools.rag.data_types import DataType, DataTypes
from crewai_tools.rag.loaders.xlsx_loader import XLSXLoader
from crewai_tools.rag.loaders import xlsx_loader
from crewai_tools.rag.source_content import SourceContent
from openpyxl import Workbook
import pytest


@pytest.fixture
def workbook_path(tmp_path: Path) -> str:
    wb = Workbook()
    people = wb.active
    people.title = "People"
    people.append(["Name", "City"])
    people.append(["Alice", "Paris"])
    people.append([None, None])
    people.append(["Bob", None])
    orders = wb.create_sheet("Orders")
    orders.append(["Item", None, "Qty"])
    orders.append(["Widget", "blue", 3])
    wb.create_sheet("Empty")
    path = tmp_path / "book.xlsx"
    wb.save(path)
    return str(path)


class TestXLSXLoader:
    def test_loads_every_sheet(self, workbook_path: str) -> None:
        result = XLSXLoader().load(SourceContent(workbook_path))

        assert isinstance(result, LoaderResult)
        assert "Sheet: People" in result.content
        assert "Headers: Name | City" in result.content
        assert "Row 1: Name: Alice | City: Paris" in result.content
        assert "Sheet: Orders" in result.content
        assert "Row 1: Item: Widget | Column 2: blue | Qty: 3" in result.content
        assert result.source == workbook_path

    def test_skips_blank_cells_rows_and_empty_sheets(self, workbook_path: str) -> None:
        result = XLSXLoader().load(SourceContent(workbook_path))

        assert "Row 3: Name: Bob" in result.content
        assert "City: None" not in result.content
        assert "Row 2:" not in result.content.split("Sheet: Orders")[0]
        assert "Sheet: Empty" not in result.content
        assert result.metadata == {
            "format": "xlsx",
            "sheets": ["People", "Orders"],
            "rows": 3,
            "truncated": False,
        }

    def test_forged_dimension_stops_at_scan_budget(
        self, workbook_path: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A row padded wider than the remaining scan budget ends the load."""
        monkeypatch.setattr(xlsx_loader, "_XLSX_MAX_SCANNED_CELLS", 3)

        result = XLSXLoader().load(SourceContent(workbook_path))

        assert result.metadata["truncated"] is True
        assert result.content.endswith("[Truncated: workbook is too large to read in full]")
        assert "Sheet: Orders" not in result.content

    def test_emitted_cells_are_capped(
        self, workbook_path: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(xlsx_loader, "_XLSX_MAX_CELLS", 2)

        result = XLSXLoader().load(SourceContent(workbook_path))

        assert result.metadata["truncated"] is True
        assert "Row 1: Name: Alice | City: Paris" in result.content
        assert "Row 3:" not in result.content

    def test_invalid_file_raises(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.xlsx"
        bad.write_text("not a workbook")

        with pytest.raises(ValueError, match="Error loading XLSX file"):
            XLSXLoader().load(SourceContent(str(bad)))

    def test_missing_source_raises(self) -> None:
        with pytest.raises(ValueError, match="valid file path or URL"):
            XLSXLoader().load(SourceContent("does-not-exist.xlsx"))

    def test_loads_xlsm(self, workbook_path: str, tmp_path: Path) -> None:
        xlsm = tmp_path / "macro.xlsm"
        xlsm.write_bytes(Path(workbook_path).read_bytes())

        result = XLSXLoader().load(SourceContent(str(xlsm)))

        assert "Row 1: Name: Alice | City: Paris" in result.content
        assert DataTypes.from_content(str(xlsm)) == DataType.XLSX

    def test_xlsx_data_type_wiring(self, workbook_path: str) -> None:
        assert DataTypes.from_content(workbook_path) == DataType.XLSX
        assert isinstance(DataType.XLSX.get_loader(), XLSXLoader)
        DataType.XLSX.get_chunker()
