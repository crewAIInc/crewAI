"""``pdfplumber`` is an optional extra: crewai must import without it and fail clearly."""

import subprocess
import sys
import textwrap


def test_pdf_source_without_pdfplumber_points_to_the_extra():
    code = textwrap.dedent(
        """
        import sys, tempfile
        from pathlib import Path
        sys.modules["pdfplumber"] = None

        import crewai
        from crewai.knowledge.source.pdf_knowledge_source import PDFKnowledgeSource

        pdf = Path(tempfile.mkdtemp()) / "a.pdf"
        pdf.write_bytes(b"%PDF-1.4")
        try:
            PDFKnowledgeSource(file_paths=[pdf]).load_content()
        except ImportError as e:
            print(e)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert "crewai[pdfplumber]" in result.stdout
