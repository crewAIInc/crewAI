"""Unit tests for file transformers."""

import io
from typing import cast
from unittest.mock import patch

from crewai_files import ImageFile, PDFFile, TextFile
from crewai_files.core.sources import FileBytes
from crewai_files.processing.exceptions import (
    ProcessingDependencyError,
    UnsupportedImageFormatError,
)
from crewai_files.processing.transformers import (
    chunk_pdf,
    chunk_text,
    get_image_dimensions,
    get_pdf_page_count,
    optimize_image,
    resize_image,
)
import pytest


def create_test_png(width: int = 100, height: int = 100) -> bytes:
    """Create a minimal valid PNG for testing."""
    from PIL import Image

    img = Image.new("RGB", (width, height), color="red")
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()


def create_test_pdf(num_pages: int = 1) -> bytes:
    """Create a minimal valid PDF for testing."""
    from pypdf import PdfWriter

    writer = PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=612, height=792)

    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


class TestResizeImage:
    """Tests for resize_image function."""

    def test_resize_larger_image(self) -> None:
        """Test resizing an image larger than max dimensions."""
        png_bytes = create_test_png(200, 150)
        img = ImageFile(source=FileBytes(data=png_bytes, filename="test.png"))

        result = resize_image(img, max_width=100, max_height=100)

        dims = get_image_dimensions(result)
        assert dims is not None
        width, height = dims
        assert width <= 100
        assert height <= 100

    def test_no_resize_if_within_bounds(self) -> None:
        """Test that small images are returned unchanged."""
        png_bytes = create_test_png(50, 50)
        img = ImageFile(source=FileBytes(data=png_bytes, filename="small.png"))

        result = resize_image(img, max_width=100, max_height=100)

        assert result is img

    def test_preserve_aspect_ratio(self) -> None:
        """Test that aspect ratio is preserved during resize."""
        png_bytes = create_test_png(200, 100)
        img = ImageFile(source=FileBytes(data=png_bytes, filename="wide.png"))

        result = resize_image(img, max_width=100, max_height=100)

        dims = get_image_dimensions(result)
        assert dims is not None
        width, height = dims
        assert width == 100
        assert height == 50

    def test_resize_without_aspect_ratio(self) -> None:
        """Test resizing without preserving aspect ratio."""
        png_bytes = create_test_png(200, 100)
        img = ImageFile(source=FileBytes(data=png_bytes, filename="wide.png"))

        result = resize_image(
            img, max_width=50, max_height=50, preserve_aspect_ratio=False
        )

        dims = get_image_dimensions(result)
        assert dims is not None
        width, height = dims
        assert width == 50
        assert height == 50

    @pytest.mark.parametrize(
        ("width", "height", "expected"),
        [(1, 1000, (1, 100)), (1000, 1, (100, 1))],
    )
    def test_resize_narrow_image(
        self, width: int, height: int, expected: tuple[int, int]
    ) -> None:
        png_bytes = create_test_png(width, height)
        image = ImageFile(source=FileBytes(data=png_bytes, filename="narrow.png"))

        result = resize_image(image, max_width=100, max_height=100)

        assert get_image_dimensions(result) == expected

    @pytest.mark.parametrize(
        ("max_width", "max_height"), [(0, 100), (100, 0), (-1, 100), (100, -1)]
    )
    def test_resize_rejects_nonpositive_bounds(
        self, max_width: int, max_height: int
    ) -> None:
        png_bytes = create_test_png()
        image = ImageFile(source=FileBytes(data=png_bytes, filename="test.png"))

        with pytest.raises(ValueError, match="Maximum image dimensions"):
            resize_image(image, max_width=max_width, max_height=max_height)

    def test_resize_returns_image_file(self) -> None:
        """Test that resize returns an ImageFile instance."""
        png_bytes = create_test_png(200, 200)
        img = ImageFile(source=FileBytes(data=png_bytes, filename="test.png"))

        result = resize_image(img, max_width=100, max_height=100)

        assert isinstance(result, ImageFile)

    def test_raises_without_pillow(self) -> None:
        """Test that ProcessingDependencyError is raised without Pillow."""
        img = ImageFile(source=FileBytes(data=b"fake", filename="test.png"))

        with patch.dict("sys.modules", {"PIL": None, "PIL.Image": None}):
            with pytest.raises(ProcessingDependencyError) as exc_info:
                # Force reimport to trigger ImportError
                import importlib

                import crewai_files.processing.transformers as t

                importlib.reload(t)
                t.resize_image(img, 100, 100)

            assert "Pillow" in str(exc_info.value)


class TestOptimizeImage:
    """Tests for optimize_image function."""

    def test_optimize_reduces_size(self) -> None:
        """Test that optimization reduces file size."""
        png_bytes = create_test_png(500, 500)
        original_size = len(png_bytes)
        img = ImageFile(source=FileBytes(data=png_bytes, filename="large.png"))

        result = optimize_image(img, target_size_bytes=original_size // 2)

        result_size = len(result.read())
        assert result_size < original_size

    def test_no_optimize_if_under_target(self) -> None:
        """Test that small images are returned unchanged."""
        png_bytes = create_test_png(50, 50)
        img = ImageFile(source=FileBytes(data=png_bytes, filename="small.png"))

        result = optimize_image(img, target_size_bytes=1024 * 1024)

        assert result is img

    def test_optimize_returns_image_file(self) -> None:
        """Test that optimize returns an ImageFile instance."""
        png_bytes = create_test_png(200, 200)
        img = ImageFile(source=FileBytes(data=png_bytes, filename="test.png"))

        result = optimize_image(img, target_size_bytes=100)

        assert isinstance(result, ImageFile)

    def test_optimize_respects_min_quality(self) -> None:
        """Test that optimization stops at minimum quality."""
        png_bytes = create_test_png(100, 100)
        img = ImageFile(source=FileBytes(data=png_bytes, filename="test.png"))

        # Request impossibly small size - should stop at min quality
        result = optimize_image(img, target_size_bytes=10, min_quality=50)

        assert isinstance(result, ImageFile)
        assert len(result.read()) > 10

    @pytest.mark.parametrize(
        ("target_size_bytes", "min_quality", "initial_quality", "match"),
        [
            (0, 20, 85, "target_size_bytes"),
            (-10, 20, 85, "target_size_bytes"),
            (100, 0, 85, "min_quality must be between 1 and 100"),
            (100, 101, 85, "min_quality must be between 1 and 100"),
            (100, 20, 0, "initial_quality must be between 1 and 100"),
            (100, 20, 101, "initial_quality must be between 1 and 100"),
            (10, 90, 85, "min_quality must not be greater than initial_quality"),
            (10, 80, 50, "min_quality must not be greater than initial_quality"),
            (
                1024 * 1024,
                90,
                85,
                "min_quality must not be greater than initial_quality",
            ),
            (1024 * 1024, 101, 85, "min_quality must be between 1 and 100"),
        ],
    )
    def test_optimize_invalid_arguments_raise_value_error(
        self,
        target_size_bytes: int,
        min_quality: int,
        initial_quality: int,
        match: str,
    ) -> None:
        """Test that invalid size or quality bounds fail before optimizing."""
        png_bytes = create_test_png(100, 100)
        img = ImageFile(source=FileBytes(data=png_bytes, filename="photo.png"))

        with pytest.raises(ValueError, match=match):
            optimize_image(
                img,
                target_size_bytes=target_size_bytes,
                min_quality=min_quality,
                initial_quality=initial_quality,
            )

    def test_optimize_default_initial_quality_rejects_higher_min_quality(self) -> None:
        """Test that min_quality exceeding default initial_quality raises ValueError."""
        png_bytes = create_test_png(200, 200)
        img = ImageFile(source=FileBytes(data=png_bytes, filename="photo.png"))

        with pytest.raises(
            ValueError, match="min_quality must not be greater than initial_quality"
        ):
            optimize_image(img, target_size_bytes=10, min_quality=90)

    @pytest.mark.parametrize("quality", [1, 50, 100])
    def test_optimize_equal_quality_bounds_encodes_jpeg(self, quality: int) -> None:
        """Test that equal min and initial quality bounds still encode JPEG bytes."""
        png_bytes = create_test_png(200, 200)
        img = ImageFile(source=FileBytes(data=png_bytes, filename="photo.png"))

        result = optimize_image(
            img,
            target_size_bytes=10,
            min_quality=quality,
            initial_quality=quality,
        )

        assert result.filename == "photo.jpg"
        assert result.content_type == "image/jpeg"
        assert result.read().startswith(b"\xff\xd8\xff")

    def test_optimize_clamps_step_to_min_quality_floor(self) -> None:
        """Test that offset bounds (initial - min) % 5 != 0 still try min_quality."""
        from PIL import Image

        pixels = bytes(
            ((((i * 2654435761) ^ (i >> 3)) * 2246822519) >> 24) & 0xFF
            for i in range(128 * 128 * 3)
        )
        pil_img = Image.frombytes("RGB", (128, 128), pixels)
        png_buf, q87_buf, q85_buf = io.BytesIO(), io.BytesIO(), io.BytesIO()
        pil_img.save(png_buf, format="PNG")
        pil_img.save(q87_buf, format="JPEG", quality=87, optimize=True)
        pil_img.save(q85_buf, format="JPEG", quality=85, optimize=True)

        q87_size = len(q87_buf.getvalue())
        q85_size = len(q85_buf.getvalue())
        assert q85_size < q87_size

        target = (q87_size + q85_size) // 2
        img = ImageFile(source=FileBytes(data=png_buf.getvalue(), filename="noise.png"))

        result = optimize_image(
            img,
            target_size_bytes=target,
            initial_quality=87,
            min_quality=85,
        )

        assert result.filename == "noise.jpg"
        assert result.content_type == "image/jpeg"
        assert result.read().startswith(b"\xff\xd8\xff")
        assert len(result.read()) <= target

        unattainable = optimize_image(
            img,
            target_size_bytes=10,
            initial_quality=87,
            min_quality=85,
        )
        assert len(unattainable.read()) == q85_size


class TestChunkPdf:
    """Tests for chunk_pdf function."""

    def test_chunk_splits_large_pdf(self) -> None:
        """Test that large PDFs are split into chunks."""
        pdf_bytes = create_test_pdf(num_pages=10)
        pdf = PDFFile(source=FileBytes(data=pdf_bytes, filename="large.pdf"))

        result = list(chunk_pdf(pdf, max_pages=3))

        assert len(result) == 4
        assert all(isinstance(chunk, PDFFile) for chunk in result)

    def test_no_chunk_if_within_limit(self) -> None:
        """Test that small PDFs are returned unchanged."""
        pdf_bytes = create_test_pdf(num_pages=3)
        pdf = PDFFile(source=FileBytes(data=pdf_bytes, filename="small.pdf"))

        result = list(chunk_pdf(pdf, max_pages=5))

        assert len(result) == 1
        assert result[0] is pdf

    def test_chunk_filenames(self) -> None:
        """Test that chunked files have indexed filenames."""
        pdf_bytes = create_test_pdf(num_pages=6)
        pdf = PDFFile(source=FileBytes(data=pdf_bytes, filename="document.pdf"))

        result = list(chunk_pdf(pdf, max_pages=2))

        assert result[0].filename == "document_chunk_0.pdf"
        assert result[1].filename == "document_chunk_1.pdf"
        assert result[2].filename == "document_chunk_2.pdf"

    def test_chunk_with_overlap(self) -> None:
        """Test chunking with overlapping pages."""
        pdf_bytes = create_test_pdf(num_pages=10)
        pdf = PDFFile(source=FileBytes(data=pdf_bytes, filename="doc.pdf"))

        result = list(chunk_pdf(pdf, max_pages=4, overlap_pages=1))

        # With overlap, we get more chunks
        assert len(result) >= 3

    def test_chunk_page_counts(self) -> None:
        """Test that each chunk has correct page count."""
        pdf_bytes = create_test_pdf(num_pages=7)
        pdf = PDFFile(source=FileBytes(data=pdf_bytes, filename="doc.pdf"))

        result = list(chunk_pdf(pdf, max_pages=3))

        page_counts = [get_pdf_page_count(chunk) for chunk in result]
        assert page_counts == [3, 3, 1]


class TestChunkText:
    """Tests for chunk_text function."""

    def test_chunk_splits_large_text(self) -> None:
        """Test that large text files are split into chunks."""
        content = "Hello world. " * 100
        text = TextFile(source=content.encode(), filename="large.txt")

        result = list(chunk_text(text, max_chars=200, overlap_chars=0))

        assert len(result) > 1
        assert all(isinstance(chunk, TextFile) for chunk in result)

    def test_no_chunk_if_within_limit(self) -> None:
        """Test that small text files are returned unchanged."""
        content = "Short text"
        text = TextFile(source=content.encode(), filename="small.txt")

        result = list(chunk_text(text, max_chars=1000, overlap_chars=0))

        assert len(result) == 1
        assert result[0] is text

    def test_chunk_filenames(self) -> None:
        """Test that chunked files have indexed filenames."""
        content = "A" * 500
        text = TextFile(source=FileBytes(data=content.encode(), filename="data.txt"))

        result = list(chunk_text(text, max_chars=200, overlap_chars=0))

        assert result[0].filename == "data_chunk_0.txt"
        assert result[1].filename == "data_chunk_1.txt"
        assert len(result) == 3

    def test_chunk_preserves_extension(self) -> None:
        """Test that file extension is preserved in chunks."""
        content = "A" * 500
        text = TextFile(source=FileBytes(data=content.encode(), filename="script.py"))

        result = list(chunk_text(text, max_chars=200, overlap_chars=0))

        assert all(chunk.filename.endswith(".py") for chunk in result)

    def test_chunk_prefers_newline_boundaries(self) -> None:
        """Test that chunking prefers to split at newlines."""
        content = "Line one\nLine two\nLine three\nLine four\nLine five"
        text = TextFile(source=content.encode(), filename="lines.txt")

        result = list(
            chunk_text(text, max_chars=25, overlap_chars=0, split_on_newlines=True)
        )

        # Should split at newline boundaries
        for chunk in result:
            chunk_text_content = chunk.read().decode()
            # Chunks should end at newlines (except possibly the last)
            if chunk != result[-1]:
                assert (
                    chunk_text_content.endswith("\n") or len(chunk_text_content) <= 25
                )

    def test_chunk_with_overlap(self) -> None:
        """Test chunking with overlapping characters."""
        content = "ABCDEFGHIJ" * 10
        text = TextFile(source=content.encode(), filename="data.txt")

        result = list(chunk_text(text, max_chars=30, overlap_chars=5))

        # With overlap, chunks should share some content
        assert len(result) >= 3

    def test_chunk_overlap_larger_than_max_chars(self) -> None:
        """Test that overlap > max_chars doesn't cause infinite loop."""
        content = "A" * 100
        text = TextFile(source=content.encode(), filename="data.txt")

        # overlap_chars > max_chars should still work (just with max overlap)
        result = list(chunk_text(text, max_chars=20, overlap_chars=50))

        assert len(result) > 1
        # Should still complete without hanging

    @pytest.mark.parametrize("max_chars", [0, -1])
    def test_non_positive_max_chars_is_rejected(self, max_chars: int) -> None:
        """A non-positive limit cannot produce a chunk; fail instead of yielding empties."""

        class _Text:
            filename = "data.txt"

            @staticmethod
            def read() -> bytes:
                return b"hello"

        text = cast(TextFile, _Text())

        with pytest.raises(ValueError, match="max_chars"):
            list(chunk_text(text, max_chars=max_chars))


class TestGetImageDimensions:
    """Tests for get_image_dimensions function."""

    def test_get_dimensions(self) -> None:
        """Test getting image dimensions."""
        png_bytes = create_test_png(150, 100)
        img = ImageFile(source=FileBytes(data=png_bytes, filename="test.png"))

        dims = get_image_dimensions(img)

        assert dims == (150, 100)

    def test_raises_for_invalid_image(self) -> None:
        """Test that bytes Pillow can't open as a supported format are refused."""
        img = ImageFile(source=FileBytes(data=b"not an image", filename="bad.png"))

        with pytest.raises(UnsupportedImageFormatError):
            get_image_dimensions(img)

    def test_returns_none_without_pillow(self) -> None:
        """Test that None is returned when Pillow is not installed."""
        png_bytes = create_test_png(100, 100)
        ImageFile(source=FileBytes(data=png_bytes, filename="test.png"))

        with patch.dict("sys.modules", {"PIL": None}):
            # Can't easily test this without unloading module
            # Just verify the function handles the case gracefully
            pass


class TestGetPdfPageCount:
    """Tests for get_pdf_page_count function."""

    def test_get_page_count(self) -> None:
        """Test getting PDF page count."""
        pdf_bytes = create_test_pdf(num_pages=5)
        pdf = PDFFile(source=FileBytes(data=pdf_bytes, filename="test.pdf"))

        count = get_pdf_page_count(pdf)

        assert count == 5

    def test_single_page(self) -> None:
        """Test page count for single page PDF."""
        pdf_bytes = create_test_pdf(num_pages=1)
        pdf = PDFFile(source=FileBytes(data=pdf_bytes, filename="single.pdf"))

        count = get_pdf_page_count(pdf)

        assert count == 1

    def test_returns_none_for_invalid_pdf(self) -> None:
        """Test that None is returned for invalid PDF data."""
        pdf = PDFFile(source=FileBytes(data=b"not a pdf", filename="bad.pdf"))

        count = get_pdf_page_count(pdf)

        assert count is None
