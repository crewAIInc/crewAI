import io
from types import SimpleNamespace

from PIL import Image
from crewai_files.processing import transformers
import pytest


@pytest.mark.parametrize("mode", ["I;16", "RGB", "L"])
def test_optimize_supported_png_modes_as_jpeg(mode, monkeypatch):
    image = Image.new(mode, (32, 32))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    source = SimpleNamespace(
        read=lambda: buffer.getvalue(), filename="scan.png", content_type="image/png"
    )
    monkeypatch.setattr(
        transformers, "FileBytes", lambda **kwargs: SimpleNamespace(**kwargs)
    )
    monkeypatch.setattr(transformers, "ImageFile", lambda source: source)

    result = transformers.optimize_image(source, target_size_bytes=1)

    with Image.open(io.BytesIO(result.data)) as optimized:
        assert optimized.format == "JPEG"
        assert optimized.size == (32, 32)
        assert optimized.mode in ("RGB", "L")
    assert result.filename == "scan.jpg"
