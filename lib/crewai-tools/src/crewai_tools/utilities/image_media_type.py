"""Detect the media type of an image from its bytes.

Vision providers validate the media type declared in a data URL against
the actual bytes, so labelling every local image ``image/jpeg`` makes
PNG/GIF/WebP inputs fail (or decode wrongly) even though the tools accept
those formats.
"""

import mimetypes


_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"BM", "image/bmp"),
    (b"II*\x00", "image/tiff"),
    (b"MM\x00*", "image/tiff"),
)


def detect_image_media_type(data: bytes, filename: str = "") -> str:
    """Return the media type for image ``data``.

    The file signature wins over the name, so a PNG saved as ``.jpg`` is
    still labelled ``image/png``. Unknown signatures fall back to the
    filename extension, and finally to ``image/jpeg`` (the historical
    default) when neither says anything.
    """
    for signature, media_type in _SIGNATURES:
        if data.startswith(signature):
            return media_type
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    guessed, _ = mimetypes.guess_type(filename)
    if guessed is not None and guessed.startswith("image/"):
        return guessed
    return "image/jpeg"
