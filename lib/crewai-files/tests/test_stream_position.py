"""FileStream must leave a caller-owned stream at its original position."""

from io import BytesIO

from crewai_files import FileStream
import pytest


class InterruptedStream(BytesIO):
    """Simulate a read that consumes a byte before raising."""

    fail = False

    def read(self, size: int = -1) -> bytes:
        if self.fail:
            super().read(1)
            raise OSError("read interrupted")
        return super().read(size)


def test_failed_header_read_restores_position() -> None:
    stream = InterruptedStream(b"abcdef")
    stream.seek(3)
    stream.fail = True

    with pytest.raises(OSError, match="read interrupted"):
        FileStream(stream=stream)

    assert stream.tell() == 3


def test_failed_read_restores_position_and_can_be_retried() -> None:
    stream = InterruptedStream(b"abcdef")
    source = FileStream(stream=stream)
    stream.seek(4)
    stream.fail = True

    with pytest.raises(OSError, match="read interrupted"):
        source.read()

    assert stream.tell() == 4
    stream.fail = False
    assert source.read() == b"abcdef"
    assert stream.tell() == 4
    stream.fail = True
    assert source.read() == b"abcdef"
