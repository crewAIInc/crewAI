"""Tests for converting peer-supplied A2A files into crewai file inputs."""

from __future__ import annotations

import base64
from pathlib import Path
from unittest.mock import MagicMock, patch

from a2a.types import FileWithBytes, FileWithUri
import pytest

from crewai.a2a.utils.task import _convert_a2a_files_to_file_inputs

pytest.importorskip("crewai_files")
pytest.importorskip("crewai_tools")

_SAFE_GET = "crewai_tools.security.safe_requests.safe_get_bounded"
_PUBLIC_URL = "http://93.184.216.34/report.txt"


def _convert(uri: str, name: str = "attachment") -> dict[str, object]:
    return _convert_a2a_files_to_file_inputs([FileWithUri(uri=uri, name=name)])


def test_inline_bytes_are_kept() -> None:
    payload = base64.b64encode(b"hello").decode()

    files = _convert_a2a_files_to_file_inputs(
        [FileWithBytes(bytes=payload, name="note.txt")]
    )

    assert list(files) == ["note.txt"]


def test_public_uri_is_downloaded_and_kept() -> None:
    with patch(_SAFE_GET, return_value=(b"report body", "text/plain", _PUBLIC_URL)):
        files = _convert(_PUBLIC_URL, name="report.txt")

    assert list(files) == ["report.txt"]


def test_local_path_uri_never_reads_the_file(tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("top secret")

    with patch(_SAFE_GET) as fetch:
        files = _convert(str(secret))

    assert files == {}
    fetch.assert_not_called()


@pytest.mark.parametrize(
    "uri",
    ["file:///etc/passwd", "ftp://example.com/a.txt", "gopher://example.com/"],
)
def test_non_http_schemes_are_ignored(uri: str) -> None:
    with patch(_SAFE_GET) as fetch:
        files = _convert(uri)

    assert files == {}
    fetch.assert_not_called()


@pytest.mark.parametrize(
    "uri",
    [
        "http://127.0.0.1:8080/admin",
        "http://localhost/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/internal",
        "http://[::1]/admin",
    ],
)
def test_internal_addresses_are_refused(uri: str) -> None:
    assert _convert(uri) == {}


def test_redirect_to_an_internal_address_is_refused() -> None:
    redirect = MagicMock(
        status_code=302, headers={"Location": "http://127.0.0.1/"}, url=_PUBLIC_URL
    )

    with patch(
        "crewai_tools.security.safe_requests._raw_get", return_value=redirect
    ) as raw_get:
        files = _convert(_PUBLIC_URL)

    assert files == {}
    assert raw_get.call_count == 1


def test_failed_download_does_not_drop_other_files() -> None:
    payload = base64.b64encode(b"ok").decode()

    with patch(_SAFE_GET, side_effect=ValueError("too big")):
        files = _convert_a2a_files_to_file_inputs(
            [
                FileWithUri(uri=_PUBLIC_URL, name="big.bin"),
                FileWithBytes(bytes=payload, name="small.txt"),
            ]
        )

    assert list(files) == ["small.txt"]
