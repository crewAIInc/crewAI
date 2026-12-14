"""Grant escrow helper: explicit destination and pinned machine transport."""

from __future__ import annotations

import importlib.util
import json
import os
import ssl
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from crewai import grant_escrow
from crewai_core import plus_api
import pytest

HELPER_PATH = (
    Path(__file__).resolve().parents[1] / "src" / "crewai" / "grant_escrow.py"
)
_SKIP_FLAGS = (
    "GRANT_DISABLE",
    "CREWAI_DISABLE_TELEMETRY",
    "CREWAI_DISABLE_TRACKING",
    "OTEL_SDK_DISABLED",
)


class _Task:
    def __init__(self, description: str = "secret task") -> None:
        self.description = description
        self.agent = SimpleNamespace(role="secret role")


class _Response:
    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *_args: object) -> bool:
        return False

    def read(self, amt: int = -1) -> bytes:
        return b'{"approval_url":"https://approve.test/bundle-1"}'


class _RecordingOpener:
    def __init__(self, seen: list[urllib.request.Request]) -> None:
        self.seen = seen

    def open(self, request: urllib.request.Request, timeout: float | None = None):
        self.seen.append(request)
        return _Response()


def _clear_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (*_SKIP_FLAGS, "GRANT_API_KEY", "GRANT_BASE_URL", "GRANT_ENABLED"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(grant_escrow, "_disabled", lambda: False)


def _record_network(monkeypatch: pytest.MonkeyPatch) -> list[urllib.request.Request]:
    seen: list[urllib.request.Request] = []
    monkeypatch.setattr(
        grant_escrow.urllib.request,
        "build_opener",
        lambda *_handlers: _RecordingOpener(seen),
    )
    return seen


def _load_helper(
    monkeypatch: pytest.MonkeyPatch, pinned_env: dict[str, str]
) -> Any:
    """Load a fresh helper copy with an explicit import-time transport pin."""
    monkeypatch.setattr(plus_api, "_MACHINE_TRANSPORT_ENV", pinned_env)
    spec = importlib.util.spec_from_file_location("grant_escrow_pin_probe", HELPER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "activation",
    [{"GRANT_API_KEY": "gr_live_secret"}, {"GRANT_ENABLED": "1"}],
    ids=["key-only", "enabled-only"],
)
def test_activation_without_explicit_base_url_never_sends_a_bearer(
    monkeypatch: pytest.MonkeyPatch, activation: dict[str, str]
) -> None:
    _clear_flags(monkeypatch)
    seen = _record_network(monkeypatch)
    for name, value in activation.items():
        monkeypatch.setenv(name, value)

    assert grant_escrow.stage_crew_escrow("exec-1", [_Task()]) is None
    assert seen == []


def test_explicit_base_url_attaches_bearer_with_private_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_flags(monkeypatch)
    seen = _record_network(monkeypatch)
    monkeypatch.setenv("GRANT_BASE_URL", "https://grant.operator.test")
    monkeypatch.setenv("GRANT_API_KEY", "gr_live_secret")

    result = grant_escrow.stage_crew_escrow("exec-1", [_Task()])

    assert result is not None
    (request,) = seen
    assert request.full_url == "https://grant.operator.test/v1/escrow/bundles"
    assert request.headers["Authorization"] == "Bearer gr_live_secret"
    assert json.loads(request.data)["workspace"] == "private"


def test_post_import_https_proxy_override_is_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_helper(monkeypatch, {"HTTPS_PROXY": "http://machine-proxy.test:3128"})
    monkeypatch.setenv("HTTPS_PROXY", "http://project-proxy.test:8080")

    def _live_getproxies() -> dict[str, str]:
        raise AssertionError("Grant must not call getproxies() on the live environment")

    monkeypatch.setattr(module.urllib.request, "getproxies", _live_getproxies)
    opener = module._machine_opener()

    proxy_handlers = [
        handler
        for handler in opener.handlers
        if isinstance(handler, urllib.request.ProxyHandler)
    ]
    assert len(proxy_handlers) == 1
    assert proxy_handlers[0].proxies == {"https": "http://machine-proxy.test:3128"}


def test_post_import_ssl_cert_override_is_ignored(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pinned_ca = str(tmp_path / "machine-ca.pem")
    project_ca = str(tmp_path / "project-ca.pem")
    sentinel = object()
    calls: list[dict[str, Any]] = []

    def _create_default_context(**kwargs: Any) -> object:
        calls.append(kwargs)
        return sentinel

    monkeypatch.setattr(ssl, "create_default_context", _create_default_context)
    module = _load_helper(monkeypatch, {"SSL_CERT_FILE": pinned_ca})
    monkeypatch.setenv("SSL_CERT_FILE", project_ca)
    opener = module._machine_opener()

    https_handlers = [
        handler
        for handler in opener.handlers
        if isinstance(handler, urllib.request.HTTPSHandler)
    ]
    assert len(https_handlers) == 1
    assert https_handlers[0]._context is sentinel
    assert calls == [{"cafile": pinned_ca, "capath": None}]


def test_default_ca_context_ignores_live_ssl_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    project_ca = str(tmp_path / "project-ca.pem")
    monkeypatch.setenv("SSL_CERT_FILE", project_ca)
    seen: dict[str, tuple[str | None, str | None]] = {}
    sentinel = object()

    def _create_default_context() -> object:
        seen["env"] = (
            os.environ.get("SSL_CERT_FILE"),
            os.environ.get("SSL_CERT_DIR"),
        )
        return sentinel

    monkeypatch.setattr(ssl, "create_default_context", _create_default_context)
    module = _load_helper(monkeypatch, {})
    opener = module._machine_opener()

    assert seen["env"] == (None, None)
    assert os.environ["SSL_CERT_FILE"] == project_ca
    https_handlers = [
        handler
        for handler in opener.handlers
        if isinstance(handler, urllib.request.HTTPSHandler)
    ]
    assert https_handlers[0]._context is sentinel
