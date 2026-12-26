"""Tests for CrewAI Core settings."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading

import crewai_core.settings as settings_module
import pytest


def test_concurrent_settings_instances_keep_configured_enterprise_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent settings probes must not make a worker use fallback settings."""
    config_path = tmp_path / "config" / "settings.json"
    config_path.parent.mkdir()
    enterprise_url = "https://enterprise.example.com"
    config_path.write_text(json.dumps({"enterprise_base_url": enterprise_url}))
    monkeypatch.setattr(settings_module, "DEFAULT_CONFIG_PATH", config_path)

    original_unlink = Path.unlink
    shared_probe_barrier = threading.Barrier(2)

    def synchronize_shared_probe_unlink(path: Path, missing_ok: bool = False) -> None:
        if path.name == ".crewai_write_test":
            shared_probe_barrier.wait(timeout=1)
        original_unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", synchronize_shared_probe_unlink)

    with ThreadPoolExecutor(max_workers=2) as executor:
        settings = list(executor.map(lambda _: settings_module.Settings(), range(2)))

    assert [item.enterprise_base_url for item in settings] == [enterprise_url] * 2
    assert not list(config_path.parent.glob(".crewai_write_test.*"))


@pytest.mark.parametrize("payload", ['["org"]', '"hello"', "42", "null"])
def test_non_object_settings_file_falls_back_to_defaults(
    tmp_path: Path, payload: str
) -> None:
    """Valid JSON that is not an object is ignored, like corrupt JSON."""
    config_path = tmp_path / "settings.json"
    config_path.write_text(payload)

    settings = settings_module.Settings(config_path=config_path)

    assert settings.org_name is None
    assert settings.enterprise_base_url is not None


def test_dump_replaces_non_object_settings_file(tmp_path: Path) -> None:
    config_path = tmp_path / "settings.json"
    config_path.write_text('["org"]')
    settings = settings_module.Settings(config_path=config_path)
    settings.org_name = "acme"

    settings.dump()

    assert json.loads(config_path.read_text())["org_name"] == "acme"
