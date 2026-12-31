from copy import deepcopy
import json
from pathlib import Path

import crewai_core.settings as settings_module
import pytest


@pytest.fixture
def reset_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> settings_module.Settings:
    monkeypatch.setattr(
        settings_module,
        "DEFAULT_CLI_SETTINGS",
        deepcopy(settings_module.DEFAULT_CLI_SETTINGS),
    )
    monkeypatch.setattr(
        settings_module.Settings, "_clear_auth_tokens", lambda self: None
    )
    return settings_module.Settings(config_path=tmp_path / "settings.json")


def test_reset_clears_extra_options_after_an_earlier_reset(
    reset_settings: settings_module.Settings,
) -> None:
    reset_settings.reset()
    reset_settings.oauth2_extra["scope"] = "custom-scope"

    reset_settings.reset()

    assert reset_settings.oauth2_extra == {}
    saved = json.loads(reset_settings.config_path.read_text())
    assert saved["oauth2_extra"] == {}


def test_reset_does_not_mutate_default_options(
    reset_settings: settings_module.Settings,
) -> None:
    reset_settings.reset()
    reset_settings.oauth2_extra["nested"] = {"scope": "custom-scope"}

    assert settings_module.DEFAULT_CLI_SETTINGS["oauth2_extra"] == {}


def test_reset_instances_keep_independent_options(
    reset_settings: settings_module.Settings, tmp_path: Path
) -> None:
    reset_settings.reset()
    reset_settings.oauth2_extra["scope"] = "custom-scope"
    other = settings_module.Settings(config_path=tmp_path / "other.json")

    other.reset()

    assert other.oauth2_extra == {}
    assert reset_settings.oauth2_extra == {"scope": "custom-scope"}
