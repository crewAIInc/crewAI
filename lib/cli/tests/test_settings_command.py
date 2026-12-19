import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock, call

from crewai_cli.settings.main import SettingsCommand
from crewai_cli.config import (
    Settings,
    USER_SETTINGS_KEYS,
    CLI_SETTINGS_KEYS,
    DEFAULT_CLI_SETTINGS,
    HIDDEN_SETTINGS_KEYS,
    READONLY_SETTINGS_KEYS,
)
import shutil

import pytest

from crewai_cli.user_data import update_user_data


class TestSettingsCommand(unittest.TestCase):
    def setUp(self):
        self.test_dir = Path(tempfile.mkdtemp())
        self.config_path = self.test_dir / "settings.json"
        self.settings = Settings(config_path=self.config_path)
        self.settings_command = SettingsCommand(
            settings_kwargs={"config_path": self.config_path}
        )

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    @patch("crewai_cli.settings.main.console")
    @patch("crewai_cli.settings.main.Table")
    def test_list_settings(self, mock_table_class, mock_console):
        mock_table_instance = MagicMock()
        mock_table_class.return_value = mock_table_instance

        self.settings_command.list()

        mock_table_instance.add_row.assert_has_calls(
            [
                call(
                    field_name,
                    getattr(self.settings, field_name) or "Not set",
                    field_info.description,
                )
                for field_name, field_info in Settings.model_fields.items()
                if field_name not in HIDDEN_SETTINGS_KEYS
            ]
        )

        mock_console.print.assert_called_once_with(mock_table_instance)

    def test_set_valid_keys(self):
        valid_keys = Settings.model_fields.keys() - (
            READONLY_SETTINGS_KEYS + HIDDEN_SETTINGS_KEYS
        )
        for key in valid_keys:
            if key == "oauth2_extra":
                test_value = '{"scope": "value"}'
                expected = {"scope": "value"}
            else:
                test_value = f"some_value_for_{key}"
                expected = test_value
            self.settings_command.set(key, test_value)
            self.assertEqual(
                getattr(self.settings_command.settings, key), expected
            )

    def test_set_dict_value_is_parsed_and_survives_reload(self):
        with patch("crewai_cli.settings.main.console"):
            self.settings_command.set("oauth2_extra", '{"scope": "admin"}')

        self.assertEqual(
            self.settings_command.settings.oauth2_extra, {"scope": "admin"}
        )
        reloaded = Settings(config_path=self.config_path)
        self.assertEqual(reloaded.oauth2_extra, {"scope": "admin"})

    def test_set_rejects_value_that_does_not_match_field_type(self):
        with patch("crewai_cli.settings.main.console"):
            with self.assertRaises(SystemExit):
                self.settings_command.set("oauth2_extra", "not-json")

        self.assertEqual(self.settings_command.settings.oauth2_extra, {})
        self.assertFalse(self.config_path.exists())

    def test_set_rejects_field_names_that_are_not_settings(self):
        with patch("crewai_cli.settings.main.console"):
            with self.assertRaises(SystemExit):
                self.settings_command.set("dump", "value")

    def test_set_invalid_key(self):
        with self.assertRaises(SystemExit):
            self.settings_command.set("invalid_key", "value")

    def test_set_readonly_keys(self):
        for key in READONLY_SETTINGS_KEYS:
            with self.assertRaises(SystemExit):
                self.settings_command.set(key, "some_readonly_key_value")

    def test_set_hidden_keys(self):
        for key in HIDDEN_SETTINGS_KEYS:
            with self.assertRaises(SystemExit):
                self.settings_command.set(key, "some_hidden_key_value")

    def test_reset_all_settings(self):
        for key in USER_SETTINGS_KEYS + CLI_SETTINGS_KEYS:
            setattr(self.settings_command.settings, key, f"custom_value_for_{key}")
        self.settings_command.settings.dump()

        self.settings_command.reset_all_settings()

        for key in USER_SETTINGS_KEYS:
            self.assertEqual(getattr(self.settings_command.settings, key), None)

        for key in CLI_SETTINGS_KEYS:
            self.assertEqual(
                getattr(self.settings_command.settings, key), DEFAULT_CLI_SETTINGS.get(key)
            )


@pytest.mark.parametrize(
    ("recorded", "says"),
    [
        (None, "Not set"),
        (
            {
                "trace_consent": False,
                "first_execution_done": True,
                "trace_consent_asked": True,
            },
            "❌ Disabled",
        ),
        # Written by older versions for runs where nobody could be asked too:
        # `crewai traces status` calls it not set, and so does this list.
        ({"trace_consent": False, "first_execution_done": True}, "Not set"),
        ({"trace_consent": True, "first_execution_done": True}, "✅ Enabled"),
    ],
)
def test_list_shows_trace_consent_like_traces_status(
    tmp_path, monkeypatch, recorded, says
):
    monkeypatch.setenv("CREWAI_STORAGE_DIR", "crewai_cli_settings_list")
    monkeypatch.setattr(
        "crewai_core.paths.appdirs.user_data_dir",
        lambda app, author: str(tmp_path / app),
    )
    if recorded is not None:
        update_user_data(recorded)
    table = MagicMock()
    monkeypatch.setattr("crewai_cli.settings.main.Table", lambda **_: table)
    monkeypatch.setattr("crewai_cli.settings.main.console", MagicMock())

    SettingsCommand(settings_kwargs={"config_path": tmp_path / "settings.json"}).list()

    table.add_row.assert_any_call(
        "trace_consent", says, "Whether trace collection is enabled"
    )
