"""``crewai_core.paths`` finds the folders appdirs 1.4.4 found.

Earlier releases found these folders with appdirs, and saved state (memory,
flow state, consent, logins) lives in them, so any difference here moves a
user's data. appdirs is a dev dependency only to serve as this reference.

CI runs on Linux and emulates macOS and Windows; run this file on those systems
when changing ``crewai_core.paths``.
"""

from __future__ import annotations

import ctypes
import os
import sys
from types import SimpleNamespace

import appdirs
from crewai_core import paths
import pytest


ENVIRONMENTS: dict[str, dict[str, str]] = {
    "unset": {},
    "xdg": {"XDG_DATA_HOME": "/xdg/data", "XDG_CACHE_HOME": "/xdg/cache"},
    "xdg_empty": {"XDG_DATA_HOME": "", "XDG_CACHE_HOME": ""},
    "xdg_relative": {"XDG_DATA_HOME": "rel/data", "XDG_CACHE_HOME": "rel/cache"},
    "windows_overrides": {
        "LOCALAPPDATA": r"C:\elsewhere",
        "WIN_PD_OVERRIDE_LOCAL_APPDATA": r"C:\elsewhere",
    },
}
APP_NAMES = [None, "crewai", "my-project"]
WINDOWS_LOCAL_APP_DATA = r"C:\Users\someone\AppData\Local"


def _use_environment(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    for variables in ENVIRONMENTS.values():
        for variable in variables:
            monkeypatch.delenv(variable, raising=False)
    for variable, value in ENVIRONMENTS[name].items():
        monkeypatch.setenv(variable, value)


def _assert_folders_match_appdirs() -> None:
    for app_name in APP_NAMES:
        assert paths.user_data_dir(app_name) == appdirs.user_data_dir(
            app_name, "CrewAI"
        )
    assert paths.user_data_dir() == appdirs.user_data_dir()
    assert paths.user_cache_dir("crewai") == appdirs.user_cache_dir("crewai")


@pytest.mark.parametrize("environment", ENVIRONMENTS)
def test_folders_match_appdirs_on_this_platform(
    monkeypatch: pytest.MonkeyPatch, environment: str
) -> None:
    _use_environment(monkeypatch, environment)

    _assert_folders_match_appdirs()


@pytest.mark.parametrize("environment", ENVIRONMENTS)
@pytest.mark.parametrize("platform", ["darwin", "linux", "win32"])
def test_folders_match_appdirs_on_each_platform(
    monkeypatch: pytest.MonkeyPatch, platform: str, environment: str
) -> None:
    def appdirs_win_folder(csidl_name: str) -> str:
        assert csidl_name == "CSIDL_LOCAL_APPDATA"
        return WINDOWS_LOCAL_APP_DATA

    _use_environment(monkeypatch, environment)
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr("appdirs.system", platform)
    # appdirs defines _get_win_folder only when imported on Windows.
    monkeypatch.setattr("appdirs._get_win_folder", appdirs_win_folder, raising=False)
    monkeypatch.setattr(paths, "_local_app_data", lambda: WINDOWS_LOCAL_APP_DATA)

    _assert_folders_match_appdirs()


@pytest.mark.skipif(sys.platform == "linux", reason="Linux follows XDG_DATA_HOME")
def test_the_environment_cannot_move_storage_off_linux(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A project's ``.env`` can set these variables; on macOS and Windows they
    must not decide where crewai reads and writes saved state."""
    for variable, value in {
        **ENVIRONMENTS["xdg"],
        **ENVIRONMENTS["windows_overrides"],
    }.items():
        monkeypatch.setenv(variable, value)

    for folder in (paths.user_data_dir("crewai"), paths.user_cache_dir("crewai")):
        assert "xdg" not in folder
        assert "elsewhere" not in folder
        assert os.path.isabs(folder)


def _fake_windll(
    monkeypatch: pytest.MonkeyPatch, folder: str, hresult: int = 0, short: str = ""
) -> None:
    def get_folder(
        hwnd: None,
        csidl: int,
        token: None,
        flags: int,
        buf: ctypes.Array[ctypes.c_wchar],
    ) -> int:
        assert csidl == 28  # CSIDL_LOCAL_APPDATA
        buf.value = folder
        return hresult

    def get_short_name(
        long_name: str, buf: ctypes.Array[ctypes.c_wchar], size: int
    ) -> int:
        buf.value = short
        return len(short)

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        "ctypes.windll",
        SimpleNamespace(
            shell32=SimpleNamespace(SHGetFolderPathW=get_folder),
            kernel32=SimpleNamespace(GetShortPathNameW=get_short_name),
        ),
        raising=False,
    )


def test_the_windows_folder_comes_from_the_known_folder_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_windll(monkeypatch, WINDOWS_LOCAL_APP_DATA)

    assert paths._local_app_data() == WINDOWS_LOCAL_APP_DATA


def test_a_windows_folder_outside_latin_1_uses_its_short_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_windll(
        monkeypatch, "C:\\Users\\\u0416\\AppData\\Local", short=r"C:\Users\D0AA~1"
    )

    assert paths._local_app_data() == r"C:\Users\D0AA~1"


@pytest.mark.parametrize(
    ("folder", "hresult"), [("", 0), (WINDOWS_LOCAL_APP_DATA, -2147467259)]
)
def test_a_failed_windows_folder_lookup_raises_instead_of_using_the_working_directory(
    monkeypatch: pytest.MonkeyPatch, folder: str, hresult: int
) -> None:
    _fake_windll(monkeypatch, folder, hresult=hresult)

    with pytest.raises(OSError, match=r"local application-data folder .*HRESULT"):
        paths.user_data_dir("crewai")
