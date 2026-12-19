from pydantic import BaseModel

from crewai.utilities.config import process_config


class _Model(BaseModel):
    options: dict | None = None
    name: str | None = None


def test_process_config_merges_dict_config_under_explicit_values() -> None:
    values = {
        "options": {"a": 1},
        "config": {"options": {"a": 99, "b": 2}, "name": "from-config"},
    }

    result = process_config(values, _Model)

    # Explicit keys win; config-only sub-keys are no longer dropped.
    assert result == {"options": {"a": 1, "b": 2}, "name": "from-config"}


def test_process_config_explicit_scalar_still_wins() -> None:
    values = {"name": "explicit", "config": {"name": "from-config"}}

    assert process_config(values, _Model) == {"name": "explicit"}


def test_process_config_ignores_unknown_keys() -> None:
    values = {"config": {"unknown": 1, "name": "from-config"}}

    assert process_config(values, _Model) == {"name": "from-config"}
