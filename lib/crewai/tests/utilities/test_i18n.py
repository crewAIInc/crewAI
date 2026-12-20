import pytest
from crewai.utilities.i18n import I18N


def test_load_prompts():
    i18n = I18N()
    i18n.load_prompts()
    assert i18n._prompts is not None


def test_slice():
    i18n = I18N()
    i18n.load_prompts()
    assert isinstance(i18n.slice("role_playing"), str)


def test_tools():
    i18n = I18N()
    i18n.load_prompts()
    assert isinstance(i18n.tools("ask_question"), str)


def test_retrieve():
    i18n = I18N()
    i18n.load_prompts()
    assert isinstance(i18n.retrieve("slices", "role_playing"), str)


def test_retrieve_not_found():
    i18n = I18N()
    i18n.load_prompts()
    with pytest.raises(Exception):
        i18n.retrieve("nonexistent_kind", "nonexistent_key")


def test_prompt_file():
    import os

    path = os.path.join(os.path.dirname(__file__), "prompts.json")
    i18n = I18N(prompt_file=path)
    i18n.load_prompts()
    assert isinstance(i18n.retrieve("slices", "role_playing"), str)
    assert i18n.retrieve("slices", "role_playing") == "Lorem ipsum dolor sit amet"


@pytest.mark.parametrize(
    "payload",
    [
        '["slices"]',
        '{"slices": ["role_playing"]}',
        '{"slices": {"role_playing": 123}}',
        '{"tools": {"add_image": {"name": 1}}}',
        '{"slices": {"role_playing": {"name": "x"}}}',
        '{"errors": {"missing": {"name": "x"}}}',
        '"slices"',
    ],
)
def test_prompt_file_with_invalid_structure_rejected(payload, tmp_path):
    """Structurally invalid prompt JSON fails at load, not later as a
    misleading "prompt not found" or a non-string prompt."""
    path = tmp_path / "prompts.json"
    path.write_text(payload)
    with pytest.raises(Exception, match="Invalid prompts file structure"):
        I18N(prompt_file=str(path))


def test_prompt_file_with_nested_tool_dict_accepted(tmp_path):
    """The built-in file's tools section holds one dict-valued entry."""
    path = tmp_path / "prompts.json"
    path.write_text(
        '{"tools": {"add_image": {"name": "Add", "description": "Add image"}}}'
    )
    i18n = I18N(prompt_file=str(path))
    assert i18n.tools("add_image")["name"] == "Add"
