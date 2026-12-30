from unittest.mock import Mock, patch

from crewai_tools.tools.exa_tools import exa_search_tool
import pytest


@pytest.mark.parametrize("option", ["content", "highlights", "summary"])
@pytest.mark.parametrize("value", [{}, True, False, None])
def test_exa_preserves_empty_content_options(option, value):
    client = Mock(headers={})
    options = {"content": False, "highlights": False, "summary": False, option: value}
    with patch.object(exa_search_tool, "Exa", return_value=client):
        tool = exa_search_tool.ExaSearchTool(api_key="offline-key", **options)

    tool.run(search_query="offline query")

    if value is True or isinstance(value, dict):
        sdk_option = "text" if option == "content" else option
        client.search_and_contents.assert_called_once_with(
            "offline query", **{sdk_option: value}, type="auto"
        )
        client.search.assert_not_called()
    else:
        client.search.assert_called_once_with("offline query", type="auto")
        client.search_and_contents.assert_not_called()
