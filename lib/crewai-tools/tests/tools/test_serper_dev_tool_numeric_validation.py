"""Tests for SerperDevTool numeric configuration validation."""

from __future__ import annotations

import os
from typing import Any
from unittest.mock import MagicMock, patch

from crewai_tools.tools.serper_dev_tool.serper_dev_tool import SerperDevTool
import pytest
from pydantic import ValidationError


@pytest.fixture(autouse=True)
def mock_serper_api_key() -> Any:
    with patch.dict(os.environ, {"SERPER_API_KEY": "test_key"}):
        yield


@pytest.mark.parametrize("n_results", [0, -1, -10])
def test_non_positive_n_results_is_rejected(n_results: int) -> None:
    with pytest.raises(ValidationError):
        SerperDevTool(n_results=n_results)


def test_positive_n_results_limits_each_section() -> None:
    tool = SerperDevTool(n_results=2)
    fake_response = MagicMock()
    fake_response.json.return_value = {
        "organic": [
            {
                "title": f"Title {i}",
                "link": f"https://example.com/{i}",
                "snippet": "snippet",
                "position": i,
            }
            for i in range(1, 4)
        ],
        "credits": 1,
    }

    with patch(
        "crewai_tools.tools.serper_dev_tool.serper_dev_tool.requests.post",
        return_value=fake_response,
    ) as mock_post:
        result = tool._run(search_query="crewai")

    assert mock_post.call_args.kwargs["json"]["num"] == 2
    assert [item["title"] for item in result["organic"]] == ["Title 1", "Title 2"]
