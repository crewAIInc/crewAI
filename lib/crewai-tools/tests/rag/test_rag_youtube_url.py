from unittest.mock import MagicMock, patch

import pytest

from crewai_tools.adapters.crewai_rag_adapter import CrewAIRagAdapter
from crewai_tools.rag.base_loader import LoaderResult
from crewai_tools.rag.data_types import DataType


@pytest.mark.parametrize(
    ("kwargs", "expected_types"),
    [
        ({"youtube_url": "https://www.youtube.com/watch?v=abcdefghijk"}, [DataType.YOUTUBE_VIDEO]),
        ({"youtube_url": "https://www.youtube.com/watch?v=abcdefghijk", "data_type": "file"}, [DataType.YOUTUBE_VIDEO]),
        (
            {"url": "https://example.com", "youtube_url": "https://www.youtube.com/watch?v=abcdefghijk"},
            [DataType.WEBSITE, DataType.YOUTUBE_VIDEO],
        ),
        (
            {"youtube_url": "https://www.youtube.com/watch?v=abcdefghijk", "data_type": DataType.WEBSITE},
            [DataType.WEBSITE],
        ),
    ],
)
def test_youtube_url_selects_transcript_loader_unless_type_is_explicit(kwargs, expected_types):
    client = MagicMock()
    loader = MagicMock()
    loader.load.return_value = LoaderResult(content="text", source="url", metadata={}, doc_id="id")
    chunker = MagicMock()
    chunker.chunk.return_value = ["text"]
    seen = []

    def get_loader(data_type):
        seen.append(data_type)
        return loader

    with (
        patch("crewai_tools.adapters.crewai_rag_adapter.get_rag_client", return_value=client),
        patch.object(DataType, "get_loader", get_loader),
        patch.object(DataType, "get_chunker", return_value=chunker),
    ):
        adapter = CrewAIRagAdapter()
        adapter.add(**kwargs)

    assert seen == expected_types
