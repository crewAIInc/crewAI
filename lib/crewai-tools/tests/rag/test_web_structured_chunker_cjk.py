"""WebsiteChunker and XmlChunker split unspaced CJK text at sentence ends.

#10372 added the full-width sentence and clause marks to the text chunkers
only. These two chunkers carry the same ``". "``/``! ``/``? `` separators, so
Chinese and Japanese text fell through them to the character split and chunks
ended mid-word.
"""

import pytest

from crewai_tools.rag.chunkers.structured_chunker import XmlChunker
from crewai_tools.rag.chunkers.web_chunker import WebsiteChunker

JAPANESE = "吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。何でも薄暗いじめじめした所でニャーニャー泣いていた事だけは記憶している。"
CHINESE = "今天天气很好。我们去公园散步吧！你觉得怎么样？我觉得很好。"
SENTENCE_END = "。！？"


@pytest.mark.parametrize("chunker_class", [WebsiteChunker, XmlChunker])
@pytest.mark.parametrize(
    "text", [JAPANESE * 3, CHINESE * 4], ids=["japanese", "chinese"]
)
def test_unspaced_cjk_text_is_split_at_sentence_ends(chunker_class, text):
    """Chinese and Japanese sentences end in full-width punctuation with no
    space after it, so without those separators a long text falls through to
    the character split and chunks end in the middle of a word."""
    chunks = chunker_class(chunk_size=60, chunk_overlap=10).chunk(text)

    assert len(chunks) > 1
    for chunk in chunks[:-1]:
        following = text[text.index(chunk) + len(chunk)]
        assert following in SENTENCE_END, f"chunk ends mid-sentence: {chunk!r}"


@pytest.mark.parametrize("chunker_class", [WebsiteChunker, XmlChunker])
def test_spaced_text_still_splits_at_latin_sentence_ends(chunker_class):
    text = "The cat sat on the mat. It was warm. The dog barked loudly. " * 4
    chunks = chunker_class(chunk_size=60, chunk_overlap=10).chunk(text)

    assert len(chunks) > 1
    assert all(len(chunk) <= 60 for chunk in chunks)
