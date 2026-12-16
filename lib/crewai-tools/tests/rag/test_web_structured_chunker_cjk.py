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


@pytest.mark.parametrize("chunker_class", [WebsiteChunker, XmlChunker])
@pytest.mark.parametrize(
    "text, tail",
    [
        ("これは文章です。", "これは文章です"),
        ("おはようございます！", "おはようございます"),
        ("元気ですか？", "元気ですか"),
    ],
)
def test_last_chunk_matches_the_text_chunkers_punctuation_behavior(
    chunker_class, text, tail
):
    """The full-width separators route short text through the separator split,
    which drops a trailing delimiter when the last split part is empty. The
    text chunkers behave the same way after #10372, so this pins the shared
    behavior rather than asserting on the last chunk the sentence-boundary
    test skips."""
    chunks = chunker_class().chunk(text)

    assert chunks == [tail]


@pytest.mark.parametrize("chunker_class", [WebsiteChunker, XmlChunker])
def test_cjk_pieces_merge_to_the_text_chunkers_chunk_lengths(chunker_class):
    """Two CJK pieces that fit separately but not together merge with overlap
    the same way the text chunkers do after #10372, whose merge keeps the last
    piece even when it pushes the chunk past ``chunk_size``. Pins the shared
    behavior; the shared splitter's overlap eviction is the piece to fix."""
    text = "甲" * 40 + "。" + "乙" * 40

    chunks = chunker_class(chunk_size=60, chunk_overlap=10).chunk(text)

    assert [len(chunk) for chunk in chunks] == [40, 81]
    assert chunks[0] == "甲" * 40
    assert chunks[1] == text
