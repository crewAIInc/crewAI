import pytest

from crewai_tools.rag.chunkers.text_chunker import DocxChunker, MdxChunker, TextChunker

JAPANESE = "吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。何でも薄暗いじめじめした所でニャーニャー泣いていた事だけは記憶している。"
CHINESE = "今天天气很好。我们去公园散步吧！你觉得怎么样？我觉得很好。"
SENTENCE_END = "。！？"


@pytest.mark.parametrize("chunker_class", [TextChunker, DocxChunker, MdxChunker])
@pytest.mark.parametrize("text", [JAPANESE * 3, CHINESE * 4], ids=["japanese", "chinese"])
def test_unspaced_cjk_text_is_split_at_sentence_ends(chunker_class, text):
    """Chinese and Japanese sentences end in full-width punctuation with no
    space after it, so without those separators a long text falls through to
    the character split and chunks end in the middle of a word."""
    chunks = chunker_class(chunk_size=60, chunk_overlap=10).chunk(text)

    assert len(chunks) > 1
    for chunk in chunks[:-1]:
        following = text[text.index(chunk) + len(chunk)]
        assert following in SENTENCE_END, f"chunk ends mid-sentence: {chunk!r}"


def test_spaced_text_still_splits_at_latin_sentence_ends():
    text = "The cat sat on the mat. It was warm. The dog barked loudly. " * 4
    chunks = TextChunker(chunk_size=60, chunk_overlap=10).chunk(text)

    assert len(chunks) > 1
    assert all(len(chunk) <= 60 for chunk in chunks)


def test_chunks_never_exceed_chunk_size_with_large_splits():
    # Each split is just under chunk_size; retaining one for overlap must not
    # let the next split push the chunk to nearly twice chunk_size.
    chunks = TextChunker(chunk_size=60, chunk_overlap=10).chunk(
        "a" * 55 + " " + "b" * 55 + " " + "c" * 55
    )
    assert chunks
    assert all(len(chunk) <= 60 for chunk in chunks)

    chunks = TextChunker().chunk("a" * 1400 + " " + "b" * 1400)
    assert all(len(chunk) <= 1500 for chunk in chunks)
