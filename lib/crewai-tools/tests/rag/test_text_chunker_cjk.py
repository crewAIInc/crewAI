import pytest

from crewai_tools.rag.chunkers.base_chunker import BaseChunker
from crewai_tools.rag.chunkers.default_chunker import DefaultChunker
from crewai_tools.rag.chunkers.structured_chunker import XmlChunker
from crewai_tools.rag.chunkers.text_chunker import DocxChunker, MdxChunker, TextChunker
from crewai_tools.rag.chunkers.web_chunker import WebsiteChunker

JAPANESE = "吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。何でも薄暗いじめじめした所でニャーニャー泣いていた事だけは記憶している。"
CHINESE = "今天天气很好。我们去公园散步吧！你觉得怎么样？我觉得很好。"
SENTENCE_END = "。！？"


@pytest.mark.parametrize(
    "chunker_class",
    [
        BaseChunker,
        DefaultChunker,
        TextChunker,
        DocxChunker,
        MdxChunker,
        WebsiteChunker,
        XmlChunker,
    ],
)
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


@pytest.mark.parametrize(
    "chunker_class",
    [BaseChunker, DefaultChunker, WebsiteChunker, XmlChunker],
)
@pytest.mark.parametrize("separator", ["；", "，", "、"])
def test_unspaced_cjk_long_sentence_splits_at_clause_punctuation(
    chunker_class, separator
):
    clause = "第一段测试文字用来验证没有句号时也能在全角标点处正确切分"
    text = separator.join([clause] * 3)
    chunks = chunker_class(chunk_size=60, chunk_overlap=10).chunk(text)

    assert len(chunks) > 1
    assert all(len(chunk) <= 60 for chunk in chunks)
    for chunk in chunks[:-1]:
        following = text[text.index(chunk) + len(chunk)]
        assert following == separator, f"chunk ends mid-clause: {chunk!r}"


def test_spaced_text_still_splits_at_latin_sentence_ends():
    text = "The cat sat on the mat. It was warm. The dog barked loudly. " * 4
    chunks = TextChunker(chunk_size=60, chunk_overlap=10).chunk(text)

    assert len(chunks) > 1
    assert all(len(chunk) <= 60 for chunk in chunks)


def test_xml_chunker_prefers_tag_boundaries_over_cjk_punctuation():
    xml = "<item>第一句。第二句。</item>" * 4
    chunks = XmlChunker(chunk_size=35, chunk_overlap=0).chunk(xml)

    assert len(chunks) > 1
    assert all(chunk.startswith("<item>") or chunk.startswith("><item>") for chunk in chunks)


@pytest.mark.parametrize("text", ["今天天气很好。", "甲。乙。。", "。"])
def test_base_chunker_preserves_trailing_cjk_punctuation(text):
    chunker = BaseChunker(chunk_size=100, chunk_overlap=0)
    assert chunker.chunk(text) == [text]


def test_base_chunker_preserves_trailing_punctuation_across_chunks():
    text = "第一句话。第二句话。第三句话。"
    chunks = BaseChunker(chunk_size=8, chunk_overlap=2).chunk(text)

    assert len(chunks) > 1
    assert chunks[-1].endswith("。")
