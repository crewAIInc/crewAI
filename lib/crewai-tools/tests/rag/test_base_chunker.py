"""Regression tests for BaseChunker and RecursiveCharacterTextSplitter."""

import pytest

from crewai_tools.rag.chunkers.base_chunker import (
    BaseChunker,
    RecursiveCharacterTextSplitter,
)
from crewai_tools.rag.chunkers.text_chunker import DocxChunker, MdxChunker, TextChunker


class TestTrailingSeparators:
    @pytest.mark.parametrize("chunker_class", [TextChunker, DocxChunker, MdxChunker])
    @pytest.mark.parametrize(
        "text",
        [
            "これは文章です。",
            "你好！",
            "怎么样？",
            "item one; item two;",
            "alpha, beta,",
        ],
    )
    def test_trailing_separator_is_preserved(
        self, chunker_class: type[BaseChunker], text: str
    ) -> None:
        assert chunker_class().chunk(text) == [text]

    def test_multiple_trailing_separators_are_preserved(self) -> None:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=100, chunk_overlap=0, separators=["。"], keep_separator=True
        )
        assert splitter.split_text("甲。乙。。") == ["甲。乙。。"]

    def test_separator_only_text_is_preserved(self) -> None:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=100, chunk_overlap=0, separators=["。"], keep_separator=True
        )
        assert splitter.split_text("。") == ["。"]


class TestMergeSplitsChunkSizeBound:
    @pytest.mark.parametrize("chunker_class", [TextChunker, DocxChunker, MdxChunker])
    def test_emitted_chunks_do_not_exceed_chunk_size(
        self, chunker_class: type[BaseChunker]
    ) -> None:
        text = "甲" * 40 + "。" + "乙" * 40
        chunks = chunker_class(chunk_size=60, chunk_overlap=10).chunk(text)

        assert chunks == ["甲" * 40, "。" + "乙" * 40]
        assert all(len(c) <= 60 for c in chunks)

    def test_overlap_evicted_when_next_split_would_exceed_chunk_size(self) -> None:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=20, chunk_overlap=10, separators=["|"], keep_separator=True
        )
        # First piece fits within overlap (8 <= 10), but combining it with the
        # next piece (15) would produce 23 > chunk_size (20).
        chunks = splitter.split_text("a" * 8 + "|" + "b" * 14)

        assert chunks == ["a" * 8, "|" + "b" * 14]
        assert all(len(c) <= 20 for c in chunks)

    def test_overlap_is_kept_when_it_fits_within_chunk_size(self) -> None:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=10, chunk_overlap=4, separators=[" "], keep_separator=True
        )
        chunks = splitter.split_text("aaa bbb ccc ddd")

        assert chunks == ["aaa bbb", " bbb ccc", " ccc ddd"]
        assert all(len(c) <= 10 for c in chunks)

    def test_keep_separator_false_accounts_for_separator_length(self) -> None:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=10, chunk_overlap=4, separators=["--"], keep_separator=False
        )
        chunks = splitter.split_text("aaaa--bbbb--cccc")

        assert chunks == ["aaaa--bbbb", "bbbb--cccc"]
        assert all(len(c) <= 10 for c in chunks)
