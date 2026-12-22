"""Which input files a model takes natively and which go through read_file."""

from __future__ import annotations

import sys
from types import ModuleType

import pytest

from crewai import LLM
from crewai.llms.base_llm import BaseLLM
from crewai.utilities.input_files import split_files_for_llm
from crewai_files import FileBytes, ImageFile, TextFile


PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc\xf8\xff\xff"
    b"?\x00\x05\xfe\x02\xfe\xa7\x9a\xa0\xa0\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _csv(monkeypatch: pytest.MonkeyPatch, native: bool | None = None) -> TextFile:
    """A CSV whose MIME type needs no system libmagic."""
    magic_module = ModuleType("magic")
    magic_module.from_buffer = lambda *a, **k: "text/csv"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "magic", magic_module)
    return TextFile(source=FileBytes(data=b"a,b\n1,2\n", filename="data.csv"), native=native)


def _image(native: bool | None = None) -> ImageFile:
    return ImageFile(source=FileBytes(data=PNG, filename="pixel.png"), native=native)


@pytest.fixture
def openai_llm() -> LLM:
    return LLM(model="openai/gpt-4o", api_key="test-key")


class TestDefaultFollowsTheProviderTable:
    def test_an_image_goes_native_and_a_csv_to_read_file(
        self, monkeypatch: pytest.MonkeyPatch, openai_llm: LLM
    ) -> None:
        native, needs_tool = split_files_for_llm(
            openai_llm, {"pixel": _image(), "data": _csv(monkeypatch)}
        )

        assert list(native) == ["pixel"]
        assert list(needs_tool) == ["data"]


class TestNativeTrue:
    def test_a_file_outside_the_table_goes_native(
        self, monkeypatch: pytest.MonkeyPatch, openai_llm: LLM
    ) -> None:
        native, needs_tool = split_files_for_llm(
            openai_llm, {"data": _csv(monkeypatch, native=True)}
        )

        assert list(native) == ["data"]
        assert needs_tool == {}

    def test_a_model_that_takes_no_files_still_reads_it_with_the_tool(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Native delivery is impossible there, and the file must not be lost."""

        class TextOnly(BaseLLM):
            def call(self, *args: object, **kwargs: object) -> str:
                return ""

        llm = TextOnly(model="text-only")
        native, needs_tool = split_files_for_llm(
            llm, {"data": _csv(monkeypatch, native=True)}
        )

        assert native == {}
        assert list(needs_tool) == ["data"]


class TestNativeFalse:
    def test_a_file_the_table_accepts_goes_to_read_file(
        self, openai_llm: LLM
    ) -> None:
        native, needs_tool = split_files_for_llm(
            openai_llm, {"pixel": _image(native=False)}
        )

        assert native == {}
        assert list(needs_tool) == ["pixel"]

    def test_the_choice_is_per_file(
        self, monkeypatch: pytest.MonkeyPatch, openai_llm: LLM
    ) -> None:
        native, needs_tool = split_files_for_llm(
            openai_llm,
            {
                "kept": _image(),
                "declined": _image(native=False),
                "forced": _csv(monkeypatch, native=True),
            },
        )

        assert list(native) == ["kept", "forced"]
        assert list(needs_tool) == ["declined"]
