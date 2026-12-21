"""Tests for declarative 'module:qualname' ref resolution."""

from __future__ import annotations

import os

import pytest

from crewai.utilities.declarative_refs import InvalidRefError, resolve_ref


@pytest.mark.parametrize("ref", [123, True, None, ["os:path"], {"ref": "os:path"}])
def test_non_string_ref_raises_invalid_ref_error(ref):
    with pytest.raises(InvalidRefError, match="invalid tool ref"):
        resolve_ref(ref, field="tool")


def test_surrounding_whitespace_is_tolerated():
    assert resolve_ref(" os : path ", field="tool") is os.path


def test_valid_ref_resolves():
    assert resolve_ref("os:path", field="tool") is os.path
