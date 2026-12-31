"""Utility functions for the unified memory system."""

from __future__ import annotations

import re


def sanitize_scope_name(name: str) -> str:
    """Sanitize a name for use in hierarchical scope paths.

    Converts to lowercase, replaces non-alphanumeric chars (except underscore
    and hyphen) with hyphens, collapses multiple hyphens, strips leading/trailing
    hyphens.

    Args:
        name: The raw name to sanitize (e.g. crew name, agent role, flow class name).

    Returns:
        A sanitized string safe for use in scope paths. Returns 'unknown' if the
        result would be empty.

    Examples:
        >>> sanitize_scope_name("Research Crew")
        'research-crew'
        >>> sanitize_scope_name("Agent #1 (Main)")
        'agent-1-main'
        >>> sanitize_scope_name("café_worker")
        'caf-_worker'
    """
    if not name:
        return "unknown"
    name = name.lower().strip()
    name = re.sub(r"[^a-z0-9_-]", "-", name)
    name = re.sub(r"-+", "-", name)
    name = name.strip("-")
    return name or "unknown"


def normalize_scope_path(path: str) -> str:
    """Normalize a scope path by removing double slashes and ensuring proper format.

    Args:
        path: The raw scope path (e.g. '/crew/MyCrewName//agent//role').

    Returns:
        A normalized path with leading slash, no trailing slash, no double slashes.
        Returns '/' for empty or root-only paths.

    Examples:
        >>> normalize_scope_path("/crew/test//agent//")
        '/crew/test/agent'
        >>> normalize_scope_path("")
        '/'
        >>> normalize_scope_path("crew/test")
        '/crew/test'
    """
    return _resolve_scope_segments(path, floor=0)


def _resolve_scope_segments(path: str, floor: int) -> str:
    """Resolve ``.``/``..`` segments, never popping below ``floor`` segments."""
    segments: list[str] = []
    for segment in path.split("/"):
        if segment in ("", "."):
            continue
        if segment == "..":
            if len(segments) > floor:
                segments.pop()
            continue
        segments.append(segment)
    return "/" + "/".join(segments)


def join_scope_paths(root: str | None, inner: str | None) -> str:
    """Join a root scope with an inner scope, handling edge cases properly.

    Args:
        root: The root scope prefix (e.g. '/crew/research-crew').
        inner: The inner scope (e.g. '/market-trends' or 'market-trends').

    Returns:
        The combined, normalized scope path.

    Examples:
        >>> join_scope_paths("/crew/test", "/market-trends")
        '/crew/test/market-trends'
        >>> join_scope_paths("/crew/test", "market-trends")
        '/crew/test/market-trends'
        >>> join_scope_paths("/crew/test", "/")
        '/crew/test'
        >>> join_scope_paths("/crew/test", None)
        '/crew/test'
        >>> join_scope_paths(None, "/market-trends")
        '/market-trends'
        >>> join_scope_paths(None, None)
        '/'
    """
    root_path = normalize_scope_path(root) if root else "/"
    if not inner:
        return root_path

    # The inner scope (which can come from LLM analysis) must stay under
    # the root: its ".." segments may not pop root segments.
    floor = 0 if root_path == "/" else root_path.count("/")
    return _resolve_scope_segments(f"{root_path}/{inner}", floor=floor)
