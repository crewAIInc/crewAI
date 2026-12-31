"""Utility functions for the unified memory system."""

from __future__ import annotations

import hashlib
import re
import unicodedata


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

    Names whose alphanumeric characters would be dropped by the ASCII
    sanitization above (e.g. CJK or accented names) get a short hash suffix
    derived from the original name, so distinct names never collapse onto
    the same scope (previously every all-non-ASCII name became 'unknown').
    Pure-ASCII names are unchanged.

    Compatibility note: this changes the scope for existing non-ASCII names
    even when they never collided (e.g. 'café_worker' moves from
    '/crew/caf-_worker' to '/crew/caf-_worker-<hash8>'). Records written
    under the old scope are not migrated automatically -- the old shared
    'unknown' scope cannot be attributed to a single crew -- so after
    upgrading, recall for such crews starts at the new scope; old records
    remain in storage under their previous scope path and can be read or
    exported by querying that explicit scope.
    """
    if not name:
        return "unknown"
    lowered = unicodedata.normalize("NFC", name).lower().strip()
    sanitized = re.sub(r"[^a-z0-9_-]", "-", lowered)
    sanitized = re.sub(r"-+", "-", sanitized).strip("-")
    if any(
        not ch.isascii() and (ch.isalnum() or unicodedata.combining(ch))
        for ch in lowered
    ):
        digest = hashlib.sha256(lowered.encode("utf-8")).hexdigest()[:8]
        return f"{sanitized or 'unknown'}-{digest}"
    return sanitized or "unknown"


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
    if not path or path == "/":
        return "/"
    path = re.sub(r"/+", "/", path)
    if not path.startswith("/"):
        path = "/" + path
    if len(path) > 1:
        path = path.rstrip("/")
    return path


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
    root = root.rstrip("/") if root else ""
    inner = inner.strip("/") if inner else ""

    if root and inner:
        result = f"{root}/{inner}"
    elif root:
        result = root
    elif inner:
        result = f"/{inner}"
    else:
        result = "/"

    return normalize_scope_path(result)
