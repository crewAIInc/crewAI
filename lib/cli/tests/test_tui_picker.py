import os
import sys
import types
from io import StringIO

from crewai_cli import tui_picker


def test_pick_uses_custom_labels(monkeypatch) -> None:
    selected_labels: list[str] = []
    monkeypatch.setattr(tui_picker, "_is_interactive", lambda: True)
    monkeypatch.setattr(
        tui_picker,
        "_arrow_select_one",
        lambda labels: selected_labels.extend(labels) or 1,
    )

    result = tui_picker.pick(
        "Select an organization",
        [("org-engineering", "Engineering"), ("org-research", "Research")],
        labels=["Engineering  org-engineering", "Research      org-research"],
    )

    assert selected_labels == ["Engineering  org-engineering", "Research      org-research"]
    assert result == "org-research"


def test_visible_row_range_keeps_short_lists_fully_visible(monkeypatch) -> None:
    monkeypatch.setattr(
        tui_picker.shutil,
        "get_terminal_size",
        lambda fallback: os.terminal_size((80, 24)),
    )

    assert tui_picker._visible_row_range(total=8, cursor=3) == (0, 8)


def test_visible_row_range_scrolls_long_lists_around_cursor(monkeypatch) -> None:
    monkeypatch.setattr(
        tui_picker.shutil,
        "get_terminal_size",
        lambda fallback: os.terminal_size((80, 12)),
    )

    assert tui_picker._visible_row_range(total=125, cursor=0) == (0, 7)
    assert tui_picker._visible_row_range(total=125, cursor=62) == (59, 66)
    assert tui_picker._visible_row_range(total=125, cursor=124) == (118, 125)


def test_draw_multi_renders_only_the_visible_window(monkeypatch) -> None:
    monkeypatch.setattr(
        tui_picker.shutil,
        "get_terminal_size",
        lambda fallback: os.terminal_size((80, 12)),
    )
    output = StringIO()
    monkeypatch.setattr(tui_picker.sys, "stdout", output)

    line_count = tui_picker._draw_multi(
        [f"Tool {index}" for index in range(125)],
        cursor=62,
        selected=set(),
    )

    rendered = output.getvalue()
    assert line_count == 7
    assert "showing" not in rendered
    assert "Tool 59" in rendered
    assert "Tool 65" in rendered
    assert "Tool 0" not in rendered
    assert "Tool 124" not in rendered


def test_search_redraw_shows_only_matching_rows(monkeypatch) -> None:
    output = StringIO()
    monkeypatch.setattr(tui_picker.sys, "stdout", output)

    tui_picker._draw_multi(
        ["Send an email (send-email)", "Create email draft (create_draft)"],
        cursor=1,
        selected=set(),
        row_indices=[1],
        query="draft",
        searchable=True,
        clear=True,
        previous_line_count=6,
    )

    rendered = output.getvalue()
    assert "Create email draft" in rendered
    assert "1 match" in rendered
    assert "Send an email" not in rendered
    assert rendered.count("\033[2K") >= 6


def test_searchable_draw_shows_the_query_and_an_empty_match(monkeypatch) -> None:
    output = StringIO()
    monkeypatch.setattr(tui_picker.sys, "stdout", output)

    tui_picker._draw_multi(
        ["Send an email (send-email)"],
        cursor=0,
        selected={0},
        row_indices=[],
        query="missing",
        searchable=True,
    )

    rendered = output.getvalue()
    assert "SEARCH ACTIONS" in rendered
    assert "missing" in rendered
    assert "Esc to clear" in rendered
    assert "No matching actions. Press Esc to clear." in rendered
    assert "0 matches" in rendered
    assert "Send an email" not in rendered


def test_searchable_draw_shows_a_prominent_empty_search_prompt(monkeypatch) -> None:
    output = StringIO()
    monkeypatch.setattr(tui_picker.sys, "stdout", output)

    tui_picker._draw_multi(
        ["Send an email (send-email)"],
        cursor=0,
        selected=set(),
        searchable=True,
    )

    rendered = output.getvalue()
    assert "SEARCH ACTIONS" in rendered
    assert "type to filter" in rendered
    assert "Esc to clear" not in rendered
    assert "╭─" in rendered
    assert "╰" in rendered


def test_searchable_draw_accepts_a_contextual_search_title(monkeypatch) -> None:
    output = StringIO()
    monkeypatch.setattr(tui_picker.sys, "stdout", output)

    tui_picker._draw_multi(
        ["Gmail Integration"],
        cursor=0,
        selected=set(),
        searchable=True,
        search_title="SEARCH APPLICATIONS",
    )

    rendered = output.getvalue()
    assert "SEARCH APPLICATIONS" in rendered
    assert "SEARCH ACTIONS" not in rendered


def test_numbered_search_keeps_original_indexes(monkeypatch) -> None:
    prompts = iter(["draft", "1"])
    monkeypatch.setattr(
        tui_picker.click, "prompt", lambda *_args, **_kwargs: next(prompts)
    )

    selected, action = tui_picker._numbered_select_multi(
        [
            "Send an email (send-email)",
            "Create email draft (create_draft)",
            "Search emails (search-emails)",
        ],
        preselected={0},
        searchable=True,
    )

    assert selected == [0, 1]
    assert action is None


def test_searchable_picker_keeps_preselected_rows_while_filtering(monkeypatch) -> None:
    keys = iter(["d", "r", "a", "f", "t", "space", "enter"])
    monkeypatch.setattr(tui_picker, "_read_key", lambda: next(keys))
    monkeypatch.setattr(tui_picker, "_clear_lines", lambda *_args, **_kwargs: None)
    labels = [
        "Send an email (send-email)",
        "Create email draft (create_draft)",
        "Search emails (search-emails)",
    ]

    assert tui_picker._arrow_select_multi(
        labels, preselected={0}, searchable=True
    ) == ([0, 1], None)


def test_searchable_picker_clears_the_query_on_escape(monkeypatch) -> None:
    keys = iter(["f", "esc", "up", "space", "enter"])
    monkeypatch.setattr(tui_picker, "_read_key", lambda: next(keys))
    monkeypatch.setattr(tui_picker, "_clear_lines", lambda *_args, **_kwargs: None)

    assert tui_picker._arrow_select_multi(
        ["Send an email (send-email)", "Create email draft (create_draft)"],
        searchable=True,
    ) == ([0], None)


def test_matching_label_indices_keeps_original_positions() -> None:
    labels = [
        "Send an email (send-email)",
        "Create email draft (create_draft)",
        "Search emails (search-emails)",
    ]

    assert tui_picker.matching_label_indices(labels, "") == [0, 1, 2]
    assert tui_picker.matching_label_indices(labels, "EMAIL") == [0, 1, 2]
    assert tui_picker.matching_label_indices(labels, "draft") == [1]
    assert tui_picker.matching_label_indices(labels, "search-emails") == [2]
    assert tui_picker.matching_label_indices(labels, "missing") == []


def test_search_reveals_collapsed_labels() -> None:
    labels = ["Google Workspace", "Gmail Integration", "GitHub Integration"]

    assert tui_picker._visible_label_indices(
        labels, "", set(), searchable=True, collapsed_indices={1, 2}
    ) == [0]
    assert tui_picker._visible_label_indices(
        labels, "github", set(), searchable=True, collapsed_indices={1, 2}
    ) == [2]


def test_searchable_picker_selects_a_collapsed_match(monkeypatch) -> None:
    keys = iter(["g", "i", "t", "h", "u", "b", "space", "enter"])
    monkeypatch.setattr(tui_picker, "_read_key", lambda: next(keys))
    monkeypatch.setattr(tui_picker, "_clear_lines", lambda *_args, **_kwargs: None)

    assert tui_picker._arrow_select_multi(
        ["Google Workspace", "Gmail Integration", "GitHub Integration"],
        searchable=True,
        collapsed_indices={1, 2},
    ) == ([2], None)


def _type_on_windows(monkeypatch, *keys: str) -> None:
    """Feed raw keys through the Windows branch of ``_read_key``."""
    pending = iter(keys)
    monkeypatch.setattr(tui_picker.sys, "platform", "win32")
    monkeypatch.setitem(
        sys.modules, "msvcrt", types.SimpleNamespace(getwch=lambda: next(pending))
    )
    monkeypatch.setattr(tui_picker.sys, "stdout", StringIO())


def test_escape_cancels_the_picker_on_windows(monkeypatch) -> None:
    _type_on_windows(monkeypatch, "\x1b", "\r")

    assert tui_picker._arrow_select_one(["crew", "flow"]) == -1


def test_escape_clears_the_search_on_windows(monkeypatch) -> None:
    _type_on_windows(monkeypatch, "z", "z", "\x1b", " ", "\r")

    assert tui_picker._arrow_select_multi(["alpha", "beta"], searchable=True) == (
        [0],
        None,
    )


def _type_on_posix(monkeypatch, *keys: str) -> None:
    """Feed raw keys through the POSIX branch of ``_read_key``."""
    pending = bytearray("".join(keys).encode())
    monkeypatch.setattr(tui_picker, "_PENDING_INPUT", bytearray())
    monkeypatch.setattr(tui_picker.sys, "platform", "linux")
    monkeypatch.setattr(
        tui_picker.sys,
        "stdin",
        types.SimpleNamespace(fileno=lambda: 0),
    )
    monkeypatch.setattr(tui_picker.sys, "stdout", StringIO())
    monkeypatch.setitem(
        sys.modules,
        "termios",
        types.SimpleNamespace(
            tcgetattr=lambda fd: [],
            tcsetattr=lambda fd, when, attrs: None,
            TCSADRAIN=0,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "tty",
        types.SimpleNamespace(setcbreak=lambda fd: None),
    )

    def fake_select(rlist, wlist, xlist, timeout=None):
        return ([rlist[0]], [], []) if pending else ([], [], [])

    def fake_read(fd, size):
        if not pending:
            return b""
        data = bytes(pending[:size])
        del pending[:size]
        return data

    monkeypatch.setattr(tui_picker.select, "select", fake_select)
    monkeypatch.setattr(tui_picker.os, "read", fake_read)


def test_escape_cancels_the_picker_immediately_on_posix(monkeypatch) -> None:
    _type_on_posix(monkeypatch, "\x1b", "\r")

    assert tui_picker._arrow_select_one(["crew", "flow"]) == -1
    assert tui_picker._read_key() == "enter"


def test_escape_clears_search_without_swallowing_next_keys_on_posix(monkeypatch) -> None:
    _type_on_posix(monkeypatch, "zz", "\x1b", "be", " ", "\r")

    assert tui_picker._arrow_select_multi(["alpha", "beta"], searchable=True) == (
        [1],
        None,
    )


def test_arrow_keys_move_cursor_on_posix(monkeypatch) -> None:
    _type_on_posix(monkeypatch, "\x1b[B", "\r")

    assert tui_picker._arrow_select_one(["crew", "flow"]) == 1


def test_posix_read_key_decodes_non_ascii_input(monkeypatch) -> None:
    _type_on_posix(monkeypatch, "é")

    assert tui_picker._read_key() == "é"
