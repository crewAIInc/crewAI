# sanitize_tool_name adapted from python-slugify by Val Neekman
# https://github.com/un33k/python-slugify
# MIT License

import functools
import hashlib
import re
from typing import Any, Final, overload
import unicodedata


_VARIABLE_PATTERN: Final[re.Pattern[str]] = re.compile(r"\{([A-Za-z_][A-Za-z0-9_\-]*)}")
_QUOTE_PATTERN: Final[re.Pattern[str]] = re.compile(r"[\'\"]+")
_CAMEL_LOWER_UPPER: Final[re.Pattern[str]] = re.compile(r"([a-z])([A-Z])")
_CAMEL_UPPER_LOWER: Final[re.Pattern[str]] = re.compile(r"([A-Z]+)([A-Z][a-z])")
_DISALLOWED_CHARS_PATTERN: Final[re.Pattern[str]] = re.compile(r"[^a-zA-Z0-9]+")
_DUPLICATE_UNDERSCORE_PATTERN: Final[re.Pattern[str]] = re.compile(r"_+")
_MAX_TOOL_NAME_LENGTH: Final[int] = 64


@functools.lru_cache(maxsize=8)
def _duplicate_separator_pattern(separator: str) -> re.Pattern[str]:
    return re.compile(f"(?:{re.escape(separator)}){{2,}}")


def sanitize_tool_name(name: str, max_length: int = _MAX_TOOL_NAME_LENGTH) -> str:
    """Sanitize tool name for LLM provider compatibility.

    Normalizes Unicode, splits camelCase, lowercases, replaces invalid characters
    with underscores, and truncates to max_length. Conforms to OpenAI/Bedrock requirements.

    Args:
        name: Original tool name.
        max_length: Maximum allowed length (default 64 per OpenAI/Bedrock limits).

    Returns:
        Sanitized tool name (lowercase, a-z0-9_ only, max 64 chars).
    """
    name = unicodedata.normalize("NFKD", name)
    name = name.encode("ascii", "ignore").decode("ascii")
    name = _CAMEL_UPPER_LOWER.sub(r"\1_\2", name)
    name = _CAMEL_LOWER_UPPER.sub(r"\1_\2", name)
    name = name.lower()
    name = _QUOTE_PATTERN.sub("", name)
    name = _DISALLOWED_CHARS_PATTERN.sub("_", name)
    name = _DUPLICATE_UNDERSCORE_PATTERN.sub("_", name)
    name = name.strip("_")

    if name[:1].isdigit():
        # Function names must start with a letter or underscore (see
        # crewai.llms.providers.utils.common.validate_function_name); the tool
        # schemas sent to every provider are built from this sanitized name.
        name = f"_{name}"

    if len(name) > max_length:
        name_hash = hashlib.sha256(name.encode()).hexdigest()[:8]
        suffix = f"_{name_hash}"
        name = name[: max_length - len(suffix)].rstrip("_") + suffix

    return name


def slugify(text: str, separator: str = "_") -> str:
    """Convert text to a URL-safe slug.

    Normalizes Unicode characters, removes special characters,
    and replaces whitespace with the separator.

    Args:
        text: The text to slugify.
        separator: The separator to use between words. Defaults to underscore.

    Returns:
        A URL-safe slug.
    """
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = text.lower()
    text = _QUOTE_PATTERN.sub("", text)
    text = _DISALLOWED_CHARS_PATTERN.sub(separator, text)
    text = _duplicate_separator_pattern(separator).sub(separator, text)
    return text.strip(separator)


def interpolate_only(
    input_string: str | None,
    inputs: dict[str, str | int | float | dict[str, Any] | list[Any]],
) -> str:
    """Interpolate placeholders (e.g., {key}) in a string while leaving JSON untouched.
    Only interpolates placeholders that follow the pattern {variable_name} where
    variable_name starts with a letter/underscore and contains only letters, numbers, and underscores.

    Args:
        input_string: The string containing template variables to interpolate.
                     Can be None or empty, in which case an empty string is returned.
        inputs: Dictionary mapping template variables to their values.
               Supported value types are strings, integers, floats, and dicts/lists
               containing only these types and other nested dicts/lists.

    Returns:
        The interpolated string with all template variables replaced with their values.
        Empty string if input_string is None or empty.

    Raises:
        ValueError: If a value contains unsupported types or a template variable is missing
    """

    def _validate_type(validate_value: Any) -> None:
        if validate_value is None:
            return
        if isinstance(validate_value, (str, int, float, bool)):
            return
        if isinstance(validate_value, (dict, list)):
            for item in (
                validate_value.values()
                if isinstance(validate_value, dict)
                else validate_value
            ):
                _validate_type(item)
            return
        raise ValueError(
            f"Unsupported type {type(validate_value).__name__} in inputs. "
            "Only str, int, float, bool, dict, and list are allowed."
        )

    for key, value in inputs.items():
        try:
            _validate_type(value)
        except ValueError as e:  # noqa: PERF203
            raise ValueError(f"Invalid value for key '{key}': {e!s}") from e

    if input_string is None or not input_string:
        return ""
    if "{" not in input_string and "}" not in input_string:
        return input_string
    if not inputs:
        raise ValueError(
            "Inputs dictionary cannot be empty when interpolating variables"
        )

    variables = _VARIABLE_PATTERN.findall(input_string)
    result = input_string

    missing_vars = [var for var in variables if var not in inputs]
    if missing_vars:
        raise KeyError(
            f"Template variable '{missing_vars[0]}' not found in inputs dictionary"
        )

    for var in variables:
        if var in inputs:
            placeholder = "{" + var + "}"
            value = str(inputs[var])
            result = result.replace(placeholder, value)

    return result


@overload
def escape_control_chars(value: str) -> str: ...


@overload
def escape_control_chars(value: Any) -> Any: ...


def escape_control_chars(value: Any) -> Any:
    """Escape terminal control characters in strings shown for human review.

    Preserves printable characters, newlines, and tabs; escapes all other
    control and non-printable characters (such as ESC, CR, C1 controls, and
    Unicode bidi overrides) using their ASCII escape representation.
    Non-string values are returned unchanged so structured renderers keep
    their normal formatting.
    """
    if not isinstance(value, str):
        return value
    return "".join(
        char if char.isprintable() or char in "\n\t" else ascii(char)[1:-1]
        for char in value
    )


def format_output_for_human_review(value: Any) -> Any:
    """Format an output value for safe terminal display during human review.

    Fails closed by converting every value into a plain display string,
    escaping terminal control characters, and wrapping the result in
    ``rich.text.Text`` so Rich renders bracketed sequences literally without
    interpreting them as markup. Never mutates the original value.
    """
    from rich.console import Console, ConsoleRenderable
    from rich.pretty import pretty_repr
    from rich.text import Text

    if isinstance(value, str):
        return Text(escape_control_chars(value))

    from crewai.lite_agent_output import LiteAgentOutput

    # Keep LiteAgentOutput on __str__ (it returns raw directly); CrewOutput and
    # TaskOutput fall through to pretty_repr so .raw is never hidden when
    # .pydantic or .json_dict is set.
    if isinstance(value, LiteAgentOutput):
        return Text(escape_control_chars(str(value)))

    if isinstance(value, ConsoleRenderable):
        import io

        buf = io.StringIO()
        isolated_console = Console(file=buf, force_terminal=False, no_color=True)
        isolated_console.print(value, end="")
        return Text(escape_control_chars(buf.getvalue()))

    return Text(escape_control_chars(pretty_repr(value)))
