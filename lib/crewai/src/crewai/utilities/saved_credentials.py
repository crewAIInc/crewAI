"""Keep the credentials of tools and MCP servers out of checkpoint files.

A checkpoint is a plain file, so a credential is saved as a reference to the
environment variable that holds it, such as ``${env:EXA_API_KEY}``, and read
from there again on restore. A checkpoint is read back to resume a run, so one that
no variable holds stays in it. Anywhere else such a credential is left out.

Data that describes a run, such as a trace, keeps its shape:
:func:`hide_credentials` replaces only the credentials in it.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
import os
import re
from typing import Any


_REFERENCE = re.compile(r"(?P<literal>\$)?\$\{env:(?P<name>\w*)\}")
# How to get back what a restore could not.
RESTORE_HINT = (
    "Set it again, or keep it in an environment variable, where a restore reads it"
)
# Names no variable: the credential was left out.
_LEFT_OUT = "${env:}"
# Where one was left out, but not text that only looked like it before it was saved.
_LEFT_OUT_SAVED = re.compile(r"(?<!\$)\$\{env:\}")
# How Pydantic writes a SecretStr.
_MASKED = "**********"
# A shorter value can equal an unrelated variable by chance, and is no key.
_MIN_LENGTH = 8

_CREDENTIAL_NAME = re.compile(
    r"((api|access|account|auth|private|secret|signing|subscription)[_-]?keys?"
    r"|tokens?|secrets?|password|passwd|passphrase|(^|_)(pass|pwd)|credentials?|authorization"
    r"|cookies?|headers?|(^|[_-])envs?|dsn|connection[_-]?string)$",
    re.IGNORECASE,
)
# Values under these are credentials whatever their name, such as a header a server
# invented, unless the header is a well-known plain one, or the value is short and
# the name says nothing about a key.
_CREDENTIAL_GROUP = re.compile(
    r"(headers|cookies|credentials|(^|_)envs?)$", re.IGNORECASE
)
# Marks a value under these as a credential however short it is.
_KEY_LIKE = re.compile(
    r"key|token|secret|auth|pass|pwd|cookie|credential|session|sig|dsn"
    r"|connection[_-]?string",
    re.IGNORECASE,
)
_PLAIN_HEADER = re.compile(
    r"(accept(-.*)?|user-agent|content-type|cache-control|connection|dnt|origin"
    r"|referer|sec-.*|upgrade-insecure-requests)$",
    re.IGNORECASE,
)
# A database password can hold a raw "?" or "#". In a web URL they end the host.
_URL_LOGIN = re.compile(
    r"(?<![\w+.-])(?P<scheme>(?P<web>([\w.-]+\+)?https?)|(?!([\w.-]+\+)?https?:)[a-z][\w+.-]*)"
    r"://(?P<login>(?(web)[^/\s?#]|[^/\s])+)@",
    re.IGNORECASE,
)
# Query parameters, and fragment parameters such as an OAuth callback's
# "#access_token=...", whose first parameter is preceded by "#" rather than
# "?" or "&".
_URL_PARAMETER = re.compile(
    r"(?P<before>[?&#][\w.-]*(?:key|token|secret|password|sig|signature|auth)=)"
    r"(?P<value>[^&#\s]+)",
    re.IGNORECASE,
)
# Where a JSON schema names its own arguments and models.
_SCHEMA_NAMES = frozenset({"properties", "$defs", "definitions"})
# What can precede a credential: "Bearer x" or "Authorization: Bearer x".
_PREFIX = re.compile(
    r"([\w-]+:\s*)?((bearer|basic|token|apikey)(\s+|$))?", re.IGNORECASE
)


# Whether a checkpoint is being written.
_CHECKPOINT: ContextVar[bool] = ContextVar("_CHECKPOINT", default=False)


@contextmanager
def checkpoint_credentials() -> Iterator[None]:
    """Save credentials as a checkpoint holds them, for as long as the block runs."""
    token = _CHECKPOINT.set(True)
    try:
        yield
    finally:
        _CHECKPOINT.reset(token)


def in_checkpoint() -> bool:
    """Return whether a checkpoint is being written."""
    return _CHECKPOINT.get()


# The variables of one save_credentials call, which can look up hundreds of values.
_VARIABLES: ContextVar[dict[str, str] | None] = ContextVar("_VARIABLES", default=None)


def _variables() -> dict[str, str]:
    """Return the name of the variable that holds each value, the first if several do."""
    return {
        held: name
        for name, held in sorted(os.environ.items(), reverse=True)
        if re.fullmatch(r"\w+", name)
    }


def _reference(value: str) -> str:
    if len(value) >= _MIN_LENGTH:
        name = (_VARIABLES.get() or _variables()).get(value)
        if name:
            return f"${{env:{name}}}"
    return _LEFT_OUT


def _save_credential(text: str) -> str:
    if not text:
        return text
    whole = _reference(text)
    if whole != _LEFT_OUT:
        return whole
    match = _PREFIX.match(text)
    prefix = match[0] if match else ""
    reference = _reference(text[len(prefix) :])
    return _LEFT_OUT if reference == _LEFT_OUT else prefix + reference


def _save_login(match: re.Match[str]) -> str:
    """Save the ``user:password`` of a URL.

    A web URL can carry a token as the user, so the user is kept only next to a
    password that a variable holds.
    """
    scheme, login = match["scheme"], match["login"]
    web = match["web"]
    user, colon, password = login.partition(":")
    if not password and not web:
        return match[0]
    saved_user = _reference(user)
    saved_password = _reference(password) if password else ""
    known_password = saved_password not in ("", _LEFT_OUT)
    if saved_user == _LEFT_OUT and (known_password or not web):
        saved_user = user
    return f"{scheme}://{saved_user}{colon}{saved_password}@"


def _save_text(original: str, *, whole: bool = True) -> str:
    """Save the credentials inside text, or all of it if a variable holds ``whole``."""
    if original == _MASKED:
        return _LEFT_OUT
    # Text that already looks like a reference comes back as it was.
    text = original.replace("${env:", "$${env:")
    saved = _URL_PARAMETER.sub(
        lambda match: match["before"] + _reference(match["value"]),
        _URL_LOGIN.sub(_save_login, text),
    )
    if saved == text or not whole:
        return saved
    held = _reference(original)
    return saved if held == _LEFT_OUT else held


def _save_list(items: list[Any]) -> list[Any]:
    """Save a list, reading ``--token x`` and ``TOKEN=x`` as named values."""
    saved: list[Any] = []
    flag = ""
    for item in items:
        if not isinstance(item, str):
            saved.append(save_credentials(item))
            flag = ""
            continue
        name, equals, value = item.partition("=")
        if flag and _CREDENTIAL_NAME.search(flag):
            saved.append(_save_credential(item))
        elif equals and _CREDENTIAL_NAME.search(name) and "://" not in name:
            saved.append(f"{name}={_save_credential(value)}")
        else:
            saved.append(_save_text(item))
        flag = item if item.startswith("-") and not equals else ""
    return saved


# A reference, but not text that only looked like one before it was saved.
_SAVED_REFERENCE = re.compile(r"(?<!\$)\$\{env:\w*\}")


def _replaced(original: str, saved: str) -> list[str] | None:
    """Return the part of ``original`` behind each reference in ``saved``.

    None if the parts cannot be told apart.
    """
    kept = [part.replace("$${env:", "${env:") for part in _SAVED_REFERENCE.split(saved)]
    match = re.fullmatch("(.+?)".join(map(re.escape, kept)), original, re.DOTALL)
    return list(match.groups()) if match else None


def _literal(text: str) -> str:
    """Return text that looks like a reference so that it comes back as it was."""
    return _REFERENCE.sub(lambda match: "$" + match[0], text)


def _kept(original: Any, saved: Any) -> Any:
    """Return ``saved`` with each credential that was left out of it as it was."""
    if isinstance(original, dict) and isinstance(saved, dict):
        return {name: _kept(original.get(name), item) for name, item in saved.items()}
    if isinstance(original, list) and isinstance(saved, list):
        return [_kept(old, new) for old, new in zip(original, saved, strict=True)]
    if (
        isinstance(original, str)
        and isinstance(saved, str)
        and original != _MASKED
        and _LEFT_OUT_SAVED.search(saved)
    ):
        parts = _replaced(original, saved)
        if parts is None:
            return _literal(original)
        # One that a variable holds stays a reference next to one that none holds.
        behind = iter(parts)

        def keep(match: re.Match[str]) -> str:
            part = next(behind)
            return _literal(part) if match[0] == _LEFT_OUT else match[0]

        return _SAVED_REFERENCE.sub(keep, saved)
    return saved


def save_credentials(
    value: Any, *, credential: bool = False, arguments: bool = False
) -> Any:
    """Return JSON data with each credential in it replaced by a reference.

    Args:
        value: The settings to save, as JSON data.
        credential: Whether every string in ``value`` is a credential.
        arguments: Whether the names in ``value`` are those of a JSON schema's
            arguments, which say nothing about a credential.

    Returns:
        The data to write. In a checkpoint, a credential that no variable holds
        is still in it. Anywhere else it is left out.
    """
    if _VARIABLES.get() is None:
        token = _VARIABLES.set(_variables())
        try:
            saved = save_credentials(value, credential=credential)
        finally:
            _VARIABLES.reset(token)
        return _kept(value, saved) if _CHECKPOINT.get() else saved
    if isinstance(value, str):
        return _save_credential(value) if credential else _save_text(value)
    if isinstance(value, list):
        if credential:
            return [save_credentials(item, credential=True) for item in value]
        return _save_list(value)
    if not isinstance(value, dict):
        return value
    saved = {}
    for name, item in value.items():
        if arguments and isinstance(item, dict):
            saved[name] = save_credentials(item)
            continue
        named = _CREDENTIAL_GROUP if isinstance(item, dict) else _CREDENTIAL_NAME
        in_group = (
            credential
            and not _PLAIN_HEADER.match(name)
            and not (
                isinstance(item, str)
                and len(item) < _MIN_LENGTH
                and not _KEY_LIKE.search(name)
            )
        )
        saved[name] = save_credentials(
            item,
            credential=in_group or bool(named.search(name)),
            arguments=name in _SCHEMA_NAMES,
        )
    return saved


def restore_credentials(value: Any, missing: list[str], name: str = "") -> Any:
    """Return saved data with each reference replaced by its variable's value.

    Args:
        value: Data written by :func:`save_credentials`.
        missing: Receives the name of each setting whose credential was left
            out or whose variable is not set.
        name: The setting ``value`` belongs to.

    Returns:
        The restored data. A setting that was only a missing credential is
        removed, so its default applies.
    """
    if isinstance(value, list):
        restored = [restore_credentials(item, missing, name) for item in value]
        return [
            "" if new is None and old is not None else new
            for new, old in zip(restored, value, strict=True)
        ]
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            new = restore_credentials(item, missing, f"{name}.{key}" if name else key)
            if new is not None or item is None:
                result[key] = new
        return result
    if not isinstance(value, str) or not _REFERENCE.search(value):
        return value
    unset = False

    def read(match: re.Match[str]) -> str:
        nonlocal unset
        if match["literal"]:
            return match[0][1:]
        found = os.environ.get(match["name"])
        unset = unset or found is None
        return found or ""

    text = _REFERENCE.sub(read, value)
    if not unset:
        return text
    missing.append(name)
    return None if _PREFIX.fullmatch(text) else text


def hide_credentials(data: Any, settings: Any) -> Any:
    """Return ``data`` with the credentials of ``settings`` replaced, and nothing else.

    ``data`` describes what has ``settings`` and can have any shape, as a trace has.
    A credential is replaced under the name it has in ``settings``. One long enough
    not to be part of another word is replaced wherever else it is written, such as
    in the ``repr`` of a tool, and a shorter one where it is written after its name.
    So is a value that only its place makes a credential, such as ``REGION`` in the
    ``env`` of a server, which can be an ordinary word.

    Args:
        data: JSON data.
        settings: JSON data, as for :func:`save_credentials`.

    Returns:
        A copy of ``data`` of the same shape.
    """
    named: dict[tuple[str | None, str], str] = {}
    written: dict[str, str] = {}

    def anywhere_as(text: str, saved: str) -> None:
        if len(text) >= _MIN_LENGTH:
            written[text] = saved
            # As ``repr`` writes it, in an object too deep to be listed.
            written[repr(text)[1:-1]] = saved

    def collect(
        original: Any, saved: Any, name: str | None = None, grouped: bool = False
    ) -> None:
        if isinstance(original, dict) and isinstance(saved, dict):
            grouped = grouped or bool(name and _CREDENTIAL_GROUP.search(name))
            for key, item in original.items():
                collect(item, saved.get(key), key, grouped)
        elif isinstance(original, list) and isinstance(saved, list):
            flag = None
            for item, saved_item in zip(original, saved, strict=False):
                collect(item, saved_item, name, grouped)
                if flag:
                    # After ``--token``, which names it where the list is written out.
                    collect(item, saved_item, flag, grouped)
                flag = item if isinstance(item, str) and item.startswith("-") else None
        elif isinstance(original, str) and isinstance(saved, str) and original != saved:
            named[name, original] = saved
            # A variable can hold all of a URL, whose login is a credential too.
            shapes = {_save_text(original, whole=False)}
            scheme = _PREFIX.match(original)
            # One by its place only, with no name or ``Bearer`` that says so.
            by_place = (
                grouped
                and not _KEY_LIKE.search(name or "")
                and not (scheme and scheme[2])
            )
            if not by_place:
                shapes.add(saved)
                if _SAVED_REFERENCE.search(saved):
                    anywhere_as(original, saved)
            for shape in shapes:
                references = _SAVED_REFERENCE.findall(shape)
                if not references:
                    continue
                # Parts that cannot be told apart are one credential.
                for part, reference in zip(
                    _replaced(original, shape) or [original], references, strict=False
                ):
                    prefix = _PREFIX.match(part)
                    for text in (part, part[len(prefix[0]) if prefix else 0 :]):
                        anywhere_as(text, reference)

    # One look at the variables, for every credential in the settings.
    token = _VARIABLES.set(_variables())
    try:
        collect(settings, save_credentials(settings))
    finally:
        _VARIABLES.reset(token)
    if not named:
        return data
    # Longest first, so that a credential inside another does not split it.
    anywhere = re.compile(
        "|".join(re.escape(text) for text in sorted(written, key=len, reverse=True))
    )
    # Any other one, as ``name='value'``, ``'name': 'value'`` or ``'--name', 'value'``.
    after_name = [
        (
            text,
            re.compile(
                rf"""((?<!\w){re.escape(name)}['"]?(?:\s*[:=,]\s*|\s+)['"]?)"""
                rf"{re.escape(text)}(?!\w)"
            ),
            r"\g<1>" + saved.replace("\\", r"\\"),
        )
        for (name, text), saved in named.items()
        if name and text not in written
    ]

    def hide(value: Any, name: str | None = None) -> Any:
        if isinstance(value, str):
            if (name, value) in named:
                return named[name, value]
            if written:
                value = anywhere.sub(lambda match: written[match[0]], value)
            for text, pattern, replacement in after_name:
                if text in value:
                    value = pattern.sub(replacement, value)
            return value
        if isinstance(value, list):
            return [hide(item, name) for item in value]
        if isinstance(value, dict):
            return {key: hide(item, key) for key, item in value.items()}
        return value

    return hide(data)
