"""Keep the credentials of tools and MCP servers out of checkpoint files.

A checkpoint is a plain file, so a credential is saved as a reference to the
environment variable that holds it, such as ``${env:EXA_API_KEY}``, and read
from there again on restore. One that no variable holds is left out.

An edited checkpoint could name any variable and send it anywhere, so references
are read only when ``CREWAI_DESERIALIZE_CALLBACKS`` says the file is trusted.
"""

from __future__ import annotations

import os
import re
from typing import Any

from crewai.types.callback import _trusted_deserialize


_REFERENCE = re.compile(r"(?P<literal>\$)?\$\{env:(?P<name>\w*)\}")
# How to get back what a restore could not.
RESTORE_HINT = (
    "Set it again, or keep it in an environment variable and, if you trust the "
    "checkpoint, set CREWAI_DESERIALIZE_CALLBACKS=1 to read it from there"
)
# Names no variable: the credential was left out.
_LEFT_OUT = "${env:}"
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
    r"key|token|secret|auth|pass|pwd|cookie|credential|session|sig", re.IGNORECASE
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
_URL_PARAMETER = re.compile(
    r"(?P<before>[?&][\w.-]*(?:key|token|secret|password|sig|signature|auth)=)"
    r"(?P<value>[^&#\s]+)",
    re.IGNORECASE,
)
# What can precede a credential: "Bearer x" or "Authorization: Bearer x".
_PREFIX = re.compile(
    r"([\w-]+:\s*)?((bearer|basic|token|apikey)(\s+|$))?", re.IGNORECASE
)


def _reference(value: str) -> str:
    if len(value) >= _MIN_LENGTH:
        for name, held in sorted(os.environ.items()):
            if held == value and re.fullmatch(r"\w+", name):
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


def _save_text(original: str) -> str:
    if original == _MASKED:
        return _LEFT_OUT
    # Text that already looks like a reference comes back as it was.
    text = original.replace("${env:", "$${env:")
    saved = _URL_PARAMETER.sub(
        lambda match: match["before"] + _reference(match["value"]),
        _URL_LOGIN.sub(_save_login, text),
    )
    if saved == text:
        return text
    whole = _reference(original)
    return saved if whole == _LEFT_OUT else whole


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


def save_credentials(value: Any, *, credential: bool = False) -> Any:
    """Return JSON data with each credential in it replaced by a reference.

    Args:
        value: The settings to save, as JSON data.
        credential: Whether every string in ``value`` is a credential.

    Returns:
        The data to write to the checkpoint.
    """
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
        if name == "properties" and isinstance(item, dict) and not credential:
            # A JSON schema describes arguments that can be named like a
            # credential, so its properties are kept as they are. Only that
            # mapping is exempt: a credential next to it is still one, and
            # inside a credential group a properties mapping is data, not a
            # schema.
            saved[name] = item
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
            item, credential=in_group or bool(named.search(name))
        )
    return saved


def restore_credentials(value: Any, missing: list[str], name: str = "") -> Any:
    """Return saved data with each reference replaced by its variable's value.

    Args:
        value: Data written by :func:`save_credentials`.
        missing: Receives the name of each setting whose credential was left
            out, whose variable is not set or may not be read.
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
        found = os.environ.get(match["name"]) if _trusted_deserialize() else None
        unset = unset or found is None
        return found or ""

    text = _REFERENCE.sub(read, value)
    if not unset:
        return text
    missing.append(name)
    return None if _PREFIX.fullmatch(text) else text
