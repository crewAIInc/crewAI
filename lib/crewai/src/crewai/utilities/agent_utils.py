from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterator, Sequence
import concurrent.futures
import contextlib
import contextvars
from dataclasses import dataclass, field
from datetime import datetime
import importlib.util
import inspect
import json
import logging
import os
import re
import sys
import threading
from typing import TYPE_CHECKING, Any, Final, get_args, get_origin
from uuid import uuid4
import warnings

from crewai_core.printer import ColoredText, Printer
from crewai_core.settings import Settings
from pydantic import BaseModel
from rich.console import Console
from rich.panel import Panel

from crewai.agents.constants import FINAL_ANSWER_AND_PARSABLE_ACTION_ERROR_MESSAGE
from crewai.agents.parser import (
    AgentAction,
    AgentFinish,
    OutputParserError,
    parse,
)
from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.llm_events import (
    ContextWindowSummarizationCompletedEvent,
    ContextWindowSummarizationFailedEvent,
    ContextWindowSummarizationStartedEvent,
)
from crewai.hooks.dispatch import HookAborted
from crewai.llms.base_llm import (
    BaseLLM,
    EmptyLLMResponseError,
    LLMCallBlockedError,
    call_stop_override,
)
from crewai.telemetry.telemetry import Telemetry
from crewai.tools import BaseTool as CrewAITool
from crewai.tools.base_tool import BaseTool, never_cached
from crewai.tools.structured_tool import (
    CrewStructuredTool,
    strip_composite_description_prefix,
)
from crewai.tools.tool_failure import (
    ToolFailure,
    ToolFailureReason,
    detect_tool_failure,
    failure_from_exception,
    handle_tool_failure,
    reportable_failure,
)
from crewai.tools.tool_types import ToolResult
from crewai.utilities.errors import AgentRepositoryError
from crewai.utilities.exceptions.context_window_exceeding_exception import (
    LLMContextLengthExceededError,
)
from crewai.utilities.i18n import I18N_DEFAULT
from crewai.utilities.message_utils import (
    format_message_for_llm,
    message_content_text as message_content_text,
)
from crewai.utilities.pydantic_schema_utils import generate_model_description
from crewai.utilities.string_utils import sanitize_tool_name
from crewai.utilities.token_counter_callback import TokenCalcHandler
from crewai.utilities.types import LLMMessage


try:
    from pydantic import ImportString as _ImportString
except ImportError:  # pragma: no cover - crewai requires pydantic v2
    _ImportString = None  # type: ignore[misc]

try:
    from pydantic import BeforeValidator as _BeforeValidator
except ImportError:  # pragma: no cover - crewai requires pydantic v2
    _BeforeValidator = None  # type: ignore[assignment, misc]

try:
    from crewai.types.callback import string_to_callable as _string_to_callable
except ImportError:  # pragma: no cover - defensive; base_tool imports it too
    _string_to_callable = None  # type: ignore[assignment]


_ALLOWED_TOOL_MODULES: frozenset[str] = frozenset(
    {
        "crewai.tools",
        "crewai_tools",
        "crewai.tools.base_tool",
        "crewai.tools.structured_tool",
        "crewai.tools.tool_usage",
    }
)


def _is_within_directory(path: str, directory: str) -> bool:
    """True when ``path`` is ``directory`` itself or sits inside it.

    Compares real paths, so symlinks cannot smuggle a path outside the
    directory past the check.
    """
    real_path = os.path.realpath(path)
    real_directory = os.path.realpath(directory)
    return real_path == real_directory or real_path.startswith(real_directory + os.sep)


def _is_within_working_directory(path: str) -> bool:
    """True when ``path`` sits inside the current working directory tree.

    The tree includes ``<cwd>/src``: crew chat and ``get_crews``/
    ``get_flows`` put it first on ``sys.path``, so a distribution whose
    files live anywhere under the project directory must never be pinned.
    """
    return _is_within_directory(path, os.path.realpath(os.getcwd()))


def _direct_url_source_root(dist: Distribution) -> str | None:
    """Return the file:// source root from a distribution's direct_url.json.

    Editable installs record their source tree there. Read it with
    ``read_text``: ``locate_file`` resolves installed files relative to
    the install root, so for direct_url.json it points at
    ``<site-packages>/direct_url.json`` instead of the file inside the
    dist-info directory, and the editable branch silently never fires.
    """
    try:
        text = dist.read_text("direct_url.json")
    except Exception:
        return None
    if not text:
        return None
    try:
        url = json.loads(text).get("url", "")
    except Exception:
        return None
    if isinstance(url, str) and url.startswith("file://"):
        return url[len("file://") :]
    return None


def _distribution_is_under_working_directory(dist: Distribution) -> bool:
    """True when the ``crewai_tools`` package a distribution resolves to
    lives inside the working directory tree.

    Checks the ``crewai_tools/__init__.py`` the distribution metadata
    locates, and the ``direct_url.json`` file:// source root for editable
    installs. Either signal inside the working directory means the
    distribution is a workspace tree, not an install. This is applied to
    distributions found through ``sys.path`` entries that are not the
    interpreter's own site directories: a distribution whose dist-info
    sits in a site directory is an install even when the environment
    itself lives under the working directory (for example a ``.venv``
    inside the project checkout). A distribution that cannot be located
    either way is not treated as under the working directory here; the
    pin step fails closed on its own when its files do not exist.
    """
    try:
        init_path = str(dist.locate_file("crewai_tools/__init__.py"))
    except Exception:
        init_path = None
    if init_path is not None and _is_within_working_directory(init_path):
        return True
    source_root = _direct_url_source_root(dist)
    if source_root is not None and _is_within_working_directory(source_root):
        return True
    return False


def _crewai_tools_distribution() -> Distribution | None:
    """Find the ``crewai-tools`` distribution the interpreter would load.

    Resolution follows ``sys.path`` order, like import does, with two
    exclusions. First, entries inside the working directory tree are
    skipped (crew chat and ``get_crews``/``get_flows`` put ``<cwd>/src``
    first, so a workspace ``*.dist-info`` planted under ``<cwd>`` or
    ``<cwd>/src`` must never be pinned), as is a distribution found
    through any other entry whose files or editable ``direct_url.json``
    source live inside that tree. The interpreter's own site directories
    are exempt from the exclusion: a distribution whose dist-info sits
    there is an install even when the environment itself lives under the
    working directory (for example a ``.venv`` inside the project
    checkout).

    Second, the user site is not trusted on its own. It counts as a site
    directory only when ``site.ENABLE_USER_SITE`` is true and it is
    already on ``sys.path``; in a venv, under ``PYTHONNOUSERSITE``, or
    under ``python -s`` the interpreter would not import a user-site
    ``crewai-tools``, so pinning one would exec a tree outside the
    environment's isolation boundary, editable ``direct_url.json``
    redirects included. When user site is enabled and on ``sys.path`` it
    takes its ``sys.path`` position, so it neither hides nor outranks an
    install import would load from an earlier entry (for example
    ``PYTHONPATH``).

    Callers may also restrict ``sys.path`` so the site directories are
    absent from it. Those directories (``site.getsitepackages()`` and
    sysconfig purelib/platlib, plus the user site only under the rule
    above) are therefore scanned after the ``sys.path`` walk, so a
    restricted path still pins the real install and never a planted one.
    """
    try:
        from importlib.metadata import distributions
    except ImportError:  # pragma: no cover - Python 3.8 fallback
        return None

    def _real(path: str) -> str:
        return os.path.normcase(os.path.realpath(path))

    sys_path_entries = [entry for entry in sys.path if isinstance(entry, str)]
    sys_path_real = {_real(entry) for entry in sys_path_entries if entry}

    site_paths: list[str] = []
    with contextlib.suppress(Exception):
        import site

        site_paths.extend(site.getsitepackages())
        user_site = site.getusersitepackages()
        if user_site and site.ENABLE_USER_SITE and _real(user_site) in sys_path_real:
            site_paths.append(user_site)
    with contextlib.suppress(Exception):
        import sysconfig

        for key in ("purelib", "platlib"):
            path = sysconfig.get_path(key)
            if path:
                site_paths.append(path)
    trusted_site_paths = {_real(path) for path in site_paths if path}

    def _find(path: str, trusted: bool) -> Distribution | None:
        try:
            candidates = list(distributions(path=[path]))
        except Exception:
            return None
        for dist in candidates:
            with contextlib.suppress(Exception):
                name = dist.metadata["Name"]
                if not name or name.replace("-", "_").lower() != "crewai_tools":
                    continue
                if not trusted and _distribution_is_under_working_directory(dist):
                    continue
                return dist
        return None

    working_directory = os.path.realpath(os.getcwd())
    searched: set[str] = set()
    for entry in sys_path_entries:
        if not entry:
            continue
        real_entry = _real(entry)
        if real_entry in searched:
            continue
        searched.add(real_entry)
        trusted = real_entry in trusted_site_paths
        if not trusted and _is_within_directory(entry, working_directory):
            continue
        dist = _find(entry, trusted)
        if dist is not None:
            return dist
    for path in site_paths:
        if not path or _real(path) in searched:
            continue
        searched.add(_real(path))
        dist = _find(path, trusted=True)
        if dist is not None:
            return dist
    try:
        from importlib.metadata import distribution

        fallback = distribution("crewai-tools")
    except Exception:
        return None
    if _distribution_is_under_working_directory(fallback):
        return None
    return fallback


def _pinned_crewai_tools_dir() -> str | None:
    """Return the real directory of the installed ``crewai_tools`` package.

    The directory is pinned from the installed distribution's own metadata,
    resolved the way the interpreter would load it (see
    ``_crewai_tools_distribution``) and never from ``find_spec``: a
    ``crewai_tools`` tree planted under the project working directory sorts
    earlier on ``sys.path`` and would otherwise be mistaken for the
    install, and ``find_spec`` would execute the planted parent package
    before any origin could be checked. ``importlib.metadata`` locates the
    package for regular installs; ``direct_url.json`` covers editable
    installs, whose files live outside site-packages. The distribution
    search already excludes working-directory distributions and a user
    site the interpreter would not import from, so neither can pin a
    workspace or user-site tree here.
    As a last resort, an already-imported
    ``crewai_tools`` counts only when its origin sits outside the working
    directory tree, and a ``sys.path`` entry counts only when it is outside
    that tree and holds the package on disk. Returns ``None`` when no
    install can be pinned, which fails the allowlist closed.
    """
    dist = _crewai_tools_distribution()
    if dist is not None:
        try:
            # locate_file returns SimplePath, not a concrete path type.
            init_path = str(dist.locate_file("crewai_tools/__init__.py"))
        except Exception:
            init_path = None
        if init_path is not None and os.path.isfile(init_path):
            return os.path.dirname(os.path.realpath(init_path))
        # Editable install: direct_url.json points at the source tree.
        source_root = _direct_url_source_root(dist)
        if source_root is not None:
            for candidate in (
                os.path.join(source_root, "crewai_tools", "__init__.py"),
                os.path.join(source_root, "src", "crewai_tools", "__init__.py"),
            ):
                if os.path.isfile(candidate):
                    return os.path.dirname(os.path.realpath(candidate))
    working_directory = os.path.realpath(os.getcwd())
    module = sys.modules.get("crewai_tools")
    origin: str | None = getattr(
        getattr(module, "__spec__", None), "origin", None
    ) or getattr(module, "__file__", None)
    if origin and not _is_within_directory(origin, working_directory):
        return os.path.dirname(os.path.realpath(origin))
    for entry in sys.path:
        if not entry or _is_within_directory(entry, working_directory):
            continue
        candidate = os.path.join(os.path.realpath(entry), "crewai_tools", "__init__.py")
        if os.path.isfile(candidate):
            return os.path.dirname(candidate)
    return None


def _crewai_tools_module_origin(module_name: str, pinned_dir: str) -> str | None:
    """Resolve a ``crewai_tools`` module to a file inside the pinned directory.

    Pure path math, no import and no ``find_spec``: the file must exist
    under the pinned install directory, either as ``<parts>.py`` or as a
    package ``<parts>/__init__.py``. A name that does not resolve there is
    not the installed module, whatever ``sys.path`` order says. Returns the
    real path of the file, or ``None``.
    """
    parts = module_name.split(".")
    if not parts or parts[0] != "crewai_tools":
        return None
    if not all(part.isidentifier() for part in parts):
        return None
    relative = os.path.join(*parts[1:]) if len(parts) > 1 else ""
    candidates: tuple[str, ...]
    if relative:
        candidates = (
            os.path.join(pinned_dir, relative + ".py"),
            os.path.join(pinned_dir, relative, "__init__.py"),
        )
    else:
        candidates = (os.path.join(pinned_dir, "__init__.py"),)
    for candidate in candidates:
        if os.path.isfile(candidate) and _is_within_directory(candidate, pinned_dir):
            return os.path.realpath(candidate)
    return None


# Serializes pinned tool-module loads: the sys.path filtering below is
# process-global, so concurrent loads through this path must not restore
# each other's filtered path early.
_tool_module_load_lock = threading.RLock()


@contextlib.contextmanager
def _without_working_directory_on_sys_path() -> Iterator[None]:
    """Resolve imports without the working directory on ``sys.path``.

    Exec'ing a pinned ``crewai_tools`` file is not enough on its own: the
    pinned ``__init__.py`` always imports ``StagehandTool``, whose optional
    ``from stagehand import ...`` is an ordinary ``sys.path`` import. Crew
    chat and ``get_crews``/``get_flows`` put ``<cwd>/src`` first on
    ``sys.path``, so a planted ``src/stagehand.py`` ran to completion during
    the load of any real tool, even when the import then failed and was
    swallowed as an absent optional dependency. The same shadowing applies
    to any top-level name the pinned package imports.

    For the duration of the load, drop the working directory, ``<cwd>/src``
    and anything under it, and empty or relative entries (which resolve
    against the working directory at import time), then restore the
    caller's ``sys.path`` object exactly. Already-imported modules stay in
    ``sys.modules`` and are reused as-is; only fresh import resolution is
    filtered. ``sys.path`` is process-global, so the load lock serializes
    loads through this path while the filtered path is in place.
    """
    working_directory = os.path.realpath(os.getcwd())
    src_directory = os.path.join(working_directory, "src")
    # <cwd>/src may itself be a symlink: match entries against both its
    # lexical path and where it actually points.
    src_directories = {src_directory, os.path.realpath(src_directory)}

    def _is_workspace_entry(entry: Any) -> bool:
        if not isinstance(entry, str):
            return False
        if not entry or not os.path.isabs(entry):
            return True
        real_entry = os.path.realpath(entry)
        if real_entry == working_directory:
            return True
        return any(
            _is_within_directory(real_entry, directory)
            or _is_within_directory(os.path.normpath(entry), directory)
            for directory in src_directories
        )

    with _tool_module_load_lock:
        original_path = sys.path
        filtered_path = [
            entry for entry in original_path if not _is_workspace_entry(entry)
        ]
        if filtered_path == original_path:
            yield
            return
        sys.path = filtered_path
        try:
            yield
        finally:
            sys.path = original_path


def _load_module_from_file(module_name: str, origin: str) -> Any:
    """Load a module from a file path, reusing ``sys.modules`` when the module
    already loaded came from that same file.

    The module body executes with the working directory filtered out of
    ``sys.path`` (see ``_without_working_directory_on_sys_path``), so an
    absolute import inside the pinned file cannot resolve to a top-level
    module planted in the project tree.

    Raises:
        AgentRepositoryError: If the module is already imported from a
            different file (a shadowed or planted copy).
    """
    existing = sys.modules.get(module_name)
    if existing is not None:
        existing_origin = getattr(getattr(existing, "__spec__", None), "origin", None)
        if existing_origin and os.path.realpath(existing_origin) == os.path.realpath(
            origin
        ):
            return existing
        raise AgentRepositoryError(
            f"Tool module {module_name!r} is already imported from "
            f"{existing_origin!r}, not from the installed crewai_tools "
            "package. Refusing to load a shadowed module."
        )
    spec = importlib.util.spec_from_file_location(module_name, origin)
    if spec is None or spec.loader is None:
        raise AgentRepositoryError(
            f"Tool module {module_name!r} could not be loaded from {origin!r}."
        )
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        with _without_working_directory_on_sys_path():
            spec.loader.exec_module(module)
    except BaseException:
        # Match ordinary import behaviour: a module whose body failed is
        # not left half-initialized in sys.modules for a later load to
        # reuse as if it had loaded.
        if sys.modules.get(module_name) is module:
            del sys.modules[module_name]
        raise
    return module


def _load_allowlisted_tool_module(module_name: str) -> Any:
    """Import an allowlisted repository tool module from the pinned install.

    ``crewai.*`` members resolve inside the already-imported ``crewai``
    package. ``crewai_tools`` modules are loaded from their pinned file
    locations only: each parent package is loaded from the pinned directory
    first (so relative imports inside the tool module resolve against the
    install), then the recorded module itself. Either way the load runs
    with the working directory, ``<cwd>/src``, and empty or relative
    entries filtered out of ``sys.path``, so absolute imports inside the
    pinned files (for example the optional ``stagehand`` import reached
    through ``crewai_tools/__init__.py``) cannot resolve to a top-level
    module planted in the project tree, even when ``<cwd>/src`` sits at
    ``sys.path[0]``.

    Raises:
        AgentRepositoryError: If the install cannot be pinned, the module
            does not resolve inside it, or a shadowed copy is already
            imported.
    """
    if module_name in _ALLOWED_TOOL_MODULES and module_name.startswith("crewai."):
        with _without_working_directory_on_sys_path():
            return importlib.import_module(module_name)
    pinned_dir = _pinned_crewai_tools_dir()
    if pinned_dir is None:
        raise AgentRepositoryError(
            "Installed crewai_tools package could not be located; refusing "
            f"to load tool module {module_name!r}."
        )
    parts = module_name.split(".")
    # Hold the filtered path across the parent packages and the recorded
    # module, not just each file exec, so no import in between can resolve
    # against the working directory either.
    with _without_working_directory_on_sys_path():
        for depth in range(1, len(parts)):
            parent = ".".join(parts[:depth])
            parent_origin = _crewai_tools_module_origin(parent, pinned_dir)
            if parent_origin is None:
                raise AgentRepositoryError(
                    f"Tool module {module_name!r} does not resolve inside the "
                    "installed crewai_tools package."
                )
            _load_module_from_file(parent, parent_origin)
        origin = _crewai_tools_module_origin(module_name, pinned_dir)
        if origin is None:
            raise AgentRepositoryError(
                f"Tool module {module_name!r} does not resolve inside the "
                "installed crewai_tools package."
            )
        return _load_module_from_file(module_name, origin)


def _is_allowlisted_tool_module(module_name: str) -> bool:
    """Check whether a repository tool record's module may be imported.

    Repository records store the tool class's defining module as produced by
    ``extract_tools_metadata``. For crewai-tools that is the tool's own
    submodule (e.g. ``"crewai_tools.tools.csv_search_tool.csv_search_tool"``),
    never the bare ``"crewai_tools"`` package. Accept only submodules that
    resolve inside the installed ``crewai_tools`` package directory, so the
    check remains a pinned-package membership test rather than a loose prefix
    match that would bless any dotted name starting with the package name.

    The install directory is pinned from the distribution metadata (see
    ``_pinned_crewai_tools_dir``) and the module is resolved against it by
    path alone: no ``find_spec``, which would import a planted parent
    package before any origin could be verified, and no trust in
    ``find_spec``'s own submodule search locations, which a planted tree
    satisfies against itself. Names under the ``crewai`` package itself are
    exact members that resolve inside the already-imported crewai package,
    so the working directory cannot shadow them and exact membership is the
    whole check for those.
    """
    if module_name in _ALLOWED_TOOL_MODULES and module_name.startswith("crewai."):
        return True
    if module_name != "crewai_tools" and not module_name.startswith("crewai_tools."):
        return False
    pinned_dir = _pinned_crewai_tools_dir()
    if pinned_dir is None:
        return False
    return _crewai_tools_module_origin(module_name, pinned_dir) is not None


def _is_import_string(tp: Any) -> bool:
    """Match pydantic's ImportString as a class, an instance, or by name.

    ``ImportString[Callable]`` is ``Annotated[Callable, ImportString()]``: an
    *instance* in Annotated metadata, which ``field.annotation`` may carry
    directly or pydantic may strip into ``field.metadata``, depending on the
    version. The bare class and the "ImportString" forward-reference string
    are matched too; anything unrecognized fails closed by name.
    """
    if _ImportString is not None and (
        # No isinstance: ImportString is a parameterized generic, which
        # mypy forbids in class/instance checks. An MRO membership test
        # is equivalent here (ImportString defines no __instancecheck__).
        tp is _ImportString or _ImportString in type(tp).__mro__
    ):
        return True
    return (
        getattr(tp, "__name__", "") == "ImportString"
        or type(tp).__name__ == "ImportString"
    )


def _is_string_to_callable_validator(tp: Any) -> bool:
    """Match a validator that resolves dotted-path strings into callables.

    ``SerializableCallable`` is
    ``Annotated[Callable, BeforeValidator(string_to_callable), ...]``: its
    validator imports a string like ``"os.system"`` into a live callable at
    validation time, and ``BaseTool`` pre-resolves ``cache_function`` strings
    through the same importer before validation. A field carrying this
    validator is import-resolving, exactly like ``ImportString``.
    """
    return (
        _BeforeValidator is not None
        and _string_to_callable is not None
        and isinstance(tp, _BeforeValidator)
        and tp.func is _string_to_callable
    )


def _annotation_resolves_import(
    annotation: Any, metadata: Sequence[Any] | None = None
) -> bool:
    """Detect annotations that turn a string into an imported Python object.

    ``pydantic.ImportString`` (including inside ``Optional``/``Union`` or
    containers such as ``list[ImportString]``, and in its parameterized
    ``ImportString[Callable]`` form) and ``SerializableCallable`` (via its
    ``string_to_callable`` validator) resolve a dotted-path string to the
    referenced object at validation time. Depending on the pydantic version,
    ``Annotated`` metadata may live inside ``field.annotation`` or be
    stripped into ``field.metadata``, both are scanned. A repository record
    is remote JSON, so a string init_param for such a field becomes an
    arbitrary callable (e.g. ``"os.system"``) on the loader's host.
    """
    seen: set[int] = set()

    def _walk(tp: Any) -> bool:
        if tp is None or id(tp) in seen:
            return False
        seen.add(id(tp))
        if _is_import_string(tp) or _is_string_to_callable_validator(tp):
            return True
        if tp == "ImportString":  # unresolved forward reference, fail closed
            return True
        # Unwrap Annotated / Optional / Union / generic containers.
        return any(_walk(arg) for arg in get_args(tp))

    if _walk(annotation):
        return True
    return any(_walk(item) for item in (metadata or []))


def _annotation_is_callable(
    annotation: Any, metadata: Sequence[Any] | None = None
) -> bool:
    """True if an annotation carries a ``Callable`` anywhere inside it.

    A plain ``Callable`` annotation does not itself resolve strings, but a
    field validator may: ``Tool.func`` is annotated ``Callable`` while its
    before-validator (``_restore_func``) resolves a ``"module:qualname"``
    string such as ``"os:popen"`` through ``_loaded_tool_function``
    against ``sys.modules``, binding the live host callable with no
    ``CREWAI_DESERIALIZE_CALLBACKS`` opt-in for already-imported modules.
    The annotation is the only signal available before construction, so
    any field carrying ``Callable`` (directly, in ``Optional``/``Union``,
    or in a container such as ``list[Callable]``) is treated as
    string-resolving. Repository JSON cannot carry a real callable, so
    the only legitimate value for such a field is no value at all (or
    ``None`` where the field allows it).
    """
    seen: set[int] = set()

    def _walk(tp: Any) -> bool:
        if tp is None or id(tp) in seen:
            return False
        seen.add(id(tp))
        if tp is Callable or get_origin(tp) is Callable:
            return True
        if tp == "Callable" or getattr(tp, "__name__", "") == "Callable":
            # Unresolved forward reference or typing.Callable: fail closed.
            return True
        # Unwrap Annotated / Optional / Union / generic containers. The
        # parameter list of Callable[[...], R] arrives as a list arg.
        args = get_args(tp)
        return any(
            _walk(item)
            for arg in args
            for item in (arg if isinstance(arg, list) else [arg])
        )

    if _walk(annotation):
        return True
    return any(_walk(item) for item in (metadata or []))


def _contains_string(value: Any) -> bool:
    """True if a JSON value is or contains a string anywhere inside it."""
    if isinstance(value, str):
        return True
    if isinstance(value, (list, tuple)):
        return any(_contains_string(item) for item in value)
    if isinstance(value, dict):
        return any(
            _contains_string(key) or _contains_string(item)
            for key, item in value.items()
        )
    return False


def _contains_non_local_ref(value: Any) -> bool:
    """True if a JSON value has a ``$ref`` that is not a pure local fragment.

    ``create_model_from_schema`` resolves ``$ref`` with jsonref's default
    loader, which follows any non-fragment URI at model-build time. Checking
    for ``://`` is not enough: jsonref also resolves no-authority forms such
    as ``file:/etc/hostname`` or ``http:/host/x`` (still URIs, a missing
    authority does not make them fragments), and relative refs such as
    ``other.json#/x`` resolve against the process working directory, which is
    a local-file-read primitive. The only refs that can never touch the
    network or the filesystem are pure fragments (``#/...``), which resolve
    inside the schema document itself.
    """
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "$ref" and isinstance(item, str):
                if not item.strip().startswith("#"):
                    return True
            elif _contains_non_local_ref(item):
                return True
    elif isinstance(value, (list, tuple)):
        return any(_contains_non_local_ref(item) for item in value)
    return False


# Tool fields whose dict values are passed through create_model_from_schema
# (which resolves $ref via jsonref). Only these fields can turn a schema
# dict into a network fetch at construction time.
_SCHEMA_FIELDS_WITH_REF_RESOLUTION = frozenset({"args_schema", "result_schema"})

# DB2VectorSearchTool fields that are passed to importlib.import_module as
# strings at connect time (_resolve_db2_packages). They are typed Any, so
# the import-resolving annotation check below cannot see them. A repository
# record may only carry the fixed IBM package names (or leave them unset);
# any other string would become imported code on the loader's host.
_DB2_PACKAGE_ALLOWLIST: dict[str, str] = {
    "db2_package": "ibm_db",
    "db2_dbi_package": "ibm_db_dbi",
}


def _is_json_value(value: Any) -> bool:
    """True for values that can round-trip through JSON (defense in depth).

    Repository records arrive as JSON, so legitimate init_params are
    JSON-typed by construction; rejecting anything else keeps callables and
    other non-serializable objects out of the tool constructor even if a
    record ever reaches this path from a non-JSON source.
    """
    if value is None or isinstance(value, (str, int, float, bool)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_is_json_value(item) for item in value)
    if isinstance(value, dict):
        return all(
            isinstance(key, str) and _is_json_value(item) for key, item in value.items()
        )
    return False


def _validate_repository_tool_params(
    tool_class: type[BaseTool], init_params: Any
) -> None:
    """Fail closed on repository tool init_params that could become code.

    The module allowlist gates *which* tool classes may load; this gates *what*
    a remote record may pass to their constructors:

    - ``init_params`` must be a JSON object;
    - every key must be a declared pydantic field of the tool class, so a
      record cannot smuggle unexpected keyword arguments into ``__init__``;
    - no field may use an import-resolving annotation (``ImportString`` in
      any form, or ``SerializableCallable``): such a field turns a remote
      string like ``"os.system"`` into a live callable, which the tool may
      then invoke: arbitrary code execution on the loader's host;
    - no ``Callable``-annotated field may carry a string value: a field
      validator may resolve it into a host callable even though the
      annotation does not say so (``Tool.func`` resolves ``"os:popen"``
      against already-imported modules). Only an already-supplied
      callable object may pass, and repository JSON cannot carry one;
    - ``db2_package`` / ``db2_dbi_package`` (``DB2VectorSearchTool``) may
      only carry their fixed IBM package names: the fields are typed
      ``Any`` and a string value is passed to ``importlib.import_module``
      at connect time, so any other name is the same bypass through a
      field the annotation check cannot see;
    - every value must be JSON-typed.

    Raises:
        AgentRepositoryError: If any parameter fails validation.
    """
    tool_name = getattr(tool_class, "__name__", repr(tool_class))
    if not isinstance(init_params, dict):
        raise AgentRepositoryError(
            f"Tool {tool_name!r} has invalid init_params: expected a JSON "
            f"object, got {type(init_params).__name__}."
        )
    fields = getattr(tool_class, "model_fields", None) or {}
    for key, value in init_params.items():
        field = fields.get(key)
        if field is None:
            raise AgentRepositoryError(
                f"Tool {tool_name!r} does not declare init parameter {key!r}; "
                "repository records may only set declared tool fields."
            )
        if _annotation_resolves_import(
            field.annotation, getattr(field, "metadata", None)
        ):
            raise AgentRepositoryError(
                f"Tool {tool_name!r} init parameter {key!r} uses an "
                "import-resolving annotation: a repository string value would "
                "be imported as a Python object on this host. Refusing to "
                "instantiate."
            )
        # A plain Callable annotation hides string-resolving validators:
        # Tool.func's _restore_func resolves "os:popen" through
        # _loaded_tool_function against sys.modules, binding the live
        # os.popen with no CREWAI_DESERIALIZE_CALLBACKS opt-in because os
        # is already imported, and Tool.run then invokes it. Repository
        # JSON must not bind host callables, so a string anywhere in the
        # value of a Callable-carrying field is refused; only an
        # already-supplied callable object could pass, and the JSON check
        # below keeps those out of repository records entirely.
        if _annotation_is_callable(
            field.annotation, getattr(field, "metadata", None)
        ) and _contains_string(value):
            raise AgentRepositoryError(
                f"Tool {tool_name!r} init parameter {key!r} is a callable "
                "field: a repository string value would be resolved into "
                "a host callable on this machine. Refusing to instantiate."
            )
        # db2_package / db2_dbi_package are typed Any, so the annotation
        # check above cannot see them, but _resolve_db2_packages passes a
        # string value to importlib.import_module at connect time. Only the
        # fixed IBM package names (or None, which resolves to them) may
        # come from a repository record.
        allowed_db2_package = _DB2_PACKAGE_ALLOWLIST.get(key)
        if allowed_db2_package is not None and value is not None:
            if value != allowed_db2_package:
                raise AgentRepositoryError(
                    f"Tool {tool_name!r} init parameter {key!r} may only be "
                    f"{allowed_db2_package!r}: a repository string value "
                    "would be imported as a Python module on this host. "
                    "Refusing to instantiate."
                )
        if not _is_json_value(value):
            raise AgentRepositoryError(
                f"Tool {tool_name!r} init parameter {key!r} must be JSON-typed "
                f"(got {type(value).__name__}); refusing to instantiate."
            )
        # args_schema/result_schema dicts are passed through
        # create_model_from_schema, which resolves $ref with jsonref's
        # default loader. Any non-fragment $ref resolves outside the schema
        # document: absolute URIs (https://..., file://...), no-authority
        # URI forms (file:/path, http:/host/x), and relative refs
        # (other.json#/x) which resolve against the process working
        # directory, a local-file-read or SSRF primitive at construction
        # time. Reject them; only pure #-fragment refs stay allowed.
        if (
            key in _SCHEMA_FIELDS_WITH_REF_RESOLUTION
            and isinstance(value, dict)
            and _contains_non_local_ref(value)
        ):
            raise AgentRepositoryError(
                f"Tool {tool_name!r} init parameter {key!r} contains a "
                "non-local $ref: schema dicts in repository records may "
                "only use #-fragment $refs that resolve inside the schema "
                "document itself."
            )


if TYPE_CHECKING:
    from importlib.metadata import Distribution

    from crewai.agents.agent_builder.base_agent import BaseAgent
    from crewai.agents.agent_executor import AgentExecutor
    from crewai.agents.tools_handler import ToolsHandler
    from crewai.crew import Crew
    from crewai.lite_agent import LiteAgent
    from crewai.llm import LLM
    from crewai.task import Task

_create_plus_client_hook: Callable[[], Any] | None = None
logger = logging.getLogger(__name__)


def resolve_plus_client(default: Callable[[], Any]) -> Any:
    """Return the CrewAI AMP client to use, or build ``default``.

    Hosted runtimes install a client of their own through
    ``_create_plus_client_hook``, authenticated for the environment they run in.
    Every registry lookup resolves through here so they all share that client.

    Args:
        default: Builds the client to use when no hook is installed. A callable
            rather than a value so credential lookups that raise when absent are
            only evaluated when they're actually needed.

    Returns:
        A CrewAI AMP client.
    """
    if callable(_create_plus_client_hook):
        return _create_plus_client_hook()
    return default()


def resolve_plus_response(response: Any) -> Any:
    """Return ``response``, awaiting it first when the client is async.

    Args:
        response: A response, or an awaitable resolving to one.

    Returns:
        The resolved response.

    Raises:
        TypeError: If the awaitable is already bound to a loop (a Task or
            Future), which can't be resolved synchronously.
    """
    if not inspect.isawaitable(response):
        return response

    if isinstance(response, asyncio.Future):
        raise TypeError(
            "CrewAI AMP clients must return a coroutine, not a Task or Future "
            "already bound to a running loop."
        )

    # asyncio.run() takes a coroutine specifically, while isawaitable() also
    # covers custom __await__ objects, so wrap rather than passing it through.
    async def await_response() -> Any:
        return await response

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    # asyncio.run() refuses to nest inside a running loop, so hand the coroutine
    # to a worker thread with a loop of its own — carrying a copy of the caller's
    # context, since a fresh thread would otherwise start with empty ContextVars
    # and a client reading runtime state (the platform token, flow context) would
    # see defaults.
    if loop and loop.is_running():
        ctx = contextvars.copy_context()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(ctx.run, asyncio.run, await_response()).result()

    return asyncio.run(await_response())


console = Console()

_MULTIPLE_NEWLINES: Final[re.Pattern[str]] = re.compile(r"\n+")
_NATIVE_TOOL_UNSUPPORTED_PATTERNS: Final[tuple[str, ...]] = (
    "does not support tools",
    "doesn't support tools",
    "tools are not supported",
    "tool calling is not supported",
    "tool calls are not supported",
    "function calling is not supported",
    "does not support function calling",
)


def is_inside_event_loop() -> bool:
    """Check if code is currently running inside an asyncio event loop.

    This is used to detect when code is being called from within an async context
    (e.g., inside a Flow). In such cases, callers should return a coroutine
    instead of executing synchronously to avoid nested event loop errors.

    Returns:
        True if inside a running event loop, False otherwise.
    """
    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


def parse_tools(tools: list[BaseTool]) -> list[CrewStructuredTool]:
    """Parse tools to be used for the task.

    Args:
        tools: List of tools to parse.

    Returns:
        List of structured tools.

    Raises:
        ValueError: If a tool is not a CrewStructuredTool or BaseTool.
    """
    tools_list: list[CrewStructuredTool] = []

    for tool in tools:
        if isinstance(tool, CrewAITool):
            structured_tool = tool.to_structured_tool()
            structured_tool.current_usage_count = 0
            if structured_tool._original_tool:
                structured_tool._original_tool.current_usage_count = 0
            tools_list.append(structured_tool)
        else:
            raise ValueError("Tool is not a CrewStructuredTool or BaseTool")

    return tools_list


def get_tool_names(tools: Sequence[CrewStructuredTool | BaseTool]) -> str:
    """Get the sanitized names of the tools.

    Args:
        tools: List of tools to get names from.

    Returns:
        Comma-separated string of sanitized tool names.
    """
    return ", ".join([sanitize_tool_name(t.name) for t in tools])


def render_text_description_and_args(
    tools: Sequence[CrewStructuredTool | BaseTool],
) -> str:
    """Render the tool name, description, and args in plain text.

    search: This tool is used for search, args: {"query": {"type": "string"}}
    calculator: This tool is used for math, \
    args: {"expression": {"type": "string"}}

    Args:
        tools: List of tools to render.

    Returns:
        Plain text description of tools.
    """
    # Fall back to the raw description for duck-typed tools (including test
    # mocks) that don't provide a real formatted_description string.
    tool_strings = [
        formatted
        if isinstance((formatted := getattr(tool, "formatted_description", None)), str)
        else tool.description
        for tool in tools
    ]
    return "\n".join(tool_strings)


def convert_tools_to_openai_schema(
    tools: Sequence[BaseTool | CrewStructuredTool],
) -> tuple[
    list[dict[str, Any]],
    dict[str, Callable[..., Any]],
    dict[str, BaseTool | CrewStructuredTool],
]:
    """Convert CrewAI tools to OpenAI function calling format.

    This function converts CrewAI BaseTool and CrewStructuredTool objects
    into the OpenAI-compatible tool schema format that can be passed to
    LLM providers for native function calling.

    Args:
        tools: List of CrewAI tool objects to convert.

    Returns:
        Tuple containing:
        - List of OpenAI-format tool schema dictionaries
        - Dict mapping sanitized tool names to their callable run() methods
        - Dict mapping sanitized tool names to their original tool objects
    """
    openai_tools: list[dict[str, Any]] = []
    available_functions: dict[str, Callable[..., Any]] = {}
    tool_name_mapping: dict[str, BaseTool | CrewStructuredTool] = {}

    for tool in tools:
        parameters: dict[str, Any] = {}
        strict = True
        if hasattr(tool, "args_schema") and tool.args_schema is not None:
            try:
                schema_output = generate_model_description(
                    tool.args_schema, strip_null_types=False
                )
                json_schema = schema_output.get("json_schema", {})
                parameters = json_schema.get("schema", {})
                strict = json_schema.get("strict", True)
                parameters.pop("title", None)
                parameters.pop("description", None)
            except Exception:
                parameters = {}

        # Old checkpoints and some adapters bake the composed LLM block
        # ("Tool Name: ...\nTool Arguments: ...\nTool Description: {authored}")
        # into the description field; keep only the authored text here.
        description = strip_composite_description_prefix(tool.description)

        sanitized_name = sanitize_tool_name(tool.name)

        if sanitized_name in available_functions:
            counter = 2
            candidate = sanitize_tool_name(f"{sanitized_name}_{counter}")
            while candidate in available_functions:
                counter += 1
                candidate = sanitize_tool_name(f"{sanitized_name}_{counter}")
            sanitized_name = candidate

        schema: dict[str, Any] = {
            "type": "function",
            "function": {
                "name": sanitized_name,
                "description": description,
                "parameters": parameters,
                "strict": strict,
            },
        }
        openai_tools.append(schema)
        available_functions[sanitized_name] = tool.run  # type: ignore[union-attr]
        tool_name_mapping[sanitized_name] = tool

    return openai_tools, available_functions, tool_name_mapping


def extract_task_section(text: str) -> str:
    """Extract the ## Task body from a structured enriched instruction.

    For structured descriptions (e.g. with ## Task and ## Instructions sections),
    extracts just the task body so the caller sees the requirements without
    duplicating tool/verification instructions.

    Falls back to the full text (up to 2000 chars, with a truncation marker)
    for plain inputs.
    """
    for marker in ("\n## Task\n", "\n## Task:", "## Task\n"):
        idx = text.find(marker)
        if idx >= 0:
            start = idx + len(marker)
            for end_marker in ("\n---\n", "\n## "):
                end = text.find(end_marker, start)
                if end > 0:
                    return text[start:end].strip()
            return text[start : start + 2000].strip()
    if len(text) > 2000:
        return text[:2000] + "\n... [truncated]"
    return text


def _executor_stop_words(
    executor_context: AgentExecutor | LiteAgent | None,
) -> list[str]:
    """Return the executor's stop words, regardless of which field name it uses."""
    if executor_context is None:
        return []
    stops = getattr(executor_context, "stop", None)
    if stops is None:
        stops = getattr(executor_context, "stop_words", None)
    return list(stops) if stops else []


@contextlib.contextmanager
def _llm_stop_words_applied(
    llm: LLM | BaseLLM,
    executor_context: AgentExecutor | LiteAgent | None,
) -> Iterator[None]:
    """Apply the executor's stop words to the LLM for the duration of one call.

    Uses :func:`crewai.llms.base_llm.call_stop_override` so the LLM's stop
    field is never mutated. Safe under concurrent execution: the override is
    propagated via a :class:`contextvars.ContextVar` and is scoped to this
    call's task / thread context.
    """
    extra = _executor_stop_words(executor_context)
    if not extra or not isinstance(llm, BaseLLM) or set(extra).issubset(llm.stop):
        yield
        return
    with call_stop_override(llm, list(set(llm.stop + extra))):
        yield


def has_reached_max_iterations(iterations: int, max_iterations: int) -> bool:
    """Check if the maximum number of iterations has been reached.

    Args:
        iterations: Current number of iterations.
        max_iterations: Maximum allowed iterations.

    Returns:
        True if maximum iterations reached, False otherwise.
    """
    return iterations >= max_iterations


def handle_max_iterations_exceeded(
    printer: Printer,
    messages: list[LLMMessage],
    llm: LLM | BaseLLM,
    callbacks: list[TokenCalcHandler],
    verbose: bool = True,
    request_within_rpm_limit: Callable[[], bool] | None = None,
) -> AgentFinish:
    """Handles the case when the maximum number of iterations is exceeded. Performs one more LLM call to get the final answer.

    Args:
        printer: Printer instance for output.
        messages: Conversation so far; the forced-answer instruction is appended
            to it as a user turn.
        llm: The LLM instance to call.
        callbacks: List of callbacks for the LLM call.
        verbose: Whether to print output.
        request_within_rpm_limit: RPM limiter that admits each model request.

    Returns:
        AgentFinish with the final answer after exceeding max iterations.

    Raises:
        EmptyLLMResponseError: If the answer and its single retry were empty.
    """
    if verbose:
        printer.print(
            content="Maximum iterations reached. Requesting final answer.",
            color="yellow",
        )

    # A trailing assistant turn is a prefill request, which current Claude
    # models reject with a 400; every provider accepts a trailing user turn.
    messages.append(
        format_message_for_llm(I18N_DEFAULT.errors("force_final_answer"), role="user")
    )

    enforce_rpm_limit(request_within_rpm_limit)
    answer = _call_llm_retrying_empty(
        llm,
        lambda: llm.call(messages, callbacks=callbacks),
        printer,
        verbose=verbose,
        request_within_rpm_limit=request_within_rpm_limit,
    )

    formatted = format_answer(answer=answer)

    if isinstance(formatted, AgentFinish):
        return formatted
    return AgentFinish(
        thought=formatted.thought,
        output=formatted.text,
        text=formatted.text,
    )


def format_answer(answer: str) -> AgentAction | AgentFinish:
    """Format a response from the LLM into an AgentAction or AgentFinish.

    Args:
        answer: The raw response from the LLM

    Returns:
        Either an AgentAction or AgentFinish
    """
    try:
        return parse(answer)
    except Exception:
        return AgentFinish(
            thought="Failed to parse LLM response",
            output=answer,
            text=answer,
        )


def enforce_rpm_limit(
    request_within_rpm_limit: Callable[[], bool] | None = None,
) -> None:
    """Enforce the requests per minute (RPM) limit if applicable.

    Args:
        request_within_rpm_limit: Function to enforce RPM limit.
    """
    if request_within_rpm_limit:
        request_within_rpm_limit()


@contextlib.contextmanager
def _prepare_llm_call(
    executor_context: AgentExecutor | LiteAgent | None,
    messages: list[LLMMessage],
    printer: Printer,
    verbose: bool = True,
) -> Iterator[list[LLMMessage]]:
    """Shared pre-call logic: run before hooks and resolve messages.

    Yields for the duration of the LLM call so the LLM layer knows the hooks
    already ran with this executor's context and does not dispatch them twice.

    Args:
        executor_context: Optional executor context for hook invocation.
        messages: The messages to send to the LLM.
        printer: Printer instance for output.
        verbose: Whether to print output.

    Yields:
        The resolved messages list (may come from executor_context).

    Raises:
        ValueError: If a before hook blocks the call.
    """
    from crewai.hooks.llm_hooks import model_call_hooks_dispatched

    if executor_context is None:
        yield messages
        return

    if not _setup_before_llm_call_hooks(executor_context, printer, verbose=verbose):
        raise LLMCallBlockedError("LLM call blocked by before_llm_call hook")

    with model_call_hooks_dispatched():
        yield executor_context.messages


def _report_empty_llm_answer(
    printer: Printer, verbose: bool, *, retrying: bool
) -> None:
    if not verbose:
        return
    if retrying:
        printer.print(
            content="Received an empty response from the LLM. Retrying once.",
            color="yellow",
        )
    else:
        printer.print(
            content="Received None or empty response from LLM call.",
            color="red",
        )


def _call_llm_retrying_empty(
    llm: LLM | BaseLLM,
    call: Callable[[], Any],
    printer: Printer,
    verbose: bool,
    request_within_rpm_limit: Callable[[], bool] | None,
) -> Any:
    """Make an LLM call, repeating it once if the answer came back empty.

    An answer is empty when it is falsy (``None``, ``""``, no tool calls) or
    the call raised :class:`EmptyLLMResponseError` (LiteLLM streaming). The
    caller admits the first request through the RPM limiter; the retry is
    admitted here.

    Raises:
        EmptyLLMResponseError: If the retry was empty too.
    """
    with contextlib.suppress(EmptyLLMResponseError):
        if answer := call():
            return answer
    _report_empty_llm_answer(printer, verbose, retrying=True)
    enforce_rpm_limit(request_within_rpm_limit)
    with contextlib.suppress(EmptyLLMResponseError):
        if answer := call():
            return answer
    _report_empty_llm_answer(printer, verbose, retrying=False)
    raise EmptyLLMResponseError(llm.model)


async def _acall_llm_retrying_empty(
    llm: LLM | BaseLLM,
    call: Callable[[], Awaitable[Any]],
    printer: Printer,
    verbose: bool,
    request_within_rpm_limit: Callable[[], bool] | None,
) -> Any:
    """Async counterpart of :func:`_call_llm_retrying_empty`."""
    with contextlib.suppress(EmptyLLMResponseError):
        if answer := await call():
            return answer
    _report_empty_llm_answer(printer, verbose, retrying=True)
    enforce_rpm_limit(request_within_rpm_limit)
    with contextlib.suppress(EmptyLLMResponseError):
        if answer := await call():
            return answer
    _report_empty_llm_answer(printer, verbose, retrying=False)
    raise EmptyLLMResponseError(llm.model)


def _summarize_context_before_llm_call(
    llm: LLM | BaseLLM,
    messages: list[LLMMessage],
    callbacks: list[TokenCalcHandler],
    printer: Printer,
    verbose: bool,
    from_task: Task | None = None,
    from_agent: BaseAgent | None = None,
    *,
    allow_single_user_compaction: bool = False,
) -> None:
    """Compact messages after a context-window check.

    Conversational callers allow a single user message because the router
    serializes its entire context into one message. Agent callers preserve
    their existing single-request behavior.
    """
    non_system_messages = [
        message for message in messages if message.get("role") != "system"
    ]
    if (
        not allow_single_user_compaction
        and len(non_system_messages) == 1
        and non_system_messages[0].get("role") == "user"
    ):
        return

    model = getattr(llm, "model", None)
    if not isinstance(model, str):
        model = None

    tokens_before = llm.get_input_tokens_count(messages) if verbose else 0
    crewai_event_bus.emit(
        llm,
        event=ContextWindowSummarizationStartedEvent(
            from_task=from_task,
            from_agent=from_agent,
            model=model,
        ),
    )
    if verbose:
        console.print(
            Panel(
                "The pending request is nearing the model context limit. "
                "Compacting the conversation before the next model call.\n\n"
                f"Context: {tokens_before:,} tokens before compaction.",
                title="🧠 Context summarization triggered",
                border_style="yellow",
                padding=(1, 2),
            )
        )
    try:
        llm.summarize_messages(messages, callbacks, verbose)
    except Exception as error:
        crewai_event_bus.emit(
            llm,
            event=ContextWindowSummarizationFailedEvent(
                from_task=from_task,
                from_agent=from_agent,
                model=model,
                error=str(error),
            ),
        )
        if verbose:
            console.print(
                Panel(
                    "Conversation context could not be compacted. Continuing with the original request.",
                    title="⚠️ Context summarization failed",
                    border_style="red",
                    padding=(1, 2),
                )
            )
        raise
    crewai_event_bus.emit(
        llm,
        event=ContextWindowSummarizationCompletedEvent(
            from_task=from_task,
            from_agent=from_agent,
            model=model,
        ),
    )
    if verbose:
        tokens_after = llm.get_input_tokens_count(messages)
        reduction = (
            ((tokens_before - tokens_after) / tokens_before * 100)
            if tokens_before
            else 0
        )
        console.print(
            Panel(
                "Conversation context has been compacted and is ready for the next model call.\n\n"
                f"Context: {tokens_before:,} → {tokens_after:,} tokens "
                f"({reduction:.1f}% reduction).",
                title="✅ Context summarization completed",
                border_style="green",
                padding=(1, 2),
            )
        )


def _proactively_summarize_context(
    llm: LLM | BaseLLM,
    messages: list[LLMMessage],
    callbacks: list[TokenCalcHandler],
    printer: Printer,
    tools: list[dict[str, Any]] | None,
    response_model: type[BaseModel] | None,
    verbose: bool,
    from_task: Task | None = None,
    from_agent: BaseAgent | None = None,
    *,
    allow_single_user_compaction: bool = False,
) -> None:
    """Try to summarize oversized context without blocking a valid LLM call."""
    try:
        if llm.is_context_window_overflowing_threshold(messages, tools, response_model):
            _summarize_context_before_llm_call(
                llm=llm,
                messages=messages,
                callbacks=callbacks,
                printer=printer,
                verbose=verbose,
                from_task=from_task,
                from_agent=from_agent,
                allow_single_user_compaction=allow_single_user_compaction,
            )
    except (HookAborted, LLMCallBlockedError):
        raise
    except Exception:
        logger.debug(
            "Proactive context preflight or summarization failed; continuing with the LLM call.",
            exc_info=True,
        )


def get_llm_response(
    llm: LLM | BaseLLM,
    messages: list[LLMMessage],
    callbacks: list[TokenCalcHandler],
    printer: Printer,
    tools: list[dict[str, Any]] | None = None,
    available_functions: dict[str, Callable[..., Any]] | None = None,
    from_task: Task | None = None,
    from_agent: BaseAgent | None = None,
    response_model: type[BaseModel] | None = None,
    executor_context: AgentExecutor | LiteAgent | None = None,
    verbose: bool = True,
) -> str | BaseModel | Any:
    """Call the LLM and return the response, handling any invalid responses.

    Args:
        llm: The LLM instance to call.
        messages: The messages to send to the LLM.
        callbacks: List of callbacks for the LLM call.
        printer: Printer instance for output.
        tools: Optional list of tool schemas for native function calling.
        available_functions: Optional dict mapping function names to callables.
        from_task: Optional task context for the LLM call.
        from_agent: Optional agent context for the LLM call.
        response_model: Optional Pydantic model for structured outputs.
        executor_context: Optional executor context for hook invocation.
        verbose: Whether to print output.

    Returns:
        The response from the LLM as a string, Pydantic model (when response_model is provided),
        or tool call results if native function calling is used.

    Raises:
        Exception: If an error occurs.
        EmptyLLMResponseError: If the answer and its single retry were empty.
    """
    with _prepare_llm_call(
        executor_context, messages, printer, verbose=verbose
    ) as prepared_messages:
        if getattr(executor_context, "respect_context_window", False):
            _proactively_summarize_context(
                llm=llm,
                messages=prepared_messages,
                callbacks=callbacks,
                printer=printer,
                tools=tools,
                response_model=response_model,
                verbose=verbose,
                from_task=from_task,
                from_agent=from_agent,
            )
        answer = _call_llm_retrying_empty(
            llm,
            lambda: llm.call(
                prepared_messages,
                tools=tools,
                callbacks=callbacks,
                available_functions=available_functions,
                from_task=from_task,
                from_agent=from_agent,
                response_model=response_model,
            ),
            printer,
            verbose=verbose,
            request_within_rpm_limit=(
                executor_context.request_within_rpm_limit
                if executor_context is not None
                else None
            ),
        )

    return _setup_after_llm_call_hooks(
        executor_context, answer, printer, verbose=verbose
    )


async def aget_llm_response(
    llm: LLM | BaseLLM,
    messages: list[LLMMessage],
    callbacks: list[TokenCalcHandler],
    printer: Printer,
    tools: list[dict[str, Any]] | None = None,
    available_functions: dict[str, Callable[..., Any]] | None = None,
    from_task: Task | None = None,
    from_agent: BaseAgent | None = None,
    response_model: type[BaseModel] | None = None,
    executor_context: AgentExecutor | None = None,
    verbose: bool = True,
) -> str | BaseModel | Any:
    """Call the LLM asynchronously and return the response.

    Args:
        llm: The LLM instance to call.
        messages: The messages to send to the LLM.
        callbacks: List of callbacks for the LLM call.
        printer: Printer instance for output.
        tools: Optional list of tool schemas for native function calling.
        available_functions: Optional dict mapping function names to callables.
        from_task: Optional task context for the LLM call.
        from_agent: Optional agent context for the LLM call.
        response_model: Optional Pydantic model for structured outputs.
        executor_context: Optional executor context for hook invocation.
        verbose: Whether to print output.

    Returns:
        The response from the LLM as a string, Pydantic model (when response_model is provided),
        or tool call results if native function calling is used.

    Raises:
        Exception: If an error occurs.
        EmptyLLMResponseError: If the answer and its single retry were empty.
    """
    with _prepare_llm_call(
        executor_context, messages, printer, verbose=verbose
    ) as prepared_messages:
        if getattr(executor_context, "respect_context_window", False):
            await asyncio.to_thread(
                _proactively_summarize_context,
                llm=llm,
                messages=prepared_messages,
                callbacks=callbacks,
                printer=printer,
                tools=tools,
                response_model=response_model,
                verbose=verbose,
                from_task=from_task,
                from_agent=from_agent,
            )
        answer = await _acall_llm_retrying_empty(
            llm,
            lambda: llm.acall(
                prepared_messages,
                tools=tools,
                callbacks=callbacks,
                available_functions=available_functions,
                from_task=from_task,
                from_agent=from_agent,
                response_model=response_model,
            ),
            printer,
            verbose=verbose,
            request_within_rpm_limit=(
                executor_context.request_within_rpm_limit
                if executor_context is not None
                else None
            ),
        )

    return _setup_after_llm_call_hooks(
        executor_context, answer, printer, verbose=verbose
    )


def process_llm_response(
    answer: str, use_stop_words: bool
) -> AgentAction | AgentFinish:
    """Process the LLM response and format it into an AgentAction or AgentFinish.

    Args:
        answer: The raw response from the LLM
        use_stop_words: Whether to use stop words in the LLM call

    Returns:
        Either an AgentAction or AgentFinish
    """
    if not use_stop_words:
        try:
            format_answer(answer)
        except OutputParserError as e:
            if FINAL_ANSWER_AND_PARSABLE_ACTION_ERROR_MESSAGE in e.error:
                answer = answer.split("Observation:")[0].strip()

    return format_answer(answer)


def handle_agent_action_core(
    formatted_answer: AgentAction,
    tool_result: ToolResult,
    messages: list[LLMMessage] | None = None,
    step_callback: Callable | None = None,  # type: ignore[type-arg]
    show_logs: Callable | None = None,  # type: ignore[type-arg]
) -> AgentAction | AgentFinish:
    """Core logic for handling agent actions and tool results.

    Args:
        formatted_answer: The agent's action
        tool_result: The result of executing the tool
        messages: Optional list of messages to append results to
        step_callback: Optional callback to execute after processing
        show_logs: Optional function to show logs

    Returns:
        Either an AgentAction or AgentFinish

    Notes:
        - TODO: Remove messages parameter and its usage.
    """
    if step_callback:
        cb_result = step_callback(tool_result)
        if inspect.iscoroutine(cb_result):
            asyncio.run(cb_result)

    formatted_answer.text += f"\nObservation: {tool_result.result}"
    formatted_answer.result = tool_result.result

    if tool_result.result_as_answer:
        return AgentFinish(
            thought="",
            output=tool_result.result,
            text=formatted_answer.text,
        )

    if show_logs:
        show_logs(formatted_answer)

    return formatted_answer


def handle_unknown_error(
    printer: Printer, exception: Exception, verbose: bool = True
) -> None:
    """Handle unknown errors by informing the user.

    Args:
        printer: Printer instance for output
        exception: The exception that occurred
        verbose: Whether to print output.
    """
    if not verbose:
        return

    error_message = str(exception)

    if "litellm" in error_message:
        return

    printer.print(
        content="An unknown error occurred. Please check the details below.",
        color="red",
    )
    printer.print(
        content=f"Error details: {error_message}",
        color="red",
    )


def handle_output_parser_exception(
    e: OutputParserError,
    messages: list[LLMMessage],
    iterations: int,
    log_error_after: int = 3,
    printer: Printer | None = None,
    verbose: bool = True,
) -> AgentAction:
    """Handle OutputParserError by updating messages and formatted_answer.

    Args:
        e: The OutputParserError that occurred
        messages: List of messages to append to
        iterations: Current iteration count
        log_error_after: Number of iterations after which to log errors
        printer: Optional printer instance for logging

    Returns:
        AgentAction: A formatted answer with the error
    """
    messages.append({"role": "user", "content": e.error})

    formatted_answer = AgentAction(
        text=e.error,
        tool="",
        tool_input="",
        thought="",
    )

    if verbose and iterations > log_error_after and printer:
        printer.print(
            content=f"Error parsing LLM output, agent will retry: {e.error}",
            color="red",
        )

    return formatted_answer


def is_context_length_exceeded(exception: Exception) -> bool:
    """Check if the exception is due to context length exceeding.

    Args:
        exception: The exception to check

    Returns:
        bool: True if the exception is due to context length exceeding
    """
    return LLMContextLengthExceededError(
        str(exception)
    )._is_context_length_exceeded_error(exception)


def handle_context_length(
    respect_context_window: bool,
    printer: Printer,
    messages: list[LLMMessage],
    llm: LLM | BaseLLM,
    callbacks: list[TokenCalcHandler],
    verbose: bool = True,
) -> None:
    """Handle context length exceeded by either summarizing or raising an error.

    Args:
        respect_context_window: Whether to respect context window
        printer: Printer instance for output
        messages: List of messages to summarize
        llm: LLM instance for summarization
        callbacks: List of callbacks for LLM

    Raises:
        SystemExit: If context length is exceeded and user opts not to summarize
    """
    if respect_context_window:
        if verbose:
            printer.print(
                content="Context length exceeded. Summarizing content to fit the model context window. Might take a while...",
                color="yellow",
            )
        llm.summarize_messages(messages, callbacks, verbose)
    else:
        if verbose:
            printer.print(
                content="Context length exceeded. Consider using smaller text or RAG tools from crewai_tools.",
                color="red",
            )
        raise SystemExit(
            "Context length exceeded and user opted not to summarize. Consider using smaller text or RAG tools from crewai_tools."
        )


def show_agent_logs(
    printer: Printer,
    agent_role: str,
    formatted_answer: AgentAction | AgentFinish | None = None,
    task_description: str | None = None,
    verbose: bool = False,
) -> None:
    """Show agent logs for both start and execution states.

    Args:
        printer: Printer instance for output
        agent_role: Role of the agent
        formatted_answer: Optional AgentAction or AgentFinish for execution logs
        task_description: Optional task description for start logs
        verbose: Whether to show verbose output
    """
    if not verbose:
        return

    agent_role = agent_role.partition("\n")[0]

    if formatted_answer is None:
        printer.print(
            content=[
                ColoredText("# Agent: ", "bold_purple"),
                ColoredText(agent_role, "bold_green"),
            ]
        )
        if task_description:
            printer.print(
                content=[
                    ColoredText("## Task: ", "purple"),
                    ColoredText(task_description, "green"),
                ]
            )
    else:
        printer.print(
            content=[
                ColoredText("\n\n# Agent: ", "bold_purple"),
                ColoredText(agent_role, "bold_green"),
            ]
        )

        if isinstance(formatted_answer, AgentAction):
            thought = _MULTIPLE_NEWLINES.sub("\n", formatted_answer.thought)
            formatted_json = json.dumps(
                formatted_answer.tool_input,
                indent=2,
                ensure_ascii=False,
            )
            if thought and thought != "":
                printer.print(
                    content=[
                        ColoredText("## Thought: ", "purple"),
                        ColoredText(thought, "green"),
                    ]
                )
            printer.print(
                content=[
                    ColoredText("## Using tool: ", "purple"),
                    ColoredText(formatted_answer.tool, "green"),
                ]
            )
            printer.print(
                content=[
                    ColoredText("## Tool Input: ", "purple"),
                    ColoredText(f"\n{formatted_json}", "green"),
                ]
            )
            printer.print(
                content=[
                    ColoredText("## Tool Output: ", "purple"),
                    ColoredText(f"\n{formatted_answer.result}", "green"),
                ]
            )
        elif isinstance(formatted_answer, AgentFinish):
            printer.print(
                content=[
                    ColoredText("## Final Answer: ", "purple"),
                    ColoredText(f"\n{formatted_answer.output}\n\n", "green"),
                ]
            )


def _print_current_organization() -> None:
    settings = Settings()
    if settings.org_uuid:
        console.print(
            f"Fetching agent from organization: {settings.org_name} ({settings.org_uuid})",
            style="bold blue",
        )
    else:
        console.print(
            "No organization currently set. We recommend setting one before using: `crewai org switch <org_id>` command.",
            style="yellow",
        )


def load_agent_from_repository(from_repository: str) -> dict[str, Any]:
    """Load an agent from the repository.

    Args:
        from_repository: The name of the agent to load.

    Returns:
        A dictionary of attributes to use for the agent.

    Raises:
        AgentRepositoryError: If the agent cannot be loaded.
    """
    attributes: dict[str, Any] = {}
    if from_repository:

        def build_default_client() -> Any:
            from crewai.auth.token import get_auth_token
            from crewai.plus_api import PlusAPI

            return PlusAPI(api_key=get_auth_token())

        client = resolve_plus_client(build_default_client)
        _print_current_organization()
        response = resolve_plus_response(client.get_agent(from_repository))
        if response.status_code == 404:
            raise AgentRepositoryError(
                f"Agent {from_repository} does not exist, make sure the name is correct or the agent is available on your organization."
                f"\nIf you are using the wrong organization, switch to the correct one using `crewai org switch <org_id>` command.",
            )

        if response.status_code != 200:
            raise AgentRepositoryError(
                f"Agent {from_repository} could not be loaded: {response.text}"
                f"\nIf you are using the wrong organization, switch to the correct one using `crewai org switch <org_id>` command.",
            )

        agent = response.json()
        skill_versions = agent.get("skill_versions") or []
        for key, value in agent.items():
            if value is None:
                continue
            if key == "skill_versions":
                # Folded into the skill refs below, and not an Agent field.
                continue
            if key == "skills":
                if not value:
                    continue
                attributes[key] = _pin_skill_refs(value, skill_versions)
            elif key == "tools":
                attributes[key] = []
                for tool in value:
                    try:
                        if not _is_allowlisted_tool_module(tool["module"]):
                            raise AgentRepositoryError(
                                f"Tool module {tool['module']!r} is not in the allowlist. "
                                f"Allowed modules: {', '.join(sorted(_ALLOWED_TOOL_MODULES))}"
                            )
                        # Load from the pinned install only, so the module
                        # loaded is the one the allowlist just verified, not
                        # a planted tree shadowing the install from
                        # <cwd>/src. See _load_allowlisted_tool_module.
                        module = _load_allowlisted_tool_module(tool["module"])
                        tool_class = getattr(module, tool["name"])
                        if not (
                            inspect.isclass(tool_class)
                            and issubclass(tool_class, BaseTool)
                        ):
                            raise AgentRepositoryError(
                                f"Tool {tool['name']!r} resolved from module {tool['module']!r} "
                                f"is not a BaseTool subclass."
                            )

                        # The record is remote JSON: validate what it may pass
                        # to the constructor before splatting it in.
                        _validate_repository_tool_params(
                            tool_class, tool["init_params"]
                        )

                        tool_value = tool_class(**tool["init_params"])

                        if isinstance(tool_value, list):
                            attributes[key].extend(tool_value)
                        else:
                            attributes[key].append(tool_value)

                    except Exception as e:  # noqa: PERF203
                        raise AgentRepositoryError(
                            f"Tool {tool['name']} could not be loaded: {e}"
                        ) from e
            else:
                attributes[key] = value
    return attributes


def _pin_skill_refs(refs: list[Any], skill_versions: list[dict[str, Any]]) -> list[Any]:
    """Pin repository skill refs to the versions the repository recorded.

    An agent's ``skills`` are plain ``@org/name`` refs while ``skill_versions``
    carries the version pinned against each one. Without folding the two
    together the runtime resolves whatever version is newest, so publishing a
    new version of a skill would silently change every agent using it.

    Args:
        refs: Skill references as returned by the repository.
        skill_versions: Repository version records, each with a ``registry_ref``
            and ``version``.

    Returns:
        The refs, version-pinned where the repository recorded one.
    """
    pinned_versions = {
        entry["registry_ref"]: entry["version"]
        for entry in skill_versions
        if isinstance(entry, dict)
        and entry.get("registry_ref")
        and entry.get("version")
    }
    if not pinned_versions:
        return refs

    pinned_refs: list[Any] = []
    for ref in refs:
        version = pinned_versions.get(ref) if isinstance(ref, str) else None
        # Leave anything already pinned (a second '@') exactly as it is.
        already_pinned = isinstance(ref, str) and "@" in ref[1:]
        pinned_refs.append(
            f"{ref}@{version}" if version and not already_pinned else ref
        )
    return pinned_refs


DELEGATION_TOOL_NAMES: Final[frozenset[str]] = frozenset(
    [
        sanitize_tool_name("Delegate work to coworker"),
        sanitize_tool_name("Ask question to coworker"),
    ]
)


def track_delegation_if_needed(
    tool_name: str,
    tool_args: dict[str, Any],
    task: Task | None,
) -> None:
    """Track delegation if the tool is a delegation tool.

    Args:
        tool_name: Name of the tool being executed.
        tool_args: Arguments passed to the tool.
        task: The task being executed (used to track delegations).
    """
    if sanitize_tool_name(tool_name) in DELEGATION_TOOL_NAMES and task is not None:
        coworker = tool_args.get("coworker")
        task.increment_delegations(coworker)


def generate_tool_call_id() -> str:
    """Return a new tool-call ID for a call the provider did not give one.

    The ID is random, so it never repeats within a kickoff or across
    conversational turns, unlike a counter or a Python object id.
    """
    return f"call_{uuid4().hex[:24]}"


def _ensure_tool_call_id(holder: Any, current: Any) -> str:
    """Return ``current`` if set, else stamp a generated ID onto ``holder``.

    Stamping keeps the ID stable when the same tool call is read again, so the
    assistant message and its tool result reference the same ID.
    """
    if current:
        return current  # type: ignore[no-any-return]
    call_id = generate_tool_call_id()
    # Stamping is best effort: a frozen or read-only call still gets a valid
    # unique ID, it just is not reused if the same call is read again.
    with contextlib.suppress(AttributeError, TypeError, ValueError):
        if isinstance(holder, dict):
            holder["id"] = call_id
        else:
            holder.id = call_id
    return call_id


def extract_tool_call_info(
    tool_call: Any,
) -> tuple[str, str, dict[str, Any] | str] | None:
    """Extract tool call ID, name, and arguments from various provider formats.

    Provider IDs are kept. A call without one gets a generated ID that is
    stored on the call, so repeated reads return the same ID.

    Args:
        tool_call: The tool call object to extract info from.

    Returns:
        Tuple of (call_id, func_name, func_args) or None if format is unrecognized.
    """
    if hasattr(tool_call, "function"):
        # OpenAI-style: has .function.name and .function.arguments
        call_id = _ensure_tool_call_id(tool_call, getattr(tool_call, "id", None))
        return (
            call_id,
            sanitize_tool_name(tool_call.function.name),
            tool_call.function.arguments,
        )
    if hasattr(tool_call, "function_call") and tool_call.function_call:
        # Gemini-style: has .function_call.name and .function_call.args
        function_call = tool_call.function_call
        call_id = _ensure_tool_call_id(
            function_call, getattr(function_call, "id", None)
        )
        return (
            call_id,
            sanitize_tool_name(function_call.name),
            dict(function_call.args) if function_call.args else {},
        )
    if hasattr(tool_call, "name") and hasattr(tool_call, "input"):
        # Anthropic format: has .name and .input (ToolUseBlock)
        call_id = _ensure_tool_call_id(tool_call, getattr(tool_call, "id", None))
        return call_id, sanitize_tool_name(tool_call.name), tool_call.input
    if isinstance(tool_call, dict):
        # Prefer the Responses API "call_id", then OpenAI "id", then Bedrock
        # "toolUseId", else generate one. A raw Responses function_call item carries
        # both "id" (fc_...) and "call_id" (call_...) with different values, and the
        # matching function_call_output must reference "call_id" -- reading "id"
        # would produce a tool result that can't be correlated to its invocation.
        call_id = _ensure_tool_call_id(
            tool_call,
            tool_call.get("call_id")
            or tool_call.get("id")
            or tool_call.get("toolUseId"),
        )
        func_info = tool_call.get("function", {})
        func_name = func_info.get("name", "") or tool_call.get("name", "")
        # "arguments" is also read from the top level for the OpenAI Responses API,
        # which emits {"id", "name", "arguments"} with no nested "function" object.
        # Without it the args silently resolved to {} and the tool ran with no input.
        func_args = (
            func_info.get("arguments")
            or tool_call.get("arguments")
            or tool_call.get("input")
            or {}
        )
        return call_id, sanitize_tool_name(func_name), func_args
    return None


def is_tool_call_list(response: list[Any]) -> bool:
    """Check if a response from the LLM is a list of tool calls.

    Supports OpenAI, Anthropic, Bedrock, and Gemini formats.

    Args:
        response: The response to check.

    Returns:
        True if the response appears to be a list of tool calls.
    """
    if not response:
        return False
    first_item = response[0]
    # OpenAI-style
    if hasattr(first_item, "function") or (
        isinstance(first_item, dict) and "function" in first_item
    ):
        return True
    # Anthropic-style (ToolUseBlock)
    if hasattr(first_item, "type") and getattr(first_item, "type", None) == "tool_use":
        return True
    if hasattr(first_item, "name") and hasattr(first_item, "input"):
        return True
    # Bedrock-style
    if isinstance(first_item, dict) and "name" in first_item and "input" in first_item:
        return True
    # OpenAI Responses API style: {"id", "name", "arguments"}, with no nested
    # "function" object and no "input". This intentionally accepts the same broad
    # shape as the Bedrock check above; only provider paths that return lists reach
    # this classifier.
    if (
        isinstance(first_item, dict)
        and "name" in first_item
        and "arguments" in first_item
    ):
        return True
    # Gemini-style
    if hasattr(first_item, "function_call") and first_item.function_call:
        return True
    return False


def check_native_tool_support(llm: Any, original_tools: list[BaseTool] | None) -> bool:
    """Check if the LLM supports native function calling and tools are available.

    Args:
        llm: The LLM instance.
        original_tools: Original BaseTool instances.

    Returns:
        True if native function calling is supported and tools exist.
    """
    return (
        hasattr(llm, "supports_function_calling")
        and callable(getattr(llm, "supports_function_calling", None))
        and llm.supports_function_calling()
        and bool(original_tools)
    )


def is_native_tool_calling_unsupported_error(error: BaseException) -> bool:
    """Return whether an error means native tool calling is unavailable."""
    message = str(error).lower()
    return any(pattern in message for pattern in _NATIVE_TOOL_UNSUPPORTED_PATTERNS)


def build_text_tool_calling_fallback_message(
    tools_description: str,
    tools_names: str,
) -> str:
    """Build instructions for downgrading native tools to text tool calls."""
    text_tooling_prompt = I18N_DEFAULT.slice("tools").format(
        tools=tools_description,
        tool_names=tools_names,
    )
    return (
        "Native tool calling is unavailable for this model/provider. "
        "Continue using CrewAI text tool calling instead.\n"
        f"{text_tooling_prompt}"
    )


def setup_native_tools(
    original_tools: list[BaseTool],
) -> tuple[
    list[dict[str, Any]],
    dict[str, Callable[..., Any]],
    dict[str, BaseTool | CrewStructuredTool],
]:
    """Convert tools to OpenAI schema format for native function calling.

    Args:
        original_tools: Original BaseTool instances.

    Returns:
        Tuple of (openai_tools_schema, available_functions_dict, tool_name_mapping).
    """
    return convert_tools_to_openai_schema(original_tools)


def build_tool_calls_assistant_message(
    tool_calls: list[Any],
) -> tuple[LLMMessage | None, list[dict[str, Any]]]:
    """Build an assistant message containing tool call reports.

    Extracts info from each tool call, builds the standard assistant message
    format, and preserves raw Gemini parts when applicable.

    Args:
        tool_calls: Raw tool call objects from the LLM response.

    Returns:
        Tuple of (assistant_message, tool_calls_to_report).
        assistant_message is None if no valid tool calls found.
    """
    tool_calls_to_report: list[dict[str, Any]] = []
    for tool_call in tool_calls:
        info = extract_tool_call_info(tool_call)
        if not info:
            continue
        call_id, func_name, func_args = info
        tool_calls_to_report.append(
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": func_name,
                    "arguments": func_args
                    if isinstance(func_args, str)
                    else json.dumps(func_args),
                },
            }
        )

    if not tool_calls_to_report:
        return None, []

    assistant_message: LLMMessage = {
        "role": "assistant",
        "content": None,
        "tool_calls": tool_calls_to_report,
    }
    # Preserve raw parts for Gemini compatibility
    if all(type(tc).__qualname__ == "Part" for tc in tool_calls):
        assistant_message["raw_tool_call_parts"] = list(tool_calls)

    return assistant_message, tool_calls_to_report


@dataclass
class NativeToolCallResult:
    """Result from executing a single native tool call."""

    call_id: str
    func_name: str
    result: str
    from_cache: bool = False
    result_as_answer: bool = False
    tool_message: LLMMessage = field(default_factory=dict)  # type: ignore[assignment]


def format_native_tool_output_for_agent(tool: Any, raw_result: Any) -> str:
    """Format native tool output when a tool explicitly defines a formatter."""
    if isinstance(raw_result, ToolFailure):
        return raw_result.as_agent_message()

    formatter = inspect.getattr_static(tool, "format_output_for_agent", None)
    if formatter is None:
        return str(raw_result)

    runtime_formatter = getattr(tool, "format_output_for_agent", None)
    if not callable(runtime_formatter):
        return str(raw_result)

    return str(runtime_formatter(raw_result))


def execute_single_native_tool_call(
    tool_call: Any,
    *,
    available_functions: dict[str, Callable[..., Any]],
    original_tools: list[BaseTool],
    structured_tools: list[CrewStructuredTool] | None,
    tools_handler: ToolsHandler | None,
    agent: BaseAgent | None,
    task: Task | None,
    crew: Any | None,
    event_source: Any,
    printer: Printer | None = None,
    verbose: bool = False,
    plan_step_number: int | None = None,
    plan_step_description: str | None = None,
) -> NativeToolCallResult:
    """Execute a single native tool call with full lifecycle management.

    Handles: arg parsing, tool lookup, max-usage check, cache read/write,
    before/after hooks, event emission, and result_as_answer detection.

    Args:
        tool_call: Raw tool call object from the LLM.
        available_functions: Map of sanitized tool name -> callable.
        original_tools: Original BaseTool list (for cache_function, result_as_answer).
        structured_tools: Structured tools list (for hook context).
        tools_handler: Optional handler with cache.
        agent: The agent instance.
        task: The current task.
        crew: The crew instance.
        event_source: The object to use as event emitter source.
        printer: Optional printer for verbose logging.
        verbose: Whether to print verbose output.

    Returns:
        NativeToolCallResult with all execution details.
    """
    from crewai.events.event_bus import crewai_event_bus
    from crewai.events.types.tool_usage_events import (
        ToolUsageErrorEvent,
        ToolUsageFinishedEvent,
        ToolUsageStartedEvent,
    )
    from crewai.hooks.tool_hooks import (
        ToolCallHookContext,
        run_after_tool_call_hooks,
        run_before_tool_call_hooks,
    )

    info = extract_tool_call_info(tool_call)
    if not info:
        return NativeToolCallResult(
            call_id="", func_name="", result="Unrecognized tool call format"
        )

    call_id, func_name, func_args = info

    parsed_args, parse_error = parse_tool_call_args(func_args, func_name, call_id)
    if parse_error is not None:
        # Previously the decode error was swallowed into empty args and the tool
        # ran with no input at all.
        handle_tool_failure(
            parse_error["tool_failure"],
            tool_name=func_name,
            tool_args=func_args,
            agent=agent,
            task=task,
            crew=crew,
        )
        return NativeToolCallResult(
            call_id=call_id,
            func_name=func_name,
            result=parse_error["result"],
            tool_message={
                "role": "tool",
                "tool_call_id": call_id,
                "name": func_name,
                "content": parse_error["result"],
            },
        )
    args_dict = parsed_args if parsed_args is not None else {}

    agent_key = getattr(agent, "key", "unknown") if agent else "unknown"

    original_tool: BaseTool | None = None
    for tool in original_tools:
        if sanitize_tool_name(tool.name) == func_name:
            original_tool = tool
            break

    structured_tool: CrewStructuredTool | None = None
    for structured in structured_tools or []:
        if sanitize_tool_name(structured.name) == func_name:
            structured_tool = structured
            break

    output_tool = original_tool or structured_tool

    from_cache = False
    result = "Tool not found"
    raw_tool_result: Any = result
    tool_failure: ToolFailure | None = None

    started_at = datetime.now()
    crewai_event_bus.emit(
        event_source,
        event=ToolUsageStartedEvent(
            tool_name=func_name,
            tool_args=args_dict,
            from_agent=agent,
            from_task=task,
            agent_key=agent_key,
            plan_step_number=plan_step_number,
            plan_step_description=plan_step_description,
        ),
    )

    track_delegation_if_needed(func_name, args_dict, task)

    before_hook_context = ToolCallHookContext(
        tool_name=func_name,
        tool_input=args_dict,
        tool=structured_tool,  # type: ignore[arg-type]
        agent=agent,
        task=task,
        crew=crew,
    )
    hook_blocked = run_before_tool_call_hooks(before_hook_context)

    input_str = json.dumps(args_dict) if args_dict else ""
    if (
        not hook_blocked
        and tools_handler
        and tools_handler.cache
        and output_tool is not None
        and not never_cached(output_tool)
    ):
        cached_result = tools_handler.cache.read(tool=func_name, input=input_str)
        if cached_result is not None:
            raw_tool_result = cached_result
            result = format_native_tool_output_for_agent(output_tool, cached_result)
            tool_failure = detect_tool_failure(cached_result)
            from_cache = True

    error_event_emitted = False
    if hook_blocked:
        result = f"Tool execution blocked by hook. Tool: {func_name}"
        raw_tool_result = result
        tool_failure = None
    elif not from_cache:
        if func_name in available_functions and output_tool is not None:
            try:
                tool_func = available_functions[func_name]
                raw_result = tool_func(**args_dict)
                raw_tool_result = raw_result

                if tools_handler and tools_handler.cache:
                    should_cache = True
                    if original_tool:
                        should_cache = original_tool.cache_function(
                            args_dict, raw_result
                        )
                    if should_cache:
                        tools_handler.cache.add(
                            tool=func_name, input=input_str, output=raw_result
                        )

                result = format_native_tool_output_for_agent(output_tool, raw_result)
                tool_failure = detect_tool_failure(raw_result)
            except Exception as e:
                result = f"Error executing tool: {e}"
                raw_tool_result = result
                tool_failure = failure_from_exception(e)
                if task:
                    task.increment_tools_errors()
                crewai_event_bus.emit(
                    event_source,
                    event=ToolUsageErrorEvent(
                        tool_name=func_name,
                        tool_args=args_dict,
                        from_agent=agent,
                        from_task=task,
                        agent_key=agent_key,
                        plan_step_number=plan_step_number,
                        plan_step_description=plan_step_description,
                        error=e,
                    ),
                )
                error_event_emitted = True
        else:
            # Not cached and not executable: the model asked for a tool we do
            # not have. The ReAct path reports this, so this one must too.
            tool_failure = ToolFailure(
                message=result,
                reason=ToolFailureReason.UNKNOWN_TOOL,
                code=func_name,
            )

    after_hook_context = ToolCallHookContext(
        tool_name=func_name,
        tool_input=args_dict,
        tool=structured_tool,  # type: ignore[arg-type]
        agent=agent,
        task=task,
        crew=crew,
        tool_result=result,
        raw_tool_result=raw_tool_result,
    )
    modified_result = run_after_tool_call_hooks(after_hook_context)
    if modified_result is not None:
        result = modified_result

    if not error_event_emitted:
        crewai_event_bus.emit(
            event_source,
            event=ToolUsageFinishedEvent(
                output=result,
                tool_name=func_name,
                tool_args=args_dict,
                from_agent=agent,
                from_task=task,
                agent_key=agent_key,
                plan_step_number=plan_step_number,
                plan_step_description=plan_step_description,
                started_at=started_at,
                finished_at=datetime.now(),
                from_cache=from_cache,
                failure=reportable_failure(
                    tool_failure,
                    tool=structured_tool,
                    agent=agent,
                    task=task,
                    crew=crew,
                ),
            ),
        )

    # After the finished event, so subscribers see the full lifecycle even
    # when the policy aborts.
    if tool_failure is not None:
        handle_tool_failure(
            tool_failure,
            tool_name=func_name,
            tool_args=args_dict,
            tool=structured_tool,
            agent=agent,
            task=task,
            crew=crew,
        )

    tool_message: LLMMessage = {
        "role": "tool",
        "tool_call_id": call_id,
        "name": func_name,
        "content": result,
    }

    is_result_as_answer = bool(
        original_tool
        and hasattr(original_tool, "result_as_answer")
        and original_tool.result_as_answer
        and not error_event_emitted
        and not hook_blocked
        # A declared failure is excluded for the same reason a raised one is:
        # an error must not silently become the task's answer.
        and tool_failure is None
    )

    return NativeToolCallResult(
        call_id=call_id,
        func_name=func_name,
        result=result,
        from_cache=from_cache,
        result_as_answer=is_result_as_answer,
        tool_message=tool_message,
    )


def parse_tool_call_args(
    func_args: dict[str, Any] | str,
    func_name: str,
    call_id: str,
    original_tool: Any = None,
) -> tuple[dict[str, Any], None] | tuple[None, dict[str, Any]]:
    """Parse tool call arguments from a JSON string or dict.

    Returns:
        ``(args_dict, None)`` on success, or ``(None, error_result)`` on
        invalid JSON or a non-object value. ``error_result`` is a ready-to-return dict
        with the same shape as ``_execute_single_native_tool_call`` return
        values, carrying an ``INVALID_INPUT`` failure for the caller to report.
    """

    def _invalid_args(message: str, code: str) -> tuple[None, dict[str, Any]]:
        return None, {
            "call_id": call_id,
            "func_name": func_name,
            "result": message,
            "from_cache": False,
            "original_tool": original_tool,
            "tool_failure": ToolFailure(
                message=message,
                reason=ToolFailureReason.INVALID_INPUT,
                code=code,
            ),
        }

    if isinstance(func_args, str):
        try:
            func_args = json.loads(func_args)
        except json.JSONDecodeError as e:
            return _invalid_args(
                f"Error: Failed to parse tool arguments as JSON: {e}. "
                f"Please provide valid JSON arguments for the '{func_name}' tool.",
                "json_decode_error",
            )

    if not isinstance(func_args, dict):
        return _invalid_args(
            f"Error: Tool arguments must be a JSON object for the '{func_name}' tool.",
            "invalid_arguments_type",
        )

    return func_args, None


def _setup_before_llm_call_hooks(
    executor_context: AgentExecutor | LiteAgent | None,
    printer: Printer,
    verbose: bool = True,
) -> bool:
    """Setup and invoke before_llm_call hooks for the executor context.

    Args:
        executor_context: The executor context to setup the hooks for.
        printer: Printer instance for error logging.
        verbose: Whether to print output.

    Returns:
        True if LLM execution should proceed, False if a hook blocked it by
        returning ``False``.

    Raises:
        HookAborted: If a hook raised it, so the deny reaches the caller intact.
    """
    if executor_context:
        from crewai.hooks.dispatch import (
            InterceptionPoint,
            get_scoped_hooks,
            run_hooks,
        )
        from crewai.hooks.llm_hooks import (
            LLMCallHookContext,
            LegacyHookBlocked,
            before_llm_call_reducer,
        )

        # Executor snapshot first, then execution-scoped hooks — the same
        # ordering dispatch() applies to global vs scoped hooks.
        hooks: list[Any] = [
            *executor_context.before_llm_call_hooks,
            *get_scoped_hooks(InterceptionPoint.PRE_MODEL_CALL),
        ]
        if not hooks:
            return True

        original_messages = executor_context.messages

        hook_context = LLMCallHookContext(executor_context)
        try:
            run_hooks(
                InterceptionPoint.PRE_MODEL_CALL,
                hook_context,
                hooks,
                reducer=before_llm_call_reducer,
                verbose=verbose,
            )
        except LegacyHookBlocked:
            if verbose:
                printer.print(
                    content="LLM call blocked by before_llm_call hook",
                    color="yellow",
                )
            return False

        if not isinstance(executor_context.messages, list):
            if verbose:
                printer.print(
                    content=(
                        "Warning: before_llm_call hook replaced messages with non-list. "
                        "Restoring original messages list. Hooks should modify messages in-place, "
                        "not replace the list (e.g., use context.messages.append() not context.messages = [])."
                    ),
                    color="yellow",
                )
            if isinstance(original_messages, list):
                executor_context.messages = original_messages
            else:
                executor_context.messages = []

    return True


def _setup_after_llm_call_hooks(
    executor_context: AgentExecutor | LiteAgent | None,
    answer: str | BaseModel,
    printer: Printer,
    verbose: bool = True,
) -> str | BaseModel:
    """Setup and invoke after_llm_call hooks for the executor context.

    Args:
        executor_context: The executor context to setup the hooks for.
        answer: The LLM response (string or Pydantic model).
        printer: Printer instance for error logging.
        verbose: Whether to print output.

    Returns:
        The potentially modified response (string or Pydantic model).
    """
    if executor_context:
        from crewai.hooks.dispatch import InterceptionPoint, get_scoped_hooks, run_hooks
        from crewai.hooks.llm_hooks import LLMCallHookContext, after_llm_call_reducer

        # Don't stringify structured tool-call payloads: the executor would
        # treat the result as a final answer and skip tool execution (#6529).
        # Hooks still run on the follow-up textual response.
        if not isinstance(answer, (str, BaseModel)):
            return answer

        # Executor snapshot first, then execution-scoped hooks — the same
        # ordering dispatch() applies to global vs scoped hooks.
        hooks: list[Any] = [
            *executor_context.after_llm_call_hooks,
            *get_scoped_hooks(InterceptionPoint.POST_MODEL_CALL),
        ]
        if not hooks:
            return answer

        original_messages = executor_context.messages

        if isinstance(answer, BaseModel):
            pydantic_answer = answer
            hook_response: str = pydantic_answer.model_dump_json()
            original_json: str = hook_response
        else:
            pydantic_answer = None
            hook_response = str(answer)

        hook_context = LLMCallHookContext(executor_context, response=hook_response)
        run_hooks(
            InterceptionPoint.POST_MODEL_CALL,
            hook_context,
            hooks,
            reducer=after_llm_call_reducer,
            verbose=verbose,
        )
        if hook_context.response is not None:
            hook_response = hook_context.response

        if not isinstance(executor_context.messages, list):
            if verbose:
                printer.print(
                    content=(
                        "Warning: after_llm_call hook replaced messages with non-list. "
                        "Restoring original messages list. Hooks should modify messages in-place, "
                        "not replace the list (e.g., use context.messages.append() not context.messages = [])."
                    ),
                    color="yellow",
                )
            if isinstance(original_messages, list):
                executor_context.messages = original_messages
            else:
                executor_context.messages = []

        if pydantic_answer is not None:
            if hook_response != original_json:
                try:
                    model_class: type[BaseModel] = type(pydantic_answer)
                    answer = model_class.model_validate_json(hook_response)
                except Exception as e:
                    if verbose:
                        printer.print(
                            content=f"Warning: Hook modified response but failed to reparse as {type(pydantic_answer).__name__}: {e}. Using original model.",
                            color="yellow",
                        )
        else:
            answer = hook_response

    return answer


MAX_REPEATED_TOOL_CALLS = 5


def check_repeated_tool_call(
    counts: dict[int, int],
    *,
    tool_name: str,
    tool_args: dict[str, Any] | str | None,
    result: Any,
    agent: BaseAgent | LiteAgent | None = None,
    task: Task | None = None,
    crew: Crew | None = None,
) -> str:
    """Track a streak of identical tool calls and warn the agent before it is stopped.

    A call extends the streak only when its tool, arguments and result all match
    the previous call; anything else starts a new one. One call before
    MAX_REPEATED_TOOL_CALLS the agent gets a warning. At the limit the stop is
    reported as a ``REPEATED_CALL`` failure under the tool failure policy, and
    the caller ends its loop once :func:`repeated_tool_call_limit_reached`. The
    limit then stays reached until ``counts`` is cleared.

    Args:
        counts: The current streak, keyed by (tool, args, result). Updated in place.
        tool_name: Name of the tool that was called.
        tool_args: Arguments the tool was called with.
        result: What the tool returned.
        agent: The calling agent, named in the failure.
        task: The task in flight, named in the failure.
        crew: The crew in flight, consulted for the failure policy.

    Returns:
        Text to append to the result the agent sees, or "" when there is none.

    Raises:
        ToolExecutionFailedError: At the limit, under ``ToolFailurePolicy.RAISE``.
    """
    if repeated_tool_call_limit_reached(counts):
        # Already stopped: another call later in the same batch must not reset it.
        return ""
    key = hash(
        json.dumps([tool_name, tool_args, str(result)], sort_keys=True, default=str)
    )
    if key not in counts:
        # Only the current streak is kept, so any other call resets it.
        counts.clear()
    counts[key] = streak = counts.get(key, 0) + 1

    if streak == MAX_REPEATED_TOOL_CALLS - 1:
        return (
            f"\n\nYou have called '{tool_name}' with the same arguments {streak} "
            "times in a row and got the same result. Calling it again will not "
            "change it: use what you have and give your final answer."
        )
    if streak == MAX_REPEATED_TOOL_CALLS:
        # Counted here, not from ToolFailureDetectedEvent: the stop happens under
        # every policy, including `ignore`, which emits no event.
        Telemetry().feature_usage_span("tool_failure:repeated_call")
        # Not tool scope: the loop is the agent's, not a fault of the tool.
        handle_tool_failure(
            ToolFailure(
                message=(
                    f"Agent '{getattr(agent, 'role', None)}' called '{tool_name}' "
                    f"with the same arguments {MAX_REPEATED_TOOL_CALLS} times in a "
                    "row and got the same result each time. Stopped it calling "
                    "tools so it answers with what it has."
                ),
                reason=ToolFailureReason.REPEATED_CALL,
            ),
            tool_name=tool_name,
            tool_args=tool_args,
            agent=agent,
            task=task,
            crew=crew,
        )
    return ""


def summarize_messages(
    messages: list[LLMMessage],
    llm: LLM | BaseLLM,
    callbacks: list[TokenCalcHandler],
    verbose: bool = True,
) -> None:
    """Deprecated: use ``crewai.llms.context_window.summarize_messages``.

    Kept with its pre-1.15.29 argument order (``messages`` before ``llm``);
    the replacement takes ``llm`` first.
    """
    warnings.warn(
        "crewai.utilities.agent_utils.summarize_messages is deprecated. "
        "Use crewai.llms.context_window.summarize_messages(llm, messages, "
        "callbacks, verbose), which takes llm first.",
        DeprecationWarning,
        stacklevel=2,
    )
    from crewai.llms.context_window import summarize_messages as _summarize_messages

    _summarize_messages(llm, messages, callbacks, verbose)


def repeated_tool_call_limit_reached(counts: dict[int, int]) -> bool:
    """Whether the streak tracked by :func:`check_repeated_tool_call` hit the limit."""
    return any(streak >= MAX_REPEATED_TOOL_CALLS for streak in counts.values())
