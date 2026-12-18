from __future__ import annotations

from abc import ABC, abstractmethod
import asyncio
from collections.abc import Awaitable, Callable
import functools
import importlib
from inspect import Parameter, signature
import sys
import threading
from typing import (
    Any,
    Generic,
    ParamSpec,
    TypeVar,
    get_type_hints,
    overload,
)

from pydantic import (
    BaseModel,
    BaseModel as PydanticBaseModel,
    ConfigDict,
    Field,
    GetCoreSchemaHandler,
    PrivateAttr,
    computed_field,
    create_model,
    field_serializer,
    field_validator,
)
from pydantic_core import CoreSchema, core_schema
from typing_extensions import TypeIs

from crewai.tools.structured_tool import (
    CrewStructuredTool,
    _deserialize_schema,
    _format_tool_output_for_agent,
    _infer_result_schema_from_callable,
    _serialize_schema,
    build_schema_hint,
    format_description_for_llm,
)
from crewai.tools.tool_failure import ToolFailure, ToolFailurePolicy, ToolFailureReason
from crewai.types.callback import (
    SerializableCallable,
    _trusted_deserialize,
    callable_to_string,
)
from crewai.utilities.string_utils import sanitize_tool_name


P = ParamSpec("P")
R = TypeVar("R", covariant=True)

# Registry populated by BaseTool.__init_subclass__; used for checkpoint
# deserialization so that list[BaseTool] fields resolve the concrete class.
_TOOL_TYPE_REGISTRY: dict[str, type] = {}

# Sentinel set after BaseTool is defined so __get_pydantic_core_schema__
# can distinguish the base class from subclasses despite
# ``from __future__ import annotations``.
_BASE_TOOL_CLS: type | None = None


# Tool types from these packages may be imported from checkpoint data without
# CREWAI_DESERIALIZE_CALLBACKS, so resuming in a fresh process keeps working.
_FIRST_PARTY_TOOL_PACKAGES = ("crewai.", "crewai_tools.")


def _resolve_tool_dict(value: dict[str, Any]) -> Any:
    """Validate a dict with ``tool_type`` into the concrete BaseTool subclass."""
    dotted = value.get("tool_type", "")
    tool_cls = _TOOL_TYPE_REGISTRY.get(dotted)
    if tool_cls is None:
        if not (
            dotted.startswith(_FIRST_PARTY_TOOL_PACKAGES) or _trusted_deserialize()
        ):
            raise ValueError(
                f"Refusing to resolve tool type '{dotted}': set "
                "CREWAI_DESERIALIZE_CALLBACKS=1 to allow. Only enable "
                "this for trusted checkpoint data."
            )
        # Importing the module registers its BaseTool subclasses, so the
        # registry lookup below rejects anything that is not a tool class.
        importlib.import_module(dotted.rpartition(".")[0])
        tool_cls = _TOOL_TYPE_REGISTRY.get(dotted)
        if tool_cls is None:
            raise ValueError(f"Tool type '{dotted}' is not a BaseTool subclass")

    data = dict(value)
    saved = data.get("cache_function")
    if "cache_function" in data and saved is None:
        # Saved as null when the callable had no importable path (a lambda
        # or bound method). It may have guarded a state-changing tool, so
        # fail closed rather than fall back to a default that caches.
        data["cache_function"] = _never_cache_function
    elif isinstance(saved, str) and saved in _BUILTIN_CACHE_FUNCTIONS:
        # crewAI's own cache functions need no import, so restoring them must
        # not require the opt-in.
        data["cache_function"] = _BUILTIN_CACHE_FUNCTIONS[saved]
    return tool_cls.model_validate(data)  # type: ignore[attr-defined]


def _default_cache_function(_args: Any = None, _result: Any = None) -> bool:
    """Default cache function that always allows caching."""
    return True


def _never_cache_function(_args: Any = None, _result: Any = None) -> bool:
    return False


def never_cached(tool: Any) -> bool:
    """Whether a tool's results are never cached, and so never read from it.

    A cache entry is keyed by tool name and arguments, so an entry another tool
    of the same name wrote can match a call to this one. A tool that never
    caches must not be answered from the cache either.
    """
    source = getattr(tool, "_original_tool", None) or tool
    return getattr(source, "cache_function", None) is _never_cache_function


_BUILTIN_CACHE_FUNCTIONS: dict[str, Callable[..., bool]] = {
    f"{__name__}.{function.__name__}": function
    for function in (_default_cache_function, _never_cache_function)
}


# Set on the stand-in for a tool function a restore could not find, so the
# next checkpoint still names the original function.
_FUNCTION_PATH_ATTR = "__crewai_tool_function__"


def _tool_function_path(func: Callable[..., Any]) -> str | None:
    """Name a tool function as ``module:qualname`` for a checkpoint.

    ``None`` for a function no restore could find again: a lambda, a nested
    function or a callable object.
    """
    saved = getattr(func, _FUNCTION_PATH_ATTR, None)
    if saved is not None:
        return str(saved)
    if callable_to_string(func) is None:
        return None
    return f"{func.__module__}:{func.__qualname__}"


def _loaded_tool_function(path: str) -> Callable[..., Any] | None:
    """Return the function ``path`` names, if its module is already loaded.

    Nothing is imported unless ``CREWAI_DESERIALIZE_CALLBACKS`` allows it,
    and names are read from each ``__dict__``, so a module's ``__getattr__``
    hook never runs. A name bound to an ``@tool`` gives its function.
    """
    module_name, _, qualname = path.partition(":")
    if module_name not in sys.modules and _trusted_deserialize():
        try:
            importlib.import_module(module_name)
        except ImportError:
            return None
    resolved: Any = sys.modules.get(module_name)
    for attribute in qualname.split("."):
        namespace = getattr(resolved, "__dict__", None)
        if namespace is None:
            return None
        resolved = namespace.get(attribute)
    if isinstance(resolved, Tool):
        resolved = resolved.func
    return resolved if callable(resolved) else None


def _unavailable_tool_function(path: str | None) -> Callable[..., Any]:
    """Stand in for a tool function a restore could not find."""
    reason = (
        f"its module was not imported before the restore ({path})"
        if path
        else "it is a lambda, a nested function or a callable object"
    )

    def unavailable(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError(
            f"This tool's function was not restored from the checkpoint: {reason}."
        )

    setattr(unavailable, _FUNCTION_PATH_ATTR, path)
    return unavailable


def _is_async_callable(func: Callable[..., Any]) -> bool:
    """Check if a callable is async."""
    return asyncio.iscoroutinefunction(func)


def _is_awaitable(value: R | Awaitable[R]) -> TypeIs[Awaitable[R]]:
    """Type narrowing check for awaitable values."""
    return asyncio.iscoroutine(value) or asyncio.isfuture(value)


def _eval_annotation_in_module(target: Callable[..., Any], value: str) -> Any:
    """Evaluate one raw annotation string in the callable's module namespace.

    Names unresolvable at runtime, typically TYPE_CHECKING-only ones, keep
    their raw string so pydantic keeps deferring them.
    """
    globalns = getattr(target, "__globals__", None)
    if globalns is None:
        # Callables without function globals (e.g. class-level callables)
        # still evaluate against their defining module.
        module = sys.modules.get(getattr(target, "__module__", "") or "")
        globalns = getattr(module, "__dict__", None)
    if globalns is None:
        return value
    try:
        # Annotation strings are type expressions authored with the callable
        # and evaluated in its own module, exactly as ``get_type_hints`` does.
        return eval(value, globalns)  # noqa: S307
    except Exception:
        return value


def _resolve_annotations(func: Callable[..., Any]) -> dict[str, Any]:
    """Return a callable's annotations evaluated in its defining module.

    PEP 563 stores them as strings, which pydantic would resolve against this
    module's globals instead of the caller's. Each annotation is evaluated on
    its own so a single name unresolvable at runtime — typically a
    TYPE_CHECKING-only return type — leaves the other parameters evaluated
    instead of degrading them all to raw strings; deferred names keep their
    raw string for pydantic's lazy forward references. ``@typing.no_type_check``
    callables keep their raw annotations and are evaluated the same way.
    """
    # ``functools.partial`` adapters are not functions, so ``get_type_hints``
    # cannot evaluate them directly; the parameters that survive in the
    # adapter's signature belong to the underlying function, whose hints do
    # resolve in its defining module. ``functools.wraps`` decorators likewise
    # copy the original annotations onto the wrapper while leaving
    # ``__globals__`` pointed at the decorator's own module, so resolution —
    # the batch call below and the per-annotation fallback alike — has to
    # follow ``__wrapped__`` to the callable ``inspect.signature`` derives
    # the parameter list from.
    target = func
    seen: set[int] = set()
    while id(target) not in seen:
        seen.add(id(target))
        if isinstance(target, functools.partial):
            target = target.func
        else:
            inner = getattr(target, "__wrapped__", None)
            if inner is None:
                break
            target = inner
    try:
        hints = get_type_hints(target, include_extras=True)
    except Exception:
        hints = None
    if hints:
        return hints
    # ``get_type_hints`` raises when any single annotation fails to evaluate
    # and returns an empty dict for ``@typing.no_type_check`` callables, whose
    # raw annotations survive; resolve each entry on its own so one deferred
    # name cannot block the others.
    raw = dict(getattr(target, "__annotations__", None) or {})
    if not raw:
        return hints or {}
    return {
        name: _eval_annotation_in_module(target, value)
        if isinstance(value, str)
        else value
        for name, value in raw.items()
    }


class EnvVar(BaseModel):
    name: str
    description: str
    required: bool = True
    default: str | None = None


class BaseTool(BaseModel, ABC):
    class _ArgsSchemaPlaceholder(PydanticBaseModel):
        pass

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        key = f"{cls.__module__}.{cls.__qualname__}"
        _TOOL_TYPE_REGISTRY[key] = cls

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source_type: Any, handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        default_schema = handler(source_type)
        if cls is not _BASE_TOOL_CLS:
            return default_schema

        def _validate_tool(value: Any, nxt: Any) -> Any:
            if isinstance(value, _BASE_TOOL_CLS):
                return value
            if isinstance(value, dict) and "tool_type" in value:
                return _resolve_tool_dict(value)
            return nxt(value)

        return core_schema.no_info_wrap_validator_function(
            _validate_tool,
            default_schema,
            serialization=core_schema.plain_serializer_function_ser_schema(
                lambda v: v.model_dump(mode="json"),
                info_arg=False,
                when_used="json",
            ),
        )

    name: str = Field(
        description="The unique name of the tool that clearly communicates its purpose."
    )
    description: str = Field(
        description="Used to tell the model how/when/why to use the tool."
    )
    env_vars: list[EnvVar] = Field(
        default_factory=list,
        description="List of environment variables used by the tool.",
    )
    args_schema: type[PydanticBaseModel] = Field(
        default=_ArgsSchemaPlaceholder,
        validate_default=True,
        description="The schema for the arguments that the tool accepts.",
    )
    result_schema: type[PydanticBaseModel] | None = Field(
        default=None,
        validate_default=True,
        description="The schema for the output that the tool returns.",
    )

    @field_serializer("args_schema", when_used="json")
    def _serialize_args_schema(
        self, schema: type[PydanticBaseModel] | None
    ) -> dict[str, Any] | None:
        return _serialize_schema(schema)

    @field_serializer("result_schema", when_used="json")
    def _serialize_result_schema(
        self, schema: type[PydanticBaseModel] | None
    ) -> dict[str, Any] | None:
        return _serialize_schema(schema)

    description_updated: bool = Field(
        default=False, description="Flag to check if the description has been updated."
    )

    cache_function: SerializableCallable = Field(
        default=_default_cache_function,
        description="Function that will be used to determine if the tool should be cached, should return a boolean. If None, the tool will be cached.",
    )
    result_as_answer: bool = Field(
        default=False,
        description="Flag to check if the tool should be the final agent answer.",
    )
    max_usage_count: int | None = Field(
        default=None,
        description="Maximum number of times this tool can be used. None means unlimited usage.",
    )
    keep_across_turns: bool = Field(
        default=True,
        description=(
            "Whether a conversational agent shows this tool's results again on "
            "later chat turns. Set False for confidential output: the call is "
            "kept and its result is replaced with a placeholder."
        ),
    )
    tool_failure_policy: ToolFailurePolicy | None = Field(
        default=None,
        description=(
            "Overrides the agent's and task's tool_failure_policy for this "
            "tool only. None inherits."
        ),
    )
    current_usage_count: int = Field(
        default=0,
        description="Current number of times this tool has been used.",
    )
    _usage_lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def tool_type(self) -> str:
        cls = type(self)
        return f"{cls.__module__}.{cls.__qualname__}"

    @field_validator("args_schema", mode="before")
    @classmethod
    def _default_args_schema(
        cls, v: type[PydanticBaseModel] | dict[str, Any] | None
    ) -> type[PydanticBaseModel]:
        if isinstance(v, dict):
            restored = _deserialize_schema(v)
            if restored is not None:
                return restored
        if v is None or v == cls._ArgsSchemaPlaceholder:
            pass  # fall through to generate from signature
        elif isinstance(v, type):
            return v

        run_sig = signature(cls._run)
        run_hints = _resolve_annotations(cls._run)
        fields: dict[str, Any] = {}

        for param_name, param in run_sig.parameters.items():
            if param_name in ("self", "return"):
                continue
            if param.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD):
                continue

            annotation = run_hints.get(param_name, Any)

            if param.default is param.empty:
                fields[param_name] = (annotation, ...)
            else:
                fields[param_name] = (annotation, param.default)

        if not fields:
            arun_sig = signature(cls._arun)
            arun_hints = _resolve_annotations(cls._arun)
            for param_name, param in arun_sig.parameters.items():
                if param_name in ("self", "return"):
                    continue
                if param.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD):
                    continue

                annotation = arun_hints.get(param_name, Any)

                if param.default is param.empty:
                    fields[param_name] = (annotation, ...)
                else:
                    fields[param_name] = (annotation, param.default)

        return create_model(f"{cls.__name__}Schema", **fields)

    @field_validator("result_schema", mode="before")
    @classmethod
    def _default_result_schema(
        cls, v: type[PydanticBaseModel] | dict[str, Any] | None
    ) -> type[PydanticBaseModel] | None:
        if isinstance(v, dict):
            return _deserialize_schema(v)
        if v is not None:
            return v
        return _infer_result_schema_from_callable(cls._run)

    @field_validator("max_usage_count", mode="before")
    @classmethod
    def validate_max_usage_count(cls, v: int | None) -> int | None:
        if v is not None and v <= 0:
            raise ValueError("max_usage_count must be a positive integer")
        return v

    def model_post_init(self, __context: Any) -> None:
        self._generate_description()

        super().model_post_init(__context)

    def _validate_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Validate keyword arguments against args_schema if present.

        Args:
            kwargs: The keyword arguments to validate.

        Returns:
            Validated (and possibly coerced) keyword arguments.

        Raises:
            ValueError: If validation against args_schema fails.
        """
        if self.args_schema is not None and self.args_schema.model_fields:
            try:
                validated = self.args_schema.model_validate(kwargs)
                return validated.model_dump()
            except Exception as e:
                hint = build_schema_hint(self.args_schema)
                raise ValueError(
                    f"Tool '{self.name}' arguments validation failed: {e}{hint}"
                ) from e
        return kwargs

    def _claim_usage(self) -> ToolFailure | None:
        """Atomically check max usage and increment the counter.

        Returns:
            None if usage was claimed, otherwise a :class:`ToolFailure`. A
            structured result rather than a bare string so every execution
            path records a spent limit, instead of only the ones that
            recognise the message.
        """
        with self._usage_lock:
            if (
                self.max_usage_count is not None
                and self.current_usage_count >= self.max_usage_count
            ):
                return ToolFailure(
                    message=(
                        f"Tool '{self.name}' has reached its usage limit of "
                        f"{self.max_usage_count} times and cannot be used anymore."
                    ),
                    reason=ToolFailureReason.USAGE_LIMIT,
                )
            self.current_usage_count += 1
            return None

    def run(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if not args:
            kwargs = self._validate_kwargs(kwargs)

        limit_error = self._claim_usage()
        if limit_error:
            return limit_error

        result = self._run(*args, **kwargs)

        if asyncio.iscoroutine(result):
            result = asyncio.run(result)

        return result

    async def arun(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Execute the tool asynchronously.

        Args:
            *args: Positional arguments to pass to the tool.
            **kwargs: Keyword arguments to pass to the tool.

        Returns:
            The result of the tool execution.
        """
        if not args:
            kwargs = self._validate_kwargs(kwargs)

        limit_error = self._claim_usage()
        if limit_error:
            return limit_error

        return await self._arun(*args, **kwargs)

    async def _arun(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Async implementation of the tool. Override for async support."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement _arun. "
            "Override _arun for async support or use run() for sync execution."
        )

    def format_output_for_agent(self, raw_result: Any) -> str:
        """Format a raw tool result into the string representation sent to an agent."""
        return _format_tool_output_for_agent(self, raw_result)

    def reset_usage_count(self) -> None:
        """Reset the current usage count to zero."""
        self.current_usage_count = 0

    @abstractmethod
    def _run(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Sync implementation of the tool.

        Subclasses must implement this method for synchronous execution.

        Args:
            *args: Positional arguments for the tool.
            **kwargs: Keyword arguments for the tool.

        Returns:
            The result of the tool execution.
        """

    def to_structured_tool(self) -> CrewStructuredTool:
        """Convert this tool to a CrewStructuredTool instance."""
        self._set_args_schema()
        structured_tool = CrewStructuredTool(
            name=self.name,
            description=self.description,
            args_schema=self.args_schema,
            result_schema=self.result_schema,
            func=self._run,
            result_as_answer=self.result_as_answer,
            max_usage_count=self.max_usage_count,
            current_usage_count=self.current_usage_count,
            cache_function=self.cache_function,
            tool_failure_policy=self.tool_failure_policy,
        )
        structured_tool._original_tool = self
        return structured_tool

    @classmethod
    def from_langchain(cls, tool: Any) -> BaseTool:
        """Create a Tool instance from a CrewStructuredTool.

        This method takes a CrewStructuredTool object and converts it into a
        Tool instance. It ensures that the provided tool has a callable 'func'
        attribute and infers the argument schema if not explicitly provided.
        """
        if not hasattr(tool, "func") or not callable(tool.func):
            raise ValueError("The provided tool must have a callable 'func' attribute.")

        args_schema = getattr(tool, "args_schema", None)
        result_schema = getattr(tool, "result_schema", None)
        if result_schema is None:
            result_schema = _infer_result_schema_from_callable(tool.func)

        if args_schema is None:
            func_signature = signature(tool.func)
            func_hints = _resolve_annotations(tool.func)
            fields: dict[str, Any] = {}
            for name, param in func_signature.parameters.items():
                if name == "self":
                    continue
                if param.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD):
                    continue
                param_annotation = func_hints.get(
                    name,
                    param.annotation
                    if param.annotation is not Parameter.empty
                    else Any,
                )
                if param.default is param.empty:
                    fields[name] = (param_annotation, ...)
                else:
                    fields[name] = (param_annotation, param.default)
            if fields:
                args_schema = create_model(
                    f"{sanitize_tool_name(tool.name)}_input", **fields
                )
            else:
                args_schema = create_model(
                    f"{sanitize_tool_name(tool.name)}_input", __base__=PydanticBaseModel
                )

        return cls(
            name=getattr(tool, "name", "Unnamed Tool"),
            description=getattr(tool, "description", ""),
            func=tool.func,
            args_schema=args_schema,
            result_schema=result_schema,
        )

    def _set_args_schema(self) -> None:
        if self.args_schema is None:
            run_sig = signature(self._run)
            run_hints = _resolve_annotations(self._run)
            fields: dict[str, Any] = {}

            for param_name, param in run_sig.parameters.items():
                if param_name in ("self", "return"):
                    continue
                if param.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD):
                    continue

                annotation = run_hints.get(param_name, Any)

                if param.default is param.empty:
                    fields[param_name] = (annotation, ...)
                else:
                    fields[param_name] = (annotation, param.default)

            self.args_schema = create_model(
                f"{self.__class__.__name__}Schema", **fields
            )

    @property
    def formatted_description(self) -> str:
        """LLM-facing composite of name, argument schema, and description.

        Use this when rendering the tool into a prompt; ``description``
        holds only the authored text.
        """
        return format_description_for_llm(self.name, self.args_schema, self.description)

    def _generate_description(self) -> None:
        """Deprecated hook kept for backward compatibility; does nothing.

        Historically this rewrote the public ``description`` field at
        construction time into the LLM-facing composite (``Tool Name: …\\n
        Tool Arguments: …\\nTool Description: <authored>``). The authored
        ``description`` is now preserved as written and the composite is
        exposed separately via :attr:`formatted_description`.

        ``model_post_init`` still calls this so subclasses that override it
        (e.g. adapters that customize the composite) keep working.
        """


_BASE_TOOL_CLS = BaseTool


class Tool(BaseTool, Generic[P, R]):
    """Tool that wraps a callable function.


    Type Parameters:
        P: ParamSpec capturing the function's parameters.
        R: The return type of the function.
    """

    func: Callable[P, R | Awaitable[R]]

    @field_validator("func", mode="before")
    @classmethod
    def _restore_func(cls, value: Any) -> Any:
        """Find a checkpointed function again by its saved name."""
        if value is None or isinstance(value, str):
            found = _loaded_tool_function(value) if value else None
            return found or _unavailable_tool_function(value)
        return value

    @field_serializer("func", when_used="json")
    def _serialize_func(self, func: Callable[..., Any]) -> str | None:
        return _tool_function_path(func)

    def run(self, *args: P.args, **kwargs: P.kwargs) -> R:
        """Executes the tool synchronously.

        Args:
            *args: Positional arguments for the tool.
            **kwargs: Keyword arguments for the tool.

        Returns:
            The result of the tool execution.
        """
        if not args:
            kwargs = self._validate_kwargs(kwargs)  # type: ignore[assignment]

        limit_error = self._claim_usage()
        if limit_error:
            return limit_error  # type: ignore[return-value]

        result = self.func(*args, **kwargs)

        if asyncio.iscoroutine(result):
            result = asyncio.run(result)

        return result  # type: ignore[return-value]

    def _run(self, *args: P.args, **kwargs: P.kwargs) -> R:
        """Executes the wrapped function.

        Args:
            *args: Positional arguments for the function.
            **kwargs: Keyword arguments for the function.

        Returns:
            The result of the function execution.
        """
        return self.func(*args, **kwargs)  # type: ignore[return-value]

    async def arun(self, *args: P.args, **kwargs: P.kwargs) -> R:
        """Executes the tool asynchronously.

        Args:
            *args: Positional arguments for the tool.
            **kwargs: Keyword arguments for the tool.

        Returns:
            The result of the tool execution.
        """
        if not args:
            kwargs = self._validate_kwargs(kwargs)  # type: ignore[assignment]

        limit_error = self._claim_usage()
        if limit_error:
            return limit_error  # type: ignore[return-value]

        return await self._arun(*args, **kwargs)

    async def _arun(self, *args: P.args, **kwargs: P.kwargs) -> R:
        """Executes the wrapped function asynchronously.

        Args:
            *args: Positional arguments for the function.
            **kwargs: Keyword arguments for the function.

        Returns:
            The result of the async function execution.

        Raises:
            NotImplementedError: If the wrapped function is not async.
        """
        result = self.func(*args, **kwargs)
        if _is_awaitable(result):
            return await result
        raise NotImplementedError(
            f"{sanitize_tool_name(self.name)} does not have an async function. "
            "Use run() for sync execution or provide an async function."
        )

    @classmethod
    def from_langchain(cls, tool: Any) -> Tool[..., Any]:
        """Create a Tool instance from a CrewStructuredTool.

        This method takes a CrewStructuredTool object and converts it into a
        Tool instance. It ensures that the provided tool has a callable 'func'
        attribute and infers the argument schema if not explicitly provided.

        Args:
            tool: The CrewStructuredTool object to be converted.

        Returns:
            A new Tool instance created from the provided CrewStructuredTool.

        Raises:
            ValueError: If the provided tool does not have a callable 'func' attribute.
        """
        if not hasattr(tool, "func") or not callable(tool.func):
            raise ValueError("The provided tool must have a callable 'func' attribute.")

        args_schema = getattr(tool, "args_schema", None)
        result_schema = getattr(tool, "result_schema", None)
        if result_schema is None:
            result_schema = _infer_result_schema_from_callable(tool.func)

        if args_schema is None:
            func_signature = signature(tool.func)
            func_hints = _resolve_annotations(tool.func)
            fields: dict[str, Any] = {}
            for name, param in func_signature.parameters.items():
                if name == "self":
                    continue
                if param.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD):
                    continue
                param_annotation = func_hints.get(
                    name,
                    param.annotation
                    if param.annotation is not Parameter.empty
                    else Any,
                )
                if param.default is param.empty:
                    fields[name] = (param_annotation, ...)
                else:
                    fields[name] = (param_annotation, param.default)
            if fields:
                args_schema = create_model(
                    f"{sanitize_tool_name(tool.name)}_input", **fields
                )
            else:
                args_schema = create_model(
                    f"{sanitize_tool_name(tool.name)}_input", __base__=PydanticBaseModel
                )

        return cls(
            name=getattr(tool, "name", "Unnamed Tool"),
            description=getattr(tool, "description", ""),
            func=tool.func,
            args_schema=args_schema,
            result_schema=result_schema,
        )


def to_langchain(
    tools: list[BaseTool | CrewStructuredTool],
) -> list[CrewStructuredTool]:
    """Convert a list of tools to CrewStructuredTool instances."""
    return [t.to_structured_tool() if isinstance(t, BaseTool) else t for t in tools]


P2 = ParamSpec("P2")
R2 = TypeVar("R2")


@overload
def tool(func: Callable[P2, R2], /) -> Tool[P2, R2]: ...


@overload
def tool(
    name: str,
    /,
    *,
    result_schema: type[BaseModel] | None = ...,
    result_as_answer: bool = ...,
    max_usage_count: int | None = ...,
) -> Callable[[Callable[P2, R2]], Tool[P2, R2]]: ...


@overload
def tool(
    *,
    result_schema: type[BaseModel] | None = ...,
    result_as_answer: bool = ...,
    max_usage_count: int | None = ...,
) -> Callable[[Callable[P2, R2]], Tool[P2, R2]]: ...


def tool(
    *args: Callable[P2, R2] | str,
    result_schema: type[BaseModel] | None = None,
    result_as_answer: bool = False,
    max_usage_count: int | None = None,
) -> Tool[P2, R2] | Callable[[Callable[P2, R2]], Tool[P2, R2]]:
    """Decorator to create a Tool from a function.

    Can be used in three ways:
    1. @tool - decorator without arguments, uses function name
    2. @tool("name") - decorator with custom name
    3. @tool(result_as_answer=True) - decorator with options

    Args:
        *args: Either the function to decorate or a custom tool name.
        result_as_answer: If True, the tool result becomes the final agent answer.
        result_schema: Optional schema for the output that the tool returns.
        max_usage_count: Maximum times this tool can be used. None means unlimited.

    Returns:
        A Tool instance.

    Example:
        @tool
        def greet(name: str) -> str:
            '''Greet someone.'''
            return f"Hello, {name}!"

        result = greet.run("World")
    """

    def _make_with_name(tool_name: str) -> Callable[[Callable[P2, R2]], Tool[P2, R2]]:
        def _make_tool(f: Callable[P2, R2]) -> Tool[P2, R2]:
            if f.__doc__ is None:
                raise ValueError("Function must have a docstring")
            if f.__annotations__ is None:
                raise ValueError("Function must have type annotations")

            func_sig = signature(f)
            func_hints = _resolve_annotations(f)
            fields: dict[str, Any] = {}

            for param_name, param in func_sig.parameters.items():
                if param_name == "return":
                    continue
                if param.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD):
                    continue

                annotation = func_hints.get(param_name, Any)

                if param.default is param.empty:
                    fields[param_name] = (annotation, ...)
                else:
                    fields[param_name] = (annotation, param.default)

            class_name = "".join(tool_name.split()).title()
            args_schema = create_model(class_name, **fields)
            resolved_result_schema = (
                result_schema or _infer_result_schema_from_callable(f)
            )

            return Tool(
                name=tool_name,
                description=f.__doc__,
                func=f,
                args_schema=args_schema,
                result_schema=resolved_result_schema,
                result_as_answer=result_as_answer,
                max_usage_count=max_usage_count,
                current_usage_count=0,
            )

        return _make_tool

    if len(args) == 1 and callable(args[0]):
        return _make_with_name(args[0].__name__)(args[0])
    if len(args) == 1 and isinstance(args[0], str):
        return _make_with_name(args[0])
    if len(args) == 0:

        def decorator(f: Callable[P2, R2]) -> Tool[P2, R2]:
            return _make_with_name(f.__name__)(f)

        return decorator
    raise ValueError("Invalid arguments")
