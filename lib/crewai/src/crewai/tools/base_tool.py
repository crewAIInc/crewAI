from __future__ import annotations

from abc import ABC, abstractmethod
import asyncio
from collections.abc import Awaitable, Callable
from functools import partial
import importlib
from inspect import Parameter, signature
import sys
import threading
from typing import (
    Any,
    Generic,
    ParamSpec,
    TypeVar,
    overload,
)
import warnings

from pydantic import (
    BaseModel,
    BaseModel as PydanticBaseModel,
    ConfigDict,
    Field,
    GetCoreSchemaHandler,
    PrivateAttr,
    ValidationError,
    ValidationInfo,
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
    _reject_partial_keyword_overrides,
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
from crewai.utilities.saved_credentials import (
    RESTORE_HINT,
    restore_credentials,
    save_credentials,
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


def _resolve_tool_dict(
    value: dict[str, Any], context: dict[str, Any] | None = None
) -> Any:
    """Validate a dict with ``tool_type`` into the concrete BaseTool subclass.

    Credentials are read back only when ``context`` says the dict comes from a
    checkpoint.
    """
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
    if not (context or {}).get("from_checkpoint"):
        return tool_cls.model_validate(data)  # type: ignore[attr-defined]

    missing: list[str] = []
    own = _own_settings(data)
    data = {name: item for name, item in data.items() if name not in own}
    data.update(restore_credentials(own, missing))
    try:
        tool = tool_cls.model_validate(data, context=context)  # type: ignore[attr-defined]
    except Exception as error:
        if not missing or _has_other_errors(error, missing):
            raise
        return _tool_without_credentials(value, data, missing, error)
    unset = [name for name in missing if not getattr(tool, name, None)]
    if unset:
        warnings.warn(
            f"Tool {tool.name!r} was restored without {', '.join(unset)}, which a "
            f"checkpoint does not hold. {RESTORE_HINT}.",
            stacklevel=2,
        )
    return tool


def _has_other_errors(error: Exception, missing: list[str]) -> bool:
    """Whether a setting is invalid for a reason other than a missing credential."""
    if not isinstance(error, ValidationError):
        return False
    paths = [
        ".".join(part for part in item["loc"] if isinstance(part, str))
        for item in error.errors()
    ]
    # An error of the tool or a group as a whole can be about the missing one.
    return any(
        path and not any(f"{name}.".startswith(f"{path}.") for name in missing)
        for path in paths
    )


def _own_settings(data: dict[str, Any]) -> dict[str, Any]:
    """The settings a tool class adds to those every tool has."""
    return {
        name: value
        for name, value in data.items()
        if name not in BaseTool.model_fields and name != "tool_type"
    }


def save_tool(tool: BaseTool) -> dict[str, Any]:
    """The JSON data a checkpoint holds for a tool, without its credentials."""
    if tool._saved_as is not None:
        return tool._saved_as
    data = tool.model_dump(mode="json")
    return {**data, **save_credentials(_own_settings(data))}


def _tool_without_credentials(
    saved: dict[str, Any],
    data: dict[str, Any],
    missing: list[str],
    error: Exception,
) -> Tool[..., Any]:
    """Stand in for a tool that cannot be built without its credentials.

    The run is restored, so the tool can be set again, and the next checkpoint
    still holds the original tool. Tools report a missing credential in many ways,
    such as a failed login, so ``error`` is shown in case it is about something else.
    """
    # Another exception's text can hold a connection string, so only its type is shown.
    cause = (
        "; ".join(item["msg"] for item in error.errors())
        if isinstance(error, ValidationError)
        else type(error).__name__
    )
    reason = f"a checkpoint does not hold its {', '.join(missing)}. {RESTORE_HINT}"
    reason = f"{reason}. Building it failed with: {cause}"
    warnings.warn(f"Tool {data.get('name')!r} cannot be used: {reason}.", stacklevel=2)

    def unavailable(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError(
            f"This tool was not restored from the checkpoint: {reason}."
        ) from error

    settings = {name: data[name] for name in BaseTool.model_fields if name in data}
    tool: Tool[..., Any] = Tool.model_validate({**settings, "func": unavailable})
    tool._saved_as = saved
    return tool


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

        def _validate_tool(value: Any, nxt: Any, info: ValidationInfo) -> Any:
            if isinstance(value, _BASE_TOOL_CLS):
                return value
            if isinstance(value, dict) and "tool_type" in value:
                return _resolve_tool_dict(value, info.context)
            return nxt(value)

        return core_schema.with_info_wrap_validator_function(
            _validate_tool,
            default_schema,
            serialization=core_schema.plain_serializer_function_ser_schema(
                save_tool,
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
    # The saved data of the tool this one stands in for after a restore.
    _saved_as: dict[str, Any] | None = PrivateAttr(default=None)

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
        fields: dict[str, Any] = {}

        for param_name, param in run_sig.parameters.items():
            if param_name in ("self", "return"):
                continue
            if param.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD):
                continue

            annotation = param.annotation if param.annotation != param.empty else Any

            if param.default is param.empty:
                fields[param_name] = (annotation, ...)
            else:
                fields[param_name] = (annotation, param.default)

        if not fields:
            arun_sig = signature(cls._arun)
            for param_name, param in arun_sig.parameters.items():
                if param_name in ("self", "return"):
                    continue
                if param.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD):
                    continue

                annotation = (
                    param.annotation if param.annotation != param.empty else Any
                )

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
            fields: dict[str, Any] = {}
            for name, param in func_signature.parameters.items():
                if name == "self":
                    continue
                if param.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD):
                    continue
                param_annotation = (
                    param.annotation if param.annotation != param.empty else Any
                )
                if param.default is param.empty:
                    fields[name] = (param_annotation, ...)
                else:
                    fields[name] = (param_annotation, param.default)
            # No fields yields a bare BaseModel subclass.
            args_schema = create_model(
                f"{sanitize_tool_name(tool.name)}_input", **fields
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
            fields: dict[str, Any] = {}

            for param_name, param in run_sig.parameters.items():
                if param_name in ("self", "return"):
                    continue
                if param.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD):
                    continue

                annotation = (
                    param.annotation if param.annotation != param.empty else Any
                )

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

    def model_post_init(self, __context: Any) -> None:
        if isinstance(self.func, partial):
            structured = CrewStructuredTool.from_function(
                self.func,
                name=self.name,
                description=self.description,
                args_schema=(
                    self.args_schema if "args_schema" in self.model_fields_set else None
                ),
            )
            if structured.args_schema is not None:
                self.args_schema = structured.args_schema
        super().model_post_init(__context)

    def _reject_registered_partial_overrides(self, kwargs: dict[str, Any]) -> None:
        _reject_partial_keyword_overrides(self.func, kwargs)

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
        self._reject_registered_partial_overrides(kwargs)
        if not args:
            kwargs = self._validate_kwargs(kwargs)  # type: ignore[assignment]

        limit_error = self._claim_usage()
        if limit_error:
            return limit_error  # type: ignore[return-value]

        self._reject_registered_partial_overrides(kwargs)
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
        self._reject_registered_partial_overrides(kwargs)
        return self.func(*args, **kwargs)  # type: ignore[return-value]

    async def arun(self, *args: P.args, **kwargs: P.kwargs) -> R:
        """Executes the tool asynchronously.

        Args:
            *args: Positional arguments for the tool.
            **kwargs: Keyword arguments for the tool.

        Returns:
            The result of the tool execution.
        """
        self._reject_registered_partial_overrides(kwargs)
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
        self._reject_registered_partial_overrides(kwargs)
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
            fields: dict[str, Any] = {}
            for name, param in func_signature.parameters.items():
                if name == "self":
                    continue
                if param.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD):
                    continue
                param_annotation = (
                    param.annotation if param.annotation != param.empty else Any
                )
                if param.default is param.empty:
                    fields[name] = (param_annotation, ...)
                else:
                    fields[name] = (param_annotation, param.default)
            # No fields yields a bare BaseModel subclass.
            args_schema = create_model(
                f"{sanitize_tool_name(tool.name)}_input", **fields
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
            fields: dict[str, Any] = {}

            for param_name, param in func_sig.parameters.items():
                if param_name == "return":
                    continue
                if param.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD):
                    continue

                annotation = (
                    param.annotation if param.annotation != param.empty else Any
                )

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
