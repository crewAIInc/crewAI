from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Literal, TypedDict
from urllib.parse import urlparse

from pydantic import BaseModel, PrivateAttr, model_validator
from typing_extensions import Self

from crewai.hooks.dispatch import HookAborted
from crewai.llms._finish_reason_utils import extract_choices_finish_reason_and_id
from crewai.llms.hooks.base import BaseInterceptor
from crewai.utilities.agent_utils import (
    generate_tool_call_id,
    is_context_length_exceeded,
)
from crewai.utilities.exceptions.context_window_exceeding_exception import (
    LLMContextLengthExceededError,
)
from crewai.utilities.pydantic_schema_utils import generate_model_description
from crewai.utilities.types import LLMMessage


try:
    from azure.ai.inference import (
        ChatCompletionsClient,
    )
    from azure.ai.inference.aio import (
        ChatCompletionsClient as AsyncChatCompletionsClient,
    )
    from azure.ai.inference.models import (
        ChatCompletions,
        ChatCompletionsToolCall,
        ChatCompletionsToolDefinition,
        FunctionDefinition,
        JsonSchemaFormat,
        StreamingChatCompletionsUpdate,
    )
    from azure.core.credentials import (
        AzureKeyCredential,
    )
    from azure.core.exceptions import (
        HttpResponseError,
    )

    from crewai.events.types.llm_events import LLMCallType
    from crewai.llms.base_llm import (
        BaseLLM,
        LLMCallBlockedError,
        MissingAPIKeyError,
        _without_placeholder,
        call_stream_override,
        llm_call_context,
    )

except ImportError:
    raise ImportError(
        'Azure AI Inference native provider not available, to install: uv add "crewai[azure-ai-inference]"'
    ) from None


class AzureCompletionParams(TypedDict, total=False):
    """Type definition for Azure chat completion parameters."""

    messages: list[LLMMessage]
    stream: bool
    model_extras: dict[str, Any]
    response_format: JsonSchemaFormat
    model: str
    temperature: float
    top_p: float
    frequency_penalty: float
    presence_penalty: float
    max_tokens: int
    stop: list[str]
    tools: list[ChatCompletionsToolDefinition]
    tool_choice: str


class AzureCompletion(BaseLLM):
    """Azure AI Inference native completion implementation.

    This class provides direct integration with the Azure AI Inference Python SDK,
    offering native function calling, streaming support, and proper Azure authentication.
    """

    llm_type: Literal["azure"] = "azure"
    endpoint: str | None = None
    api_version: str | None = None
    timeout: float | None = None
    max_retries: int = 2
    top_p: float | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    max_tokens: int | None = None
    stream: bool = False
    interceptor: BaseInterceptor[Any, Any] | None = None
    response_format: type[BaseModel] | None = None
    is_openai_model: bool = False
    is_azure_openai_endpoint: bool = False
    credential_scopes: list[str] | None = None

    api: Literal["completions", "responses"] = "completions"
    reasoning_effort: str | None = None
    instructions: str | None = None
    store: bool | None = None
    previous_response_id: str | None = None
    include: list[str] | None = None
    builtin_tools: list[str] | None = None
    parse_tool_outputs: bool = False
    auto_chain: bool = False
    auto_chain_reasoning: bool = False
    max_completion_tokens: int | None = None

    _client: Any = PrivateAttr(default=None)
    _async_client: Any = PrivateAttr(default=None)
    _responses_delegate: Any = PrivateAttr(default=None)

    @model_validator(mode="before")
    @classmethod
    def _normalize_azure_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data

        if data.get("interceptor") is not None:
            raise NotImplementedError(
                "HTTP interceptors are not yet supported for Azure AI Inference provider. "
                "Interceptors are currently supported for OpenAI and Anthropic providers only."
            )

        data["api_key"] = data.get("api_key") or os.getenv("AZURE_API_KEY")
        data["endpoint"] = (
            data.get("endpoint")
            or os.getenv("AZURE_ENDPOINT")
            or os.getenv("AZURE_OPENAI_ENDPOINT")
            or os.getenv("AZURE_API_BASE")
        )
        data["api_version"] = (
            data.get("api_version") or os.getenv("AZURE_API_VERSION") or "2024-06-01"
        )
        data["credential_scopes"] = (
            data.get("credential_scopes")
            or AzureCompletion._credential_scopes_from_env()
        )

        # Credentials and endpoint are validated lazily in `_init_clients`
        # so the LLM can be constructed before deployment env vars are set.
        model = data.get("model", "")
        if data["endpoint"]:
            data["endpoint"] = AzureCompletion._validate_and_fix_endpoint(
                data["endpoint"], model
            )
        data["is_azure_openai_endpoint"] = AzureCompletion._is_azure_openai_endpoint(
            data["endpoint"]
        )
        data["is_openai_model"] = any(
            prefix in model.lower() for prefix in ["gpt-", "o1-", "text-"]
        )
        return data

    @staticmethod
    def _is_azure_openai_endpoint(endpoint: str | None) -> bool:
        if not endpoint:
            return False
        hostname = urlparse(endpoint).hostname or ""
        return (
            hostname == "openai.azure.com" or hostname.endswith(".openai.azure.com")
        ) and "/openai/deployments/" in endpoint

    @staticmethod
    def _credential_scopes_from_env() -> list[str] | None:
        """Read ``AZURE_CREDENTIAL_SCOPES`` (comma-separated) into a list."""
        raw = os.getenv("AZURE_CREDENTIAL_SCOPES")
        if not raw:
            return None
        scopes = [s.strip() for s in raw.split(",") if s.strip()]
        return scopes or None

    @model_validator(mode="after")
    def _init_clients(self) -> AzureCompletion:
        """Eagerly build clients when credentials are available, otherwise
        defer so ``LLM(model="azure/...")`` can be constructed at module
        import time even before deployment env vars are set.
        """
        try:
            if self.api == "responses":
                self._init_responses_delegate()
            else:
                self._client = self._build_sync_client()
                self._async_client = self._build_async_client()
        except ValueError:
            pass
        return self

    def _init_responses_delegate(self) -> None:
        """Create an OpenAICompletion delegate for the Azure OpenAI Responses API.

        The Azure OpenAI Responses API uses the standard OpenAI Python SDK
        with a base_url pointing to the Azure resource's /openai/v1/ endpoint.
        """
        from crewai.llms.providers.openai.completion import OpenAICompletion

        base_url = self._get_responses_base_url()

        self.api_key = (
            _without_placeholder(self.api_key)
            or _without_placeholder(os.getenv("AZURE_API_KEY"))
            or None
        )
        if self.api_key is None and not _without_placeholder(
            os.getenv("OPENAI_API_KEY")
        ):
            # The delegate is a plain OpenAI client, so azure-identity cannot
            # authenticate it. Without a key it reads OPENAI_API_KEY, kept for
            # existing setups; when that is unset too, name the Azure variable.
            raise MissingAPIKeyError("AZURE_API_KEY", self.model)

        delegate_kwargs: dict[str, Any] = {
            "model": self.model,
            "api_key": self.api_key,
            "base_url": base_url,
            "api": "responses",
            "provider": "openai",
            "stream": self.stream,
        }

        if self.temperature is not None:
            delegate_kwargs["temperature"] = self.temperature
        if self.top_p is not None:
            delegate_kwargs["top_p"] = self.top_p
        if self.max_tokens is not None:
            delegate_kwargs["max_tokens"] = self.max_tokens
        if self.max_completion_tokens is not None:
            delegate_kwargs["max_completion_tokens"] = self.max_completion_tokens
        if self.stop:
            delegate_kwargs["stop"] = self.stop
        if self.timeout is not None:
            delegate_kwargs["timeout"] = self.timeout
        if self.max_retries != 2:
            delegate_kwargs["max_retries"] = self.max_retries
        if self.reasoning_effort is not None:
            delegate_kwargs["reasoning_effort"] = self.reasoning_effort
        if self.instructions is not None:
            delegate_kwargs["instructions"] = self.instructions
        if self.store is not None:
            delegate_kwargs["store"] = self.store
        if self.previous_response_id is not None:
            delegate_kwargs["previous_response_id"] = self.previous_response_id
        if self.include is not None:
            delegate_kwargs["include"] = self.include
        if self.builtin_tools is not None:
            delegate_kwargs["builtin_tools"] = self.builtin_tools
        if self.parse_tool_outputs:
            delegate_kwargs["parse_tool_outputs"] = self.parse_tool_outputs
        if self.auto_chain:
            delegate_kwargs["auto_chain"] = self.auto_chain
        if self.auto_chain_reasoning:
            delegate_kwargs["auto_chain_reasoning"] = self.auto_chain_reasoning
        if self.response_format is not None:
            delegate_kwargs["response_format"] = self.response_format
        if self.additional_params:
            delegate_kwargs["additional_params"] = self.additional_params

        self._responses_delegate = OpenAICompletion(**delegate_kwargs)

    def _get_responses_delegate(self) -> Any:
        if self._responses_delegate is None:
            self._init_responses_delegate()
        return self._responses_delegate

    def get_input_tokens_count(
        self,
        messages: str | list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
        response_model: type[BaseModel] | None = None,
    ) -> int:
        """Estimate input tokens until Azure offers a count endpoint."""
        return super().get_input_tokens_count(messages, tools, response_model)

    def _get_responses_base_url(self) -> str:
        """Construct the base URL for the Azure OpenAI Responses API.

        Extracts the scheme and host from the configured endpoint and appends
        the ``/openai/v1/`` path required by the Azure OpenAI Responses API.

        Returns:
            The Responses API base URL, e.g.
            ``https://myresource.openai.azure.com/openai/v1/``
        """
        if not self.endpoint:
            raise ValueError("Azure endpoint is required for Responses API")
        parsed = urlparse(self.endpoint)
        base = f"{parsed.scheme}://{parsed.netloc}"
        return f"{base}/openai/v1/"

    def _build_sync_client(self) -> Any:
        return ChatCompletionsClient(**self._make_client_kwargs())

    def _build_async_client(self) -> Any:
        return AsyncChatCompletionsClient(**self._make_client_kwargs())

    def _make_client_kwargs(self) -> dict[str, Any]:
        # Re-read env vars so that a deferred build can pick up credentials
        # that weren't set at instantiation time (e.g. LLM constructed at
        # module import before deployment env vars were injected).
        self.api_key = _without_placeholder(self.api_key)
        if not self.api_key:
            self.api_key = _without_placeholder(os.getenv("AZURE_API_KEY"))
        if not self.endpoint:
            endpoint = (
                os.getenv("AZURE_ENDPOINT")
                or os.getenv("AZURE_OPENAI_ENDPOINT")
                or os.getenv("AZURE_API_BASE")
            )
            if endpoint:
                self.endpoint = AzureCompletion._validate_and_fix_endpoint(
                    endpoint, self.model
                )
                # Recompute the routing flag now that the endpoint is known —
                # _prepare_completion_params uses it to decide whether to
                # include `model` in the request body (Azure OpenAI endpoints
                # embed the deployment name in the URL and reject it).
                self.is_azure_openai_endpoint = (
                    AzureCompletion._is_azure_openai_endpoint(self.endpoint)
                )

        if not self.endpoint:
            raise ValueError(
                "Azure endpoint is required. Set AZURE_ENDPOINT environment "
                "variable or pass endpoint parameter."
            )
        if self.credential_scopes is None:
            self.credential_scopes = AzureCompletion._credential_scopes_from_env()

        client_kwargs: dict[str, Any] = {
            "endpoint": self.endpoint,
            "credential": self._resolve_credential(),
        }
        if self.api_version:
            client_kwargs["api_version"] = self.api_version
        if self.credential_scopes:
            client_kwargs["credential_scopes"] = self.credential_scopes
        return client_kwargs

    def _resolve_credential(self) -> Any:
        """Return an Azure credential, preferring the API key when set.

        Without an API key, fall back to ``DefaultAzureCredential`` from
        ``azure-identity``. That chain auto-detects the standard keyless
        paths the customer's environment may provide — OIDC Workload
        Identity Federation (``AZURE_FEDERATED_TOKEN_FILE`` +
        ``AZURE_TENANT_ID`` + ``AZURE_CLIENT_ID``), Managed Identity on
        AKS/Azure VMs, environment-configured service principals, and
        developer tools like the Azure CLI. Installing ``azure-identity``
        is what enables these paths; without it we raise the existing
        API-key error.
        """
        if self.api_key:
            return AzureKeyCredential(self.api_key)

        try:
            from azure.identity import DefaultAzureCredential
        except ImportError:
            raise MissingAPIKeyError(
                "AZURE_API_KEY",
                self.model,
                alternative="For keyless auth instead, install azure-identity: "
                'uv add "crewai[azure-ai-inference]"',
            ) from None

        return DefaultAzureCredential()

    def _get_sync_client(self) -> Any:
        if self._client is None:
            self._client = self._build_sync_client()
        return self._client

    def _get_async_client(self) -> Any:
        if self._async_client is None:
            self._async_client = self._build_async_client()
        return self._async_client

    def to_config_dict(self) -> dict[str, Any]:
        """Extend base config with Azure-specific fields."""
        config = super().to_config_dict()
        if self.endpoint:
            config["endpoint"] = self.endpoint
        if self.api_version and self.api_version != "2024-06-01":
            config["api_version"] = self.api_version
        if self.timeout is not None:
            config["timeout"] = self.timeout
        if self.max_retries != 2:
            config["max_retries"] = self.max_retries
        if self.top_p is not None:
            config["top_p"] = self.top_p
        if self.frequency_penalty is not None:
            config["frequency_penalty"] = self.frequency_penalty
        if self.presence_penalty is not None:
            config["presence_penalty"] = self.presence_penalty
        if self.max_tokens is not None:
            config["max_tokens"] = self.max_tokens
        if self.api != "completions":
            config["api"] = self.api
        if self.reasoning_effort is not None:
            config["reasoning_effort"] = self.reasoning_effort
        if self.instructions is not None:
            config["instructions"] = self.instructions
        if self.store is not None:
            config["store"] = self.store
        if self.max_completion_tokens is not None:
            config["max_completion_tokens"] = self.max_completion_tokens
        if self.credential_scopes:
            config["credential_scopes"] = self.credential_scopes
        return config

    @staticmethod
    def _validate_and_fix_endpoint(endpoint: str, model: str) -> str:
        """Validate and fix Azure endpoint URL format.

        Azure OpenAI endpoints should be in the format:
        https://<resource-name>.openai.azure.com/openai/deployments/<deployment-name>

        Args:
            endpoint: The endpoint URL
            model: The model/deployment name

        Returns:
            Validated and potentially corrected endpoint URL
        """
        ep_host = urlparse(endpoint).hostname or ""
        is_azure_openai = ep_host == "openai.azure.com" or ep_host.endswith(
            ".openai.azure.com"
        )
        if is_azure_openai and "/openai/deployments/" not in endpoint:
            endpoint = endpoint.rstrip("/")

            if not endpoint.endswith("/openai/deployments"):
                deployment_name = model.replace("azure/", "")
                endpoint = f"{endpoint}/openai/deployments/{deployment_name}"
                logging.info(f"Constructed Azure OpenAI endpoint URL: {endpoint}")

        return endpoint

    def _handle_api_error(
        self,
        error: Exception,
        from_task: Any | None = None,
        from_agent: Any | None = None,
    ) -> None:
        """Handle API errors with appropriate logging and events.

        Args:
            error: The exception that occurred
            from_task: Task that initiated the call
            from_agent: Agent that initiated the call

        Raises:
            The original exception after logging and emitting events
        """
        if isinstance(error, HttpResponseError):
            if error.status_code == 401:
                error_msg = "Azure authentication failed. Check your API key."
            elif error.status_code == 404:
                error_msg = (
                    f"Azure endpoint not found. Check endpoint URL: {self.endpoint}"
                )
            elif error.status_code == 429:
                error_msg = "Azure API rate limit exceeded. Please retry later."
            else:
                error_msg = (
                    f"Azure API HTTP error: {error.status_code} - {error.message}"
                )
        else:
            error_msg = f"Azure API call failed: {error!s}"

        logging.error(error_msg)
        self._emit_call_failed_event(
            error=error_msg, from_task=from_task, from_agent=from_agent
        )
        raise error

    def _handle_completion_error(
        self,
        error: Exception,
        from_task: Any | None = None,
        from_agent: Any | None = None,
    ) -> None:
        """Handle completion-specific errors including context length checks.

        Args:
            error: The exception that occurred
            from_task: Task that initiated the call
            from_agent: Agent that initiated the call

        Raises:
            LLMContextLengthExceededError if context window exceeded, otherwise the original exception
        """
        if is_context_length_exceeded(error):
            logging.error(f"Context window exceeded: {error}")
            raise LLMContextLengthExceededError(str(error)) from error

        error_msg = f"Azure API call failed: {error!s}"
        logging.error(error_msg)
        self._emit_call_failed_event(
            error=error_msg, from_task=from_task, from_agent=from_agent
        )
        raise error

    def call(
        self,
        messages: str | list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
        callbacks: list[Any] | None = None,
        available_functions: dict[str, Any] | None = None,
        from_task: Any | None = None,
        from_agent: Any | None = None,
        response_model: type[BaseModel] | None = None,
    ) -> str | Any:
        """Call Azure AI Inference API.

        Args:
            messages: Input messages
            tools: List of tool/function definitions
            callbacks: Callback functions (not used in native implementation)
            available_functions: Available functions for tool calling
            from_task: Task that initiated the call
            from_agent: Agent that initiated the call
            response_model: Response model

        Returns:
            Completion response or tool call result
        """
        if self.api == "responses":
            delegate = self._get_responses_delegate()
            with call_stream_override(delegate, bool(self._effective_stream())):
                return delegate.call(
                    messages=messages,
                    tools=tools,
                    callbacks=callbacks,
                    available_functions=available_functions,
                    from_task=from_task,
                    from_agent=from_agent,
                    response_model=response_model,
                )

        with llm_call_context():
            try:
                self._emit_call_started_event(
                    messages=messages,
                    tools=tools,
                    callbacks=callbacks,
                    available_functions=available_functions,
                    from_task=from_task,
                    from_agent=from_agent,
                )

                effective_response_model = response_model or self.response_format

                formatted_messages = self._format_messages_for_azure(messages)

                self._invoke_before_llm_call_hooks(formatted_messages, from_agent)

                completion_params = self._prepare_completion_params(
                    formatted_messages, tools, effective_response_model
                )

                if self._effective_stream():
                    return self._handle_streaming_completion(
                        completion_params,
                        available_functions,
                        from_task,
                        from_agent,
                        effective_response_model,
                    )

                return self._handle_completion(
                    completion_params,
                    available_functions,
                    from_task,
                    from_agent,
                    effective_response_model,
                )

            except (HookAborted, LLMCallBlockedError) as e:
                self._emit_call_denied_event(e, from_task, from_agent)
                raise
            except Exception as e:
                return self._handle_api_error(e, from_task, from_agent)  # type: ignore[func-returns-value]

    async def acall(  # type: ignore[return]
        self,
        messages: str | list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
        callbacks: list[Any] | None = None,
        available_functions: dict[str, Any] | None = None,
        from_task: Any | None = None,
        from_agent: Any | None = None,
        response_model: type[BaseModel] | None = None,
    ) -> str | Any:
        """Call Azure AI Inference API asynchronously.

        Args:
            messages: Input messages
            tools: List of tool/function definitions
            callbacks: Callback functions (not used in native implementation)
            available_functions: Available functions for tool calling
            from_task: Task that initiated the call
            from_agent: Agent that initiated the call
            response_model: Pydantic model for structured output

        Returns:
            Completion response or tool call result
        """
        if self.api == "responses":
            delegate = self._get_responses_delegate()
            with call_stream_override(delegate, bool(self._effective_stream())):
                return await delegate.acall(
                    messages=messages,
                    tools=tools,
                    callbacks=callbacks,
                    available_functions=available_functions,
                    from_task=from_task,
                    from_agent=from_agent,
                    response_model=response_model,
                )

        with llm_call_context():
            try:
                self._emit_call_started_event(
                    messages=messages,
                    tools=tools,
                    callbacks=callbacks,
                    available_functions=available_functions,
                    from_task=from_task,
                    from_agent=from_agent,
                )

                effective_response_model = response_model or self.response_format

                formatted_messages = self._format_messages_for_azure(messages)

                self._invoke_before_llm_call_hooks(formatted_messages, from_agent)

                completion_params = self._prepare_completion_params(
                    formatted_messages, tools, effective_response_model
                )

                if self._effective_stream():
                    return await self._ahandle_streaming_completion(
                        completion_params,
                        available_functions,
                        from_task,
                        from_agent,
                        effective_response_model,
                    )

                return await self._ahandle_completion(
                    completion_params,
                    available_functions,
                    from_task,
                    from_agent,
                    effective_response_model,
                )

            except (HookAborted, LLMCallBlockedError) as e:
                self._emit_call_denied_event(e, from_task, from_agent)
                raise
            except Exception as e:
                self._handle_api_error(e, from_task, from_agent)

    def _prepare_completion_params(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
        response_model: type[BaseModel] | None = None,
    ) -> AzureCompletionParams:
        """Prepare parameters for Azure AI Inference chat completion.

        Args:
            messages: Formatted messages for Azure
            tools: Tool definitions
            response_model: Pydantic model for structured output

        Returns:
            Parameters dictionary for Azure API
        """
        params: AzureCompletionParams = {
            "messages": messages,
            "stream": bool(self._effective_stream()),
        }

        model_extras: dict[str, Any] = {}
        if self._effective_stream():
            model_extras["stream_options"] = {"include_usage": True}

        if response_model and self.is_openai_model:
            model_description = generate_model_description(response_model)
            json_schema_info = model_description["json_schema"]
            json_schema_name = json_schema_info["name"]

            params["response_format"] = JsonSchemaFormat(
                name=json_schema_name,
                schema=json_schema_info["schema"],
                description=f"Schema for {json_schema_name}",
                strict=json_schema_info["strict"],
            )

        # Azure OpenAI endpoints embed deployment name in URL and reject model in body
        if not self.is_azure_openai_endpoint:
            params["model"] = self.model

        if self.temperature is not None:
            params["temperature"] = self.temperature
        if self.top_p is not None:
            params["top_p"] = self.top_p
        if self.frequency_penalty is not None:
            params["frequency_penalty"] = self.frequency_penalty
        if self.presence_penalty is not None:
            params["presence_penalty"] = self.presence_penalty
        if self.max_tokens is not None:
            params["max_tokens"] = self.max_tokens
        stops = self.stop_sequences
        if stops and self.supports_stop_words():
            params["stop"] = stops

        if tools and self.is_openai_model:
            params["tools"] = self._convert_tools_for_interference(tools)
            params["tool_choice"] = "auto"

        prompt_cache_key = self.additional_params.get("prompt_cache_key")
        if prompt_cache_key:
            model_extras["prompt_cache_key"] = prompt_cache_key

        if model_extras:
            params["model_extras"] = model_extras

        additional_params = self.additional_params
        additional_drop_params = additional_params.get("additional_drop_params")
        drop_params = additional_params.get("drop_params")

        if drop_params and isinstance(additional_drop_params, list):
            for drop_param in additional_drop_params:
                if isinstance(drop_param, str):
                    params.pop(drop_param, None)  # type: ignore[misc]

        return params

    def _convert_tools_for_interference(  # type: ignore[override]
        self, tools: list[dict[str, Any]]
    ) -> list[ChatCompletionsToolDefinition]:
        """Convert CrewAI tool format to Azure OpenAI function calling format.

        Args:
            tools: List of CrewAI tool definitions

        Returns:
            List of Azure ChatCompletionsToolDefinition objects
        """
        from crewai.llms.providers.utils.common import safe_tool_conversion

        azure_tools: list[ChatCompletionsToolDefinition] = []

        for tool in tools:
            name, description, parameters = safe_tool_conversion(tool, "Azure")

            function_def = FunctionDefinition(
                name=name,
                description=description,
                parameters=parameters
                if isinstance(parameters, dict)
                else dict(parameters)
                if parameters
                else None,
            )

            tool_def = ChatCompletionsToolDefinition(function=function_def)

            azure_tools.append(tool_def)

        return azure_tools

    def _format_messages_for_azure(
        self, messages: str | list[LLMMessage]
    ) -> list[LLMMessage]:
        """Format messages for Azure AI Inference API.

        Args:
            messages: Input messages

        Returns:
            List of dict objects with 'role' and 'content' keys
        """
        base_formatted = super()._format_messages(messages)

        azure_messages: list[LLMMessage] = []

        for message in base_formatted:
            role = message.get("role", "user")
            # Azure requires string content; coerce None to ""
            content = message.get("content") or ""

            if role == "tool":
                tool_call_id = message.get("tool_call_id", "")
                if not tool_call_id:
                    raise ValueError("Tool message missing required tool_call_id")
                azure_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": content,
                    }
                )
            elif role == "assistant" and message.get("tool_calls"):
                tool_calls = message.get("tool_calls", [])
                azure_msg: LLMMessage = {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": tool_calls,
                }
                azure_messages.append(azure_msg)
            else:
                azure_messages.append({"role": role, "content": content})

        return azure_messages

    def _validate_and_emit_structured_output(
        self,
        content: str,
        response_model: type[BaseModel],
        params: AzureCompletionParams,
        from_task: Any | None = None,
        from_agent: Any | None = None,
        usage: dict[str, Any] | None = None,
        finish_reason: str | None = None,
        response_id: str | None = None,
    ) -> BaseModel:
        """Validate content against response model and emit completion event.

        Args:
            content: Response content to validate
            response_model: Pydantic model for validation
            params: Completion parameters containing messages
            from_task: Task that initiated the call
            from_agent: Agent that initiated the call
            finish_reason: Raw provider finish reason.
            response_id: Raw provider response id.

        Returns:
            Validated Pydantic model instance

        Raises:
            ValueError: If validation fails
        """
        try:
            structured_data = response_model.model_validate_json(content)

            self._emit_call_completed_event(
                response=structured_data.model_dump_json(),
                call_type=LLMCallType.LLM_CALL,
                from_task=from_task,
                from_agent=from_agent,
                messages=params["messages"],
                usage=usage,
                finish_reason=finish_reason,
                response_id=response_id,
            )

            return structured_data
        except Exception as e:
            error_msg = f"Failed to validate structured output with model {response_model.__name__}: {e}"
            logging.error(error_msg)
            raise ValueError(error_msg) from e

    @staticmethod
    def _extract_first_tool_call(
        tool_calls: list[Any],
    ) -> tuple[str, dict[str, Any]] | None:
        """Extract the name and parsed JSON arguments of the first function tool call."""
        tool_call = tool_calls[0]
        if not isinstance(tool_call, ChatCompletionsToolCall):
            return None
        function_name = tool_call.function.name
        try:
            function_args = json.loads(tool_call.function.arguments)
        except json.JSONDecodeError as e:
            logging.error(f"Failed to parse tool arguments: {e}")
            function_args = {}
        return function_name, function_args

    def _finalize_completion_message(
        self,
        content: str,
        params: AzureCompletionParams,
        from_task: Any | None,
        from_agent: Any | None,
        response_model: type[BaseModel] | None,
        usage: dict[str, Any] | None,
        finish_reason: str | None,
        response_id: str | None,
    ) -> str | Any:
        """Validate structured output or emit completion events and hooks for text."""
        if response_model and self.is_openai_model:
            return self._validate_and_emit_structured_output(
                content=content,
                response_model=response_model,
                params=params,
                from_task=from_task,
                from_agent=from_agent,
                usage=usage,
                finish_reason=finish_reason,
                response_id=response_id,
            )

        content = self._apply_stop_words(content)

        self._emit_call_completed_event(
            response=content,
            call_type=LLMCallType.LLM_CALL,
            from_task=from_task,
            from_agent=from_agent,
            messages=params["messages"],
            usage=usage,
            finish_reason=finish_reason,
            response_id=response_id,
        )

        return self._invoke_after_llm_call_hooks(
            params["messages"], content, from_agent
        )

    def _process_completion_response(
        self,
        response: ChatCompletions,
        params: AzureCompletionParams,
        available_functions: dict[str, Any] | None = None,
        from_task: Any | None = None,
        from_agent: Any | None = None,
        response_model: type[BaseModel] | None = None,
    ) -> str | Any:
        """Process completion response with usage tracking, tool execution, and events.

        Args:
            response: Chat completion response from Azure API
            params: Completion parameters containing messages
            available_functions: Available functions for tool calling
            from_task: Task that initiated the call
            from_agent: Agent that initiated the call
            response_model: Pydantic model for structured output

        Returns:
            Response content or structured output
        """
        if not response.choices:
            raise ValueError("No choices returned from Azure API")

        choice = response.choices[0]
        message = choice.message

        usage = self._extract_azure_token_usage(response)
        self._track_token_usage_internal(usage)

        finish_reason, response_id = self._extract_finish_reason_and_id(response)

        # Without available_functions, return tool_calls so the caller (executor) handles execution
        if message.tool_calls and not available_functions:
            self._emit_call_completed_event(
                response=list(message.tool_calls),
                call_type=LLMCallType.TOOL_CALL,
                from_task=from_task,
                from_agent=from_agent,
                messages=params["messages"],
                usage=usage,
                finish_reason=finish_reason,
                response_id=response_id,
            )
            return list(message.tool_calls)

        if message.tool_calls and available_functions:
            extracted = self._extract_first_tool_call(message.tool_calls)
            if extracted is not None:
                function_name, function_args = extracted
                result = self._handle_tool_execution(
                    function_name=function_name,
                    function_args=function_args,
                    available_functions=available_functions,
                    from_task=from_task,
                    from_agent=from_agent,
                )

                if result is not None:
                    return result

        return self._finalize_completion_message(
            content=message.content or "",
            params=params,
            from_task=from_task,
            from_agent=from_agent,
            response_model=response_model,
            usage=usage,
            finish_reason=finish_reason,
            response_id=response_id,
        )

    async def _aprocess_completion_response(
        self,
        response: ChatCompletions,
        params: AzureCompletionParams,
        available_functions: dict[str, Any] | None = None,
        from_task: Any | None = None,
        from_agent: Any | None = None,
        response_model: type[BaseModel] | None = None,
    ) -> str | Any:
        """Async counterpart of ``_process_completion_response``."""
        if not response.choices:
            raise ValueError("No choices returned from Azure API")

        choice = response.choices[0]
        message = choice.message

        usage = self._extract_azure_token_usage(response)
        self._track_token_usage_internal(usage)

        finish_reason, response_id = self._extract_finish_reason_and_id(response)

        if message.tool_calls and not available_functions:
            self._emit_call_completed_event(
                response=list(message.tool_calls),
                call_type=LLMCallType.TOOL_CALL,
                from_task=from_task,
                from_agent=from_agent,
                messages=params["messages"],
                usage=usage,
                finish_reason=finish_reason,
                response_id=response_id,
            )
            return list(message.tool_calls)

        if message.tool_calls and available_functions:
            extracted = self._extract_first_tool_call(message.tool_calls)
            if extracted is not None:
                function_name, function_args = extracted
                result = await self._ahandle_tool_execution(
                    function_name=function_name,
                    function_args=function_args,
                    available_functions=available_functions,
                    from_task=from_task,
                    from_agent=from_agent,
                )

                if result is not None:
                    return result

        return self._finalize_completion_message(
            content=message.content or "",
            params=params,
            from_task=from_task,
            from_agent=from_agent,
            response_model=response_model,
            usage=usage,
            finish_reason=finish_reason,
            response_id=response_id,
        )

    def _handle_completion(
        self,
        params: AzureCompletionParams,
        available_functions: dict[str, Any] | None = None,
        from_task: Any | None = None,
        from_agent: Any | None = None,
        response_model: type[BaseModel] | None = None,
    ) -> str | Any:
        """Handle non-streaming chat completion."""
        try:
            response: ChatCompletions = self._get_sync_client().complete(**params)
            return self._process_completion_response(
                response=response,
                params=params,
                available_functions=available_functions,
                from_task=from_task,
                from_agent=from_agent,
                response_model=response_model,
            )
        except Exception as e:
            return self._handle_completion_error(e, from_task, from_agent)  # type: ignore[func-returns-value]

    def _process_streaming_update(
        self,
        update: StreamingChatCompletionsUpdate,
        full_response: str,
        tool_calls: dict[int, dict[str, Any]],
        from_task: Any | None = None,
        from_agent: Any | None = None,
    ) -> str:
        """Process a single streaming update chunk.

        Args:
            update: Streaming update from Azure API
            full_response: Accumulated response content
            tool_calls: Dictionary of accumulated tool calls
            from_task: Task that initiated the call
            from_agent: Agent that initiated the call

        Returns:
            Updated full_response string
        """
        if update.choices:
            choice = update.choices[0]
            response_id = update.id if hasattr(update, "id") else None
            if choice.delta and choice.delta.content:
                content_delta = choice.delta.content
                full_response += content_delta
                self._emit_stream_chunk_event(
                    chunk=content_delta,
                    from_task=from_task,
                    from_agent=from_agent,
                    response_id=response_id,
                )

            if choice.delta and choice.delta.tool_calls:
                for idx, tool_call in enumerate(choice.delta.tool_calls):
                    tool_index = tool_call.get("index")
                    if tool_index is None:
                        tool_index = idx

                    if tool_index not in tool_calls:
                        tool_calls[tool_index] = {
                            "id": tool_call.id,
                            "name": "",
                            "arguments": "",
                        }
                    elif tool_call.id and not tool_calls[tool_index]["id"]:
                        tool_calls[tool_index]["id"] = tool_call.id

                    if tool_call.function and tool_call.function.name:
                        tool_calls[tool_index]["name"] = tool_call.function.name
                    if tool_call.function and tool_call.function.arguments:
                        tool_calls[tool_index]["arguments"] += (
                            tool_call.function.arguments
                        )

                    self._emit_stream_chunk_event(
                        chunk=tool_call.function.arguments
                        if tool_call.function and tool_call.function.arguments
                        else "",
                        from_task=from_task,
                        from_agent=from_agent,
                        tool_call={
                            "id": tool_calls[tool_index]["id"],
                            "function": {
                                "name": tool_calls[tool_index]["name"],
                                "arguments": tool_calls[tool_index]["arguments"],
                            },
                            "type": "function",
                            "index": tool_index,
                        },
                        call_type=LLMCallType.TOOL_CALL,
                        response_id=response_id,
                    )

        return full_response

    @staticmethod
    def _parse_streamed_tool_calls(
        tool_calls: dict[int, dict[str, Any]],
    ) -> list[tuple[str, dict[str, Any]]]:
        """Parse accumulated streamed tool calls into ``(name, args)`` pairs."""
        parsed: list[tuple[str, dict[str, Any]]] = []
        for call_data in tool_calls.values():
            function_name = call_data["name"]
            try:
                function_args = json.loads(call_data["arguments"])
            except json.JSONDecodeError as e:
                logging.error(f"Failed to parse streamed tool arguments: {e}")
                continue
            parsed.append((function_name, function_args))
        return parsed

    def _emit_unexecuted_streamed_tool_calls(
        self,
        tool_calls: dict[int, dict[str, Any]],
        usage_data: dict[str, Any] | None,
        params: AzureCompletionParams,
        from_task: Any | None,
        from_agent: Any | None,
        finish_reason: str | None,
        response_id: str | None,
    ) -> list[dict[str, Any]]:
        """Format accumulated streamed tool calls and emit completion event."""
        formatted_tool_calls = [
            {
                "id": call_data.get("id") or generate_tool_call_id(),
                "type": "function",
                "function": {
                    "name": call_data["name"],
                    "arguments": call_data["arguments"],
                },
            }
            for call_data in tool_calls.values()
        ]
        self._emit_call_completed_event(
            response=formatted_tool_calls,
            call_type=LLMCallType.TOOL_CALL,
            from_task=from_task,
            from_agent=from_agent,
            messages=params["messages"],
            usage=usage_data,
            finish_reason=finish_reason,
            response_id=response_id,
        )
        return formatted_tool_calls

    def _finalize_streaming_text(
        self,
        full_response: str,
        usage_data: dict[str, Any] | None,
        params: AzureCompletionParams,
        from_task: Any | None,
        from_agent: Any | None,
        finish_reason: str | None,
        response_id: str | None,
    ) -> str:
        """Apply stop words, emit completion event, and invoke after-LLM hooks."""
        full_response = self._apply_stop_words(full_response)

        self._emit_call_completed_event(
            response=full_response,
            call_type=LLMCallType.LLM_CALL,
            from_task=from_task,
            from_agent=from_agent,
            messages=params["messages"],
            usage=usage_data,
            finish_reason=finish_reason,
            response_id=response_id,
        )

        return self._invoke_after_llm_call_hooks(
            params["messages"], full_response, from_agent
        )

    def _finalize_streaming_response(
        self,
        full_response: str,
        tool_calls: dict[int, dict[str, Any]],
        usage_data: dict[str, Any] | None,
        params: AzureCompletionParams,
        available_functions: dict[str, Any] | None = None,
        from_task: Any | None = None,
        from_agent: Any | None = None,
        response_model: type[BaseModel] | None = None,
        finish_reason: str | None = None,
        response_id: str | None = None,
    ) -> str | Any:
        """Finalize streaming response with usage tracking, tool execution, and events.

        Args:
            full_response: The complete streamed response content
            tool_calls: Dictionary of tool calls accumulated during streaming
            usage_data: Token usage data from the stream, or None if unavailable
            params: Completion parameters containing messages
            available_functions: Available functions for tool calling
            from_task: Task that initiated the call
            from_agent: Agent that initiated the call
            response_model: Pydantic model for structured output validation

        Returns:
            Final response content after processing, or structured output
        """
        if usage_data:
            self._track_token_usage_internal(usage_data)

        # Handle structured output validation
        if response_model and self.is_openai_model:
            return self._validate_and_emit_structured_output(
                content=full_response,
                response_model=response_model,
                params=params,
                from_task=from_task,
                from_agent=from_agent,
                usage=usage_data,
                finish_reason=finish_reason,
                response_id=response_id,
            )

        # Without available_functions, return tool calls in OpenAI-compatible format for the executor
        if tool_calls and not available_functions:
            return self._emit_unexecuted_streamed_tool_calls(
                tool_calls=tool_calls,
                usage_data=usage_data,
                params=params,
                from_task=from_task,
                from_agent=from_agent,
                finish_reason=finish_reason,
                response_id=response_id,
            )

        if tool_calls and available_functions:
            for function_name, function_args in self._parse_streamed_tool_calls(
                tool_calls
            ):
                result = self._handle_tool_execution(
                    function_name=function_name,
                    function_args=function_args,
                    available_functions=available_functions,
                    from_task=from_task,
                    from_agent=from_agent,
                )

                if result is not None:
                    return result

        return self._finalize_streaming_text(
            full_response=full_response,
            usage_data=usage_data,
            params=params,
            from_task=from_task,
            from_agent=from_agent,
            finish_reason=finish_reason,
            response_id=response_id,
        )

    async def _afinalize_streaming_response(
        self,
        full_response: str,
        tool_calls: dict[int, dict[str, Any]],
        usage_data: dict[str, Any] | None,
        params: AzureCompletionParams,
        available_functions: dict[str, Any] | None = None,
        from_task: Any | None = None,
        from_agent: Any | None = None,
        response_model: type[BaseModel] | None = None,
        finish_reason: str | None = None,
        response_id: str | None = None,
    ) -> str | Any:
        """Async counterpart of ``_finalize_streaming_response``."""
        if usage_data:
            self._track_token_usage_internal(usage_data)

        if response_model and self.is_openai_model:
            return self._validate_and_emit_structured_output(
                content=full_response,
                response_model=response_model,
                params=params,
                from_task=from_task,
                from_agent=from_agent,
                usage=usage_data,
                finish_reason=finish_reason,
                response_id=response_id,
            )

        if tool_calls and not available_functions:
            return self._emit_unexecuted_streamed_tool_calls(
                tool_calls=tool_calls,
                usage_data=usage_data,
                params=params,
                from_task=from_task,
                from_agent=from_agent,
                finish_reason=finish_reason,
                response_id=response_id,
            )

        if tool_calls and available_functions:
            for function_name, function_args in self._parse_streamed_tool_calls(
                tool_calls
            ):
                result = await self._ahandle_tool_execution(
                    function_name=function_name,
                    function_args=function_args,
                    available_functions=available_functions,
                    from_task=from_task,
                    from_agent=from_agent,
                )

                if result is not None:
                    return result

        return self._finalize_streaming_text(
            full_response=full_response,
            usage_data=usage_data,
            params=params,
            from_task=from_task,
            from_agent=from_agent,
            finish_reason=finish_reason,
            response_id=response_id,
        )

    def _handle_streaming_completion(
        self,
        params: AzureCompletionParams,
        available_functions: dict[str, Any] | None = None,
        from_task: Any | None = None,
        from_agent: Any | None = None,
        response_model: type[BaseModel] | None = None,
    ) -> str | Any:
        """Handle streaming chat completion."""
        full_response = ""
        tool_calls: dict[int, dict[str, Any]] = {}

        usage_data: dict[str, Any] | None = None
        stream_finish_reason: str | None = None
        stream_response_id: str | None = None
        for update in self._get_sync_client().complete(**params):
            if isinstance(update, StreamingChatCompletionsUpdate):
                chunk_finish, chunk_id = self._extract_finish_reason_and_id(update)
                if chunk_finish:
                    stream_finish_reason = chunk_finish
                if chunk_id:
                    stream_response_id = chunk_id

                if update.usage:
                    # Usage can ride on a chunk that still has a delta (vLLM
                    # sends it on every chunk with continuous_usage_stats):
                    # keep the delta.
                    usage = update.usage
                    usage_data = {
                        "prompt_tokens": usage.prompt_tokens,
                        "completion_tokens": usage.completion_tokens,
                        "total_tokens": usage.total_tokens,
                    }

                full_response = self._process_streaming_update(
                    update=update,
                    full_response=full_response,
                    tool_calls=tool_calls,
                    from_task=from_task,
                    from_agent=from_agent,
                )

        return self._finalize_streaming_response(
            full_response=full_response,
            tool_calls=tool_calls,
            usage_data=usage_data,
            params=params,
            available_functions=available_functions,
            from_task=from_task,
            from_agent=from_agent,
            response_model=response_model,
            finish_reason=stream_finish_reason,
            response_id=stream_response_id,
        )

    async def _ahandle_completion(
        self,
        params: AzureCompletionParams,
        available_functions: dict[str, Any] | None = None,
        from_task: Any | None = None,
        from_agent: Any | None = None,
        response_model: type[BaseModel] | None = None,
    ) -> str | Any:
        """Handle non-streaming chat completion asynchronously."""
        try:
            response: ChatCompletions = await self._get_async_client().complete(
                **params
            )
            return await self._aprocess_completion_response(
                response=response,
                params=params,
                available_functions=available_functions,
                from_task=from_task,
                from_agent=from_agent,
                response_model=response_model,
            )
        except Exception as e:
            return self._handle_completion_error(e, from_task, from_agent)  # type: ignore[func-returns-value]

    async def _ahandle_streaming_completion(
        self,
        params: AzureCompletionParams,
        available_functions: dict[str, Any] | None = None,
        from_task: Any | None = None,
        from_agent: Any | None = None,
        response_model: type[BaseModel] | None = None,
    ) -> str | Any:
        """Handle streaming chat completion asynchronously."""
        full_response = ""
        tool_calls: dict[int, dict[str, Any]] = {}

        usage_data: dict[str, Any] | None = None
        stream_finish_reason: str | None = None
        stream_response_id: str | None = None

        stream = await self._get_async_client().complete(**params)
        async for update in stream:
            if isinstance(update, StreamingChatCompletionsUpdate):
                chunk_finish, chunk_id = self._extract_finish_reason_and_id(update)
                if chunk_finish:
                    stream_finish_reason = chunk_finish
                if chunk_id:
                    stream_response_id = chunk_id

                if hasattr(update, "usage") and update.usage:
                    # A content chunk may carry usage too: keep its delta.
                    usage = update.usage
                    usage_data = {
                        "prompt_tokens": getattr(usage, "prompt_tokens", 0),
                        "completion_tokens": getattr(usage, "completion_tokens", 0),
                        "total_tokens": getattr(usage, "total_tokens", 0),
                    }

                full_response = self._process_streaming_update(
                    update=update,
                    full_response=full_response,
                    tool_calls=tool_calls,
                    from_task=from_task,
                    from_agent=from_agent,
                )

        return await self._afinalize_streaming_response(
            full_response=full_response,
            tool_calls=tool_calls,
            usage_data=usage_data,
            params=params,
            available_functions=available_functions,
            from_task=from_task,
            from_agent=from_agent,
            response_model=response_model,
            finish_reason=stream_finish_reason,
            response_id=stream_response_id,
        )

    def supports_function_calling(self) -> bool:
        """Check if the model supports function calling."""
        return self.is_openai_model

    def supports_stop_words(self) -> bool:
        """Check if the model supports stop words.

        Models using the Responses API (GPT-5 family, o-series reasoning models,
        computer-use-preview) do not support stop sequences.
        See: https://learn.microsoft.com/en-us/azure/ai-foundry/foundry-models/concepts/models-sold-directly-by-azure
        """
        model_lower = self.model.lower() if self.model else ""

        if re.search(r"gpt-[5-9](?!\d)", model_lower):
            return False

        o_series_models = ["o1", "o3", "o4", "o1-mini", "o3-mini", "o4-mini"]

        responses_api_models = ["computer-use-preview"]

        unsupported_stop_models = o_series_models + responses_api_models

        for unsupported in unsupported_stop_models:
            if unsupported in model_lower:
                return False

        return True

    def get_context_window_size(self) -> int:
        """Get the context window size for the model."""
        from crewai.llms.context_window import (
            AZURE_OPENAI_CONTEXT_WINDOWS,
            DEFAULT_CONTEXT_WINDOW_SIZE,
            resolve_context_window_size,
        )

        return resolve_context_window_size(
            self.model,
            AZURE_OPENAI_CONTEXT_WINDOWS,
            default=DEFAULT_CONTEXT_WINDOW_SIZE,
            configured=self.context_window_size,
        )

    def _effective_max_tokens(self) -> int | float | None:
        """Azure reasoning/newer chat models cap via ``max_completion_tokens``."""
        return self.max_tokens or self.max_completion_tokens

    @staticmethod
    def _extract_finish_reason_and_id(
        response_or_update: Any,
    ) -> tuple[str | None, str | None]:
        """Azure ``ChatCompletions`` / ``StreamingChatCompletionsUpdate``
        share the choices-shape; delegate to the shared extractor.
        """
        return extract_choices_finish_reason_and_id(response_or_update)

    @staticmethod
    def _extract_azure_token_usage(response: ChatCompletions) -> dict[str, Any]:
        """Extract token usage and response metadata from Azure response."""
        if hasattr(response, "usage") and response.usage:
            usage = response.usage
            cached_tokens = 0
            prompt_details = getattr(usage, "prompt_tokens_details", None)
            if prompt_details:
                cached_tokens = getattr(prompt_details, "cached_tokens", 0) or 0
            reasoning_tokens = 0
            completion_details = getattr(usage, "completion_tokens_details", None)
            if completion_details:
                reasoning_tokens = (
                    getattr(completion_details, "reasoning_tokens", 0) or 0
                )
            result: dict[str, Any] = {
                "prompt_tokens": getattr(usage, "prompt_tokens", 0),
                "completion_tokens": getattr(usage, "completion_tokens", 0),
                "total_tokens": getattr(usage, "total_tokens", 0),
                "cached_prompt_tokens": cached_tokens,
                "reasoning_tokens": reasoning_tokens,
            }
            return result
        return {"total_tokens": 0}

    @property
    def last_response_id(self) -> str | None:
        """Get the last response ID from Responses API auto-chaining."""
        if self._responses_delegate is not None:
            result: str | None = self._responses_delegate.last_response_id
            return result
        return None

    @property
    def last_reasoning_items(self) -> list[Any] | None:
        """Get the last reasoning items from Responses API auto-chain reasoning."""
        if self._responses_delegate is not None:
            result: list[Any] | None = self._responses_delegate.last_reasoning_items
            return result
        return None

    def reset_chain(self) -> None:
        """Reset the Responses API auto-chain state."""
        if self._responses_delegate is not None:
            self._responses_delegate.reset_chain()

    def reset_reasoning_chain(self) -> None:
        """Reset the Responses API reasoning chain state."""
        if self._responses_delegate is not None:
            self._responses_delegate.reset_reasoning_chain()

    async def aclose(self) -> None:
        """Close the async client and clean up resources.

        This ensures proper cleanup of the underlying aiohttp session
        to avoid unclosed connector warnings. Accesses the cached client
        directly rather than going through `_get_async_client` so a
        cleanup on an uninitialized LLM is a harmless no-op rather than
        a credential-required error.
        """
        if self._async_client is not None and hasattr(self._async_client, "close"):
            await self._async_client.close()

    async def __aenter__(self) -> Self:
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Async context manager exit."""
        await self.aclose()

    def supports_multimodal(self) -> bool:
        """Check if the model supports multimodal inputs.

        Azure OpenAI vision-enabled models include GPT-4o and GPT-4 Turbo with Vision.

        Returns:
            True if the model supports images.
        """
        vision_models = ("gpt-4o", "gpt-4-turbo", "gpt-4-vision", "gpt-4v")
        return any(self.model.lower().startswith(m) for m in vision_models)
