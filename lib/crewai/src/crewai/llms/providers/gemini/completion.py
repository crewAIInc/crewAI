from __future__ import annotations

import base64
import json
import logging
import os
import re
from typing import Any, Literal, cast

from pydantic import BaseModel, Field, PrivateAttr, model_validator

from crewai.events.types.llm_events import LLMCallType
from crewai.hooks.dispatch import HookAborted
from crewai.llms.base_llm import (
    BaseLLM,
    LLMCallBlockedError,
    MissingAPIKeyError,
    _configured_input,
    _without_placeholder,
    llm_call_context,
)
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
    from google import genai
    from google.genai import types
    from google.genai.errors import APIError
    from google.genai.types import GenerateContentResponse
except ImportError:
    raise ImportError(
        'Google Gen AI native provider not available, to install: uv add "crewai[google-genai]"'
    ) from None


STRUCTURED_OUTPUT_TOOL_NAME = "structured_output"


def _resolve_api_key(api_key: str | None) -> str | None:
    """Pick ``api_key``, then ``GOOGLE_API_KEY``, then ``GEMINI_API_KEY``.

    The placeholder is skipped so a leftover one cannot hide a real key further
    down. It is returned only when nothing real is set, so ``_initialize_client``
    can report it instead of letting the SDK read it from the environment.
    """
    candidates = [
        key
        for key in (api_key, os.getenv("GOOGLE_API_KEY"), os.getenv("GEMINI_API_KEY"))
        if key
    ]
    real = [key for key in candidates if _without_placeholder(key)]
    return next(iter(real or candidates), None)


class GeminiCompletion(BaseLLM):
    """Google Gemini native completion implementation.

    This class provides direct integration with the Google Gen AI Python SDK,
    offering native function calling, streaming support, and proper Gemini formatting.
    """

    llm_type: Literal["gemini"] = "gemini"
    model: str = "gemini-2.0-flash-001"
    project: str | None = None
    location: str | None = None
    top_p: float | None = None
    top_k: int | None = None
    max_output_tokens: int | None = None
    stream: bool = False
    safety_settings: dict[str, Any] = Field(default_factory=dict)
    client_params: dict[str, Any] = Field(default_factory=dict)
    interceptor: BaseInterceptor[Any, Any] | None = None
    use_vertexai: bool = False
    response_format: type[BaseModel] | None = None
    thinking_config: Any = None
    tools: list[dict[str, Any]] | None = None
    supports_tools: bool = False
    is_gemini_2_0: bool = False

    _client: Any = PrivateAttr(default=None)

    @model_validator(mode="before")
    @classmethod
    def _normalize_gemini_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data

        if data.get("interceptor") is not None:
            raise NotImplementedError(
                "HTTP interceptors are not yet supported for Google Gemini provider. "
                "Interceptors are currently supported for OpenAI and Anthropic providers only."
            )

        popped = data.pop("stop_sequences", None)
        seqs = popped if popped is not None else (data.get("stop") or [])
        if isinstance(seqs, str):
            seqs = [seqs]
        data["stop"] = seqs

        data["api_key"] = _resolve_api_key(data.get("api_key"))
        data["project"] = data.get("project") or os.getenv("GOOGLE_CLOUD_PROJECT")
        data["location"] = (
            data.get("location") or os.getenv("GOOGLE_CLOUD_LOCATION") or "us-central1"
        )

        use_vx = data.get("use_vertexai")
        if use_vx is None:
            use_vx = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").lower() == "true"
        data["use_vertexai"] = use_vx

        model = data.get("model", "gemini-2.0-flash-001")
        version_match = re.search(r"gemini-(\d+(?:\.\d+)?)", model.lower())
        data["supports_tools"] = bool(
            version_match and float(version_match.group(1)) >= 1.5
        )
        data["is_gemini_2_0"] = bool(
            version_match and float(version_match.group(1)) >= 2.0
        )

        # Auto-enable thinking for gemini-2.5+
        if (
            data.get("thinking_config") is None
            and version_match
            and float(version_match.group(1)) >= 2.5
        ):
            data["thinking_config"] = types.ThinkingConfig(include_thoughts=True)

        return data

    @model_validator(mode="after")
    def _init_client(self) -> GeminiCompletion:
        """Eagerly build the client when credentials resolve, otherwise defer
        so ``LLM(model="gemini/...")`` can be constructed at module import time
        even before deployment env vars are set.
        """
        try:
            self._client = self._initialize_client(self.use_vertexai)
        except ValueError:
            pass
        return self

    def _get_sync_client(self) -> Any:
        if self._client is None:
            # Re-read env vars so a deferred build can pick up credentials
            # that weren't set at instantiation time.
            self.api_key = _resolve_api_key(self.api_key)
            if not self.project:
                self.project = os.getenv("GOOGLE_CLOUD_PROJECT")
            self._client = self._initialize_client(self.use_vertexai)
        return self._client

    def _get_async_client(self) -> Any:
        """Gemini uses a single client for both sync and async calls."""
        return self._get_sync_client()

    def _counts_tokens_remotely(self) -> bool:
        return True

    def _preflight_extra_input(self) -> str | None:
        """The configured response format, sent when a call passes none."""
        return _configured_input(self.response_format)

    def get_input_tokens_count(
        self,
        messages: str | list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
        response_model: type[BaseModel] | None = None,
    ) -> int:
        """Get request input tokens with Gemini's Count Tokens API."""
        formatted_content, system_instruction = self._format_messages_for_gemini(
            messages
        )
        generation_config = self._prepare_generation_config(
            system_instruction, tools, response_model or self.response_format
        )
        config_data = generation_config.model_dump(exclude_none=True)
        client = self._get_sync_client()
        if not getattr(client, "vertexai", False):
            unsupported_context = [
                name
                for name, value in (
                    ("system instructions", config_data.get("system_instruction")),
                    ("tools", config_data.get("tools")),
                    ("structured output", response_model or self.response_format),
                )
                if value is not None
            ]
            if unsupported_context:
                return super().get_input_tokens_count(messages, tools, response_model)
            try:
                response = client.models.count_tokens(
                    model=self.model,
                    contents=formatted_content,
                )
            except Exception:
                return super().get_input_tokens_count(messages, tools, response_model)
            return int(response.total_tokens)

        count_config_params: dict[str, Any] = {
            "system_instruction": config_data.pop("system_instruction", None),
            "tools": config_data.pop("tools", None),
        }
        generation_config_data = {
            key: value
            for key, value in config_data.items()
            if key in types.GenerationConfig.model_fields
        }
        count_config_params["generation_config"] = types.GenerationConfig(
            **generation_config_data
        )
        count_config = types.CountTokensConfig(**count_config_params)
        try:
            response = client.models.count_tokens(
                model=self.model,
                contents=formatted_content,
                config=count_config,
            )
        except Exception:
            return super().get_input_tokens_count(messages, tools, response_model)
        return int(response.total_tokens)

    def to_config_dict(self) -> dict[str, Any]:
        """Extend base config with Gemini/Vertex-specific fields."""
        config = super().to_config_dict()
        if self.project:
            config["project"] = self.project
        if self.location and self.location != "us-central1":
            config["location"] = self.location
        if self.top_p is not None:
            config["top_p"] = self.top_p
        if self.top_k is not None:
            config["top_k"] = self.top_k
        if self.max_output_tokens is not None:
            config["max_output_tokens"] = self.max_output_tokens
        if self.safety_settings:
            config["safety_settings"] = [
                {"category": str(s.category), "threshold": str(s.threshold)}
                if hasattr(s, "category") and hasattr(s, "threshold")
                else s
                for s in self.safety_settings
            ]
        return config

    def _initialize_client(self, use_vertexai: bool = False) -> genai.Client:
        """Initialize the Google Gen AI client with proper parameter handling.

        Args:
            use_vertexai: Whether to use Vertex AI (from environment variable)

        Returns:
            Initialized Google Gen AI Client

        Note:
            Google Gen AI SDK has two distinct endpoints with different auth requirements:
            - Gemini API (generativelanguage.googleapis.com): Supports API key authentication
            - Vertex AI (aiplatform.googleapis.com): Only supports OAuth2/ADC, NO API keys

            When vertexai=True is set, it routes to aiplatform.googleapis.com which rejects
            API keys. Use Gemini API endpoint for API key authentication instead.
        """
        client_params = {}

        if self.client_params:
            client_params.update(self.client_params)

        has_api_key = bool(_without_placeholder(self.api_key))
        has_project = bool(self.project)

        if has_api_key and has_project:
            logging.warning(
                "Both API key and project provided. Using API key authentication. "
                "Project/location parameters are ignored when using API keys. "
                "To use Vertex AI with ADC, remove the api_key parameter."
            )
            has_project = False

        # Vertex AI with ADC (project without API key)
        if (use_vertexai or has_project) and not has_api_key:
            client_params.update(
                {
                    "vertexai": True,
                    "project": self.project,
                    "location": self.location,
                }
            )

        # API key authentication (works with both Gemini API and Vertex AI Express)
        elif has_api_key:
            client_params["api_key"] = self.api_key

            # Vertex AI Express mode: API key + vertexai=True + http_options with api_version="v1"
            # See: https://cloud.google.com/vertex-ai/generative-ai/docs/start/quickstart?usertype=apikey
            if use_vertexai:
                client_params["vertexai"] = True
                client_params["http_options"] = types.HttpOptions(api_version="v1")
            else:
                # This ensures we use the Gemini API (generativelanguage.googleapis.com)
                client_params["vertexai"] = False

            # Clean up project/location (not allowed with API key)
            client_params.pop("project", None)
            client_params.pop("location", None)

        else:
            missing_key = MissingAPIKeyError(
                "GEMINI_API_KEY",
                self.model,
                alternative="For Vertex AI with Application Default Credentials "
                "instead, set GOOGLE_CLOUD_PROJECT and run "
                "`gcloud auth application-default login`.",
            )
            if self.api_key:
                # Only the placeholder gets here; the SDK would read it from the
                # environment again and fail later at the API.
                raise missing_key
            try:
                return genai.Client(**client_params)
            except ValueError as e:
                # The SDK has no dedicated error type for a missing key. Any other
                # ValueError (e.g. invalid http_options) is not one, so keep it.
                if not str(e).startswith("No API key was provided"):
                    raise
                raise missing_key from e
        return genai.Client(**client_params)

    def _get_client_params(self) -> dict[str, Any]:
        """Get client parameters for compatibility with base class.

        Note: This method is kept for compatibility but the Google Gen AI SDK
        uses a different initialization pattern via the Client constructor.
        """
        params = {}

        if (
            hasattr(self, "client")
            and self._client is not None
            and hasattr(self._client, "vertexai")
            and self._client.vertexai
        ):
            # Vertex AI configuration
            params.update(
                {
                    "vertexai": True,
                    "project": self.project,
                    "location": self.location,
                }
            )
            if self.api_key:
                params["api_key"] = self.api_key
        elif self.api_key:
            params["api_key"] = self.api_key

        if self.client_params:
            params.update(self.client_params)

        return params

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
        """Call Google Gemini generate content API.

        Args:
            messages: Input messages for the chat completion
            tools: List of tool/function definitions
            callbacks: Callback functions (not used as token counts are handled by the response)
            available_functions: Available functions for tool calling
            from_task: Task that initiated the call
            from_agent: Agent that initiated the call
            response_model: Response model to use.

        Returns:
            Chat completion response or tool call result
        """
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
                self.tools = tools
                effective_response_model = response_model or self.response_format

                formatted_content, system_instruction = (
                    self._format_messages_for_gemini(messages)
                )

                messages_for_hooks = self._convert_contents_to_dict(formatted_content)

                self._invoke_before_llm_call_hooks(messages_for_hooks, from_agent)

                config = self._prepare_generation_config(
                    system_instruction, tools, effective_response_model
                )

                if self._effective_stream():
                    return self._handle_streaming_completion(
                        formatted_content,
                        config,
                        available_functions,
                        from_task,
                        from_agent,
                        effective_response_model,
                    )

                return self._handle_completion(
                    formatted_content,
                    config,
                    available_functions,
                    from_task,
                    from_agent,
                    effective_response_model,
                )

            except (HookAborted, LLMCallBlockedError) as e:
                self._emit_call_denied_event(e, from_task, from_agent)
                raise
            except APIError as e:
                error_msg = f"Google Gemini API error: {e.code} - {e.message}"
                logging.error(error_msg)
                self._emit_call_failed_event(
                    error=error_msg, from_task=from_task, from_agent=from_agent
                )
                raise
            except Exception as e:
                error_msg = f"Google Gemini API call failed: {e!s}"
                logging.error(error_msg)
                self._emit_call_failed_event(
                    error=error_msg, from_task=from_task, from_agent=from_agent
                )
                raise

    async def acall(
        self,
        messages: str | list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
        callbacks: list[Any] | None = None,
        available_functions: dict[str, Any] | None = None,
        from_task: Any | None = None,
        from_agent: Any | None = None,
        response_model: type[BaseModel] | None = None,
    ) -> str | Any:
        """Async call to Google Gemini generate content API.

        Args:
            messages: Input messages for the chat completion
            tools: List of tool/function definitions
            callbacks: Callback functions (not used as token counts are handled by the response)
            available_functions: Available functions for tool calling
            from_task: Task that initiated the call
            from_agent: Agent that initiated the call
            response_model: Response model to use.

        Returns:
            Chat completion response or tool call result
        """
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
                self.tools = tools
                effective_response_model = response_model or self.response_format

                formatted_content, system_instruction = (
                    self._format_messages_for_gemini(messages)
                )

                messages_for_hooks = self._convert_contents_to_dict(formatted_content)

                self._invoke_before_llm_call_hooks(messages_for_hooks, from_agent)

                config = self._prepare_generation_config(
                    system_instruction, tools, effective_response_model
                )

                if self._effective_stream():
                    return await self._ahandle_streaming_completion(
                        formatted_content,
                        config,
                        available_functions,
                        from_task,
                        from_agent,
                        effective_response_model,
                    )

                return await self._ahandle_completion(
                    formatted_content,
                    config,
                    available_functions,
                    from_task,
                    from_agent,
                    effective_response_model,
                )

            except (HookAborted, LLMCallBlockedError) as e:
                self._emit_call_denied_event(e, from_task, from_agent)
                raise
            except APIError as e:
                error_msg = f"Google Gemini API error: {e.code} - {e.message}"
                logging.error(error_msg)
                self._emit_call_failed_event(
                    error=error_msg, from_task=from_task, from_agent=from_agent
                )
                raise
            except Exception as e:
                error_msg = f"Google Gemini API call failed: {e!s}"
                logging.error(error_msg)
                self._emit_call_failed_event(
                    error=error_msg, from_task=from_task, from_agent=from_agent
                )
                raise

    def _prepare_generation_config(
        self,
        system_instruction: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        response_model: type[BaseModel] | None = None,
    ) -> types.GenerateContentConfig:
        """Prepare generation config for Google Gemini API.

        Args:
            system_instruction: System instruction for the model
            tools: Tool definitions
            response_model: Pydantic model for structured output

        Returns:
            GenerateContentConfig object for Gemini API

        Note:
            Structured output support varies by model version:
            - Gemini 1.5 and earlier: Uses response_schema (Pydantic model)
            - Gemini 2.0+: Uses response_json_schema (JSON Schema) with propertyOrdering

            When both tools AND response_model are present, we add a structured_output
            pseudo-tool since Gemini doesn't support tools + response_schema together.
        """
        self.tools = tools
        config_params: dict[str, Any] = {}

        if system_instruction:
            system_content = types.Content(
                role="user", parts=[types.Part.from_text(text=system_instruction)]
            )
            config_params["system_instruction"] = system_content

        if self.temperature is not None:
            config_params["temperature"] = self.temperature
        if self.top_p is not None:
            config_params["top_p"] = self.top_p
        if self.top_k is not None:
            config_params["top_k"] = self.top_k
        if self.max_output_tokens is not None:
            config_params["max_output_tokens"] = self.max_output_tokens
        if self.seed is not None:
            config_params["seed"] = self.seed
        if self.frequency_penalty is not None:
            config_params["frequency_penalty"] = self.frequency_penalty
        if self.presence_penalty is not None:
            config_params["presence_penalty"] = self.presence_penalty
        if self.stop_sequences:
            config_params["stop_sequences"] = self.stop_sequences

        if tools and self.supports_tools:
            gemini_tools = self._convert_tools_for_interference(tools)

            if response_model:
                schema_output = generate_model_description(response_model)
                schema = schema_output.get("json_schema", {}).get("schema", {})
                if self.is_gemini_2_0:
                    schema = self._add_property_ordering(schema)

                structured_output_tool = types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=STRUCTURED_OUTPUT_TOOL_NAME,
                            description=(
                                "Use this tool to provide your final structured response. "
                                "Call this tool when you have gathered all necessary information "
                                "and are ready to provide the final answer in the required format."
                            ),
                            parameters_json_schema=schema,
                        )
                    ]
                )
                gemini_tools.append(structured_output_tool)

            config_params["tools"] = gemini_tools
        elif response_model:
            config_params["response_mime_type"] = "application/json"
            schema_output = generate_model_description(response_model)
            schema = schema_output.get("json_schema", {}).get("schema", {})

            if self.is_gemini_2_0:
                schema = self._add_property_ordering(schema)
                config_params["response_json_schema"] = schema
            else:
                config_params["response_schema"] = response_model

        if self.safety_settings:
            config_params["safety_settings"] = self.safety_settings

        if self.thinking_config is not None:
            config_params["thinking_config"] = self.thinking_config

        return types.GenerateContentConfig(**config_params)

    def _convert_tools_for_interference(  # type: ignore[override]
        self, tools: list[dict[str, Any]]
    ) -> list[types.Tool]:
        """Convert CrewAI tool format to Gemini function declaration format."""
        gemini_tools = []

        from crewai.llms.providers.utils.common import safe_tool_conversion

        for tool in tools:
            name, description, parameters = safe_tool_conversion(tool, "Gemini")

            function_declaration = types.FunctionDeclaration(
                name=name,
                description=description,
                parameters_json_schema=parameters if parameters else None,
            )

            gemini_tool = types.Tool(function_declarations=[function_declaration])
            gemini_tools.append(gemini_tool)

        return gemini_tools

    def _format_messages_for_gemini(
        self, messages: str | list[LLMMessage]
    ) -> tuple[list[types.Content], str | None]:
        """Format messages for Gemini API.

        Gemini has specific requirements:
        - System messages are separate system_instruction
        - Content is organized as Content objects with Parts
        - Roles are 'user' and 'model' (not 'assistant')
        - History may not end on a model turn; a "Please continue." user turn
          is appended when it does

        Args:
            messages: Input messages

        Returns:
            Tuple of (formatted_contents, system_instruction)

        Raises:
            ValueError: If the history ends on a model turn with an unresolved
                function call, which requires a function response rather than a
                continuation prompt.
        """
        base_formatted = super()._format_messages(messages)

        contents: list[types.Content] = []
        system_instruction: str | None = None

        for message in base_formatted:
            role = message["role"]
            content = message["content"]

            parts: list[types.Part] = []
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict):
                        if "text" in item:
                            parts.append(types.Part.from_text(text=str(item["text"])))
                        elif "inlineData" in item:
                            inline = item["inlineData"]
                            parts.append(
                                types.Part.from_bytes(
                                    data=base64.b64decode(inline["data"]),
                                    mime_type=inline["mimeType"],
                                )
                            )
                        elif "fileData" in item:
                            file_data = item["fileData"]
                            parts.append(
                                types.Part.from_uri(
                                    file_uri=file_data["fileUri"],
                                    mime_type=file_data["mimeType"],
                                )
                            )
                    else:
                        parts.append(types.Part.from_text(text=str(item)))
            else:
                parts.append(types.Part.from_text(text=str(content) if content else ""))

            text_content: str = " ".join(p.text for p in parts if p.text is not None)

            if role == "system":
                # Gemini handles system instructions separately from content
                if system_instruction:
                    system_instruction += f"\n\n{text_content}"
                else:
                    system_instruction = text_content
            elif role == "tool":
                tool_call_id = message.get("tool_call_id")
                if not tool_call_id:
                    raise ValueError("Tool message missing required tool_call_id")

                tool_name = message.get("name", "")

                response_data: dict[str, Any]
                try:
                    parsed = json.loads(text_content) if text_content else {}
                    if isinstance(parsed, dict):
                        response_data = parsed
                    else:
                        response_data = {"result": parsed}
                except (json.JSONDecodeError, TypeError):
                    response_data = {"result": text_content}

                function_response_part = types.Part.from_function_response(
                    name=tool_name, response=response_data
                )
                if (
                    contents
                    and contents[-1].role == "user"
                    and contents[-1].parts
                    and contents[-1].parts[-1].function_response is not None
                ):
                    contents[-1].parts.append(function_response_part)
                else:
                    contents.append(
                        types.Content(role="user", parts=[function_response_part])
                    )
            elif role == "assistant" and message.get("tool_calls"):
                raw_parts: list[Any] | None = message.get("raw_tool_call_parts")
                if raw_parts and all(isinstance(p, types.Part) for p in raw_parts):
                    tool_parts: list[types.Part] = list(raw_parts)
                    if text_content:
                        tool_parts.insert(0, types.Part.from_text(text=text_content))
                else:
                    tool_parts = []
                    if text_content:
                        tool_parts.append(types.Part.from_text(text=text_content))

                    tool_calls: list[dict[str, Any]] = message.get("tool_calls") or []
                    for tool_call in tool_calls:
                        func: dict[str, Any] = tool_call.get("function") or {}
                        func_name: str = str(func.get("name") or "")
                        func_args_raw: str | dict[str, Any] = (
                            func.get("arguments") or {}
                        )

                        func_args: dict[str, Any]
                        if isinstance(func_args_raw, str):
                            try:
                                func_args = (
                                    json.loads(func_args_raw) if func_args_raw else {}
                                )
                            except (json.JSONDecodeError, TypeError):
                                func_args = {}
                        else:
                            func_args = func_args_raw

                        tool_parts.append(
                            types.Part.from_function_call(
                                name=func_name, args=func_args
                            )
                        )

                contents.append(types.Content(role="model", parts=tool_parts))
            else:
                # Gemini uses "model" instead of "assistant"
                gemini_role = "model" if role == "assistant" else "user"

                gemini_content = types.Content(role=gemini_role, parts=parts)
                contents.append(gemini_content)

        if contents and contents[-1].role == "model":
            # Gemini's generateContent API rejects a request whose history ends
            # on a model turn (agent loops can produce this, e.g. after
            # max-iteration handling or a guardrail retry).
            last_parts = contents[-1].parts or []
            if any(part.function_call for part in last_parts):
                raise ValueError(
                    "Gemini message history ends on an unresolved function call "
                    "-- a function response must be provided before calling the "
                    "model again."
                )
            contents.append(
                types.Content(
                    role="user", parts=[types.Part.from_text(text="Please continue.")]
                )
            )

        return contents, system_instruction

    def _validate_and_emit_structured_output(
        self,
        content: str,
        response_model: type[BaseModel],
        messages_for_event: list[LLMMessage],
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
            messages_for_event: Messages to include in event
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
                messages=messages_for_event,
                usage=usage,
                finish_reason=finish_reason,
                response_id=response_id,
            )

            return structured_data
        except Exception as e:
            error_msg = f"Failed to validate structured output with model {response_model.__name__}: {e}"
            logging.error(error_msg)
            raise ValueError(error_msg) from e

    def _finalize_completion_response(
        self,
        content: str,
        contents: list[types.Content],
        response_model: type[BaseModel] | None = None,
        from_task: Any | None = None,
        from_agent: Any | None = None,
        usage: dict[str, Any] | None = None,
        finish_reason: str | None = None,
        response_id: str | None = None,
    ) -> str | BaseModel:
        """Finalize completion response with validation and event emission.

        Args:
            content: The response content
            contents: Original contents for event conversion
            response_model: Pydantic model for structured output validation
            from_task: Task that initiated the call
            from_agent: Agent that initiated the call

        Returns:
            Final response content after processing (str or Pydantic model if response_model provided)
        """
        messages_for_event = self._convert_contents_to_dict(contents)

        if response_model:
            return self._validate_and_emit_structured_output(
                content=content,
                response_model=response_model,
                messages_for_event=messages_for_event,
                from_task=from_task,
                from_agent=from_agent,
                usage=usage,
                finish_reason=finish_reason,
                response_id=response_id,
            )

        self._emit_call_completed_event(
            response=content,
            call_type=LLMCallType.LLM_CALL,
            from_task=from_task,
            from_agent=from_agent,
            messages=messages_for_event,
            usage=usage,
            finish_reason=finish_reason,
            response_id=response_id,
        )

        return self._invoke_after_llm_call_hooks(
            messages_for_event, content, from_agent
        )

    def _handle_structured_output_tool_call(
        self,
        structured_data: dict[str, Any],
        response_model: type[BaseModel],
        contents: list[types.Content],
        from_task: Any | None = None,
        from_agent: Any | None = None,
        usage: dict[str, Any] | None = None,
        finish_reason: str | None = None,
        response_id: str | None = None,
    ) -> BaseModel:
        """Validate and emit event for structured_output tool call.

        Args:
            structured_data: The arguments passed to the structured_output tool
            response_model: Pydantic model to validate against
            contents: Original contents for event conversion
            from_task: Task that initiated the call
            from_agent: Agent that initiated the call

        Returns:
            Validated Pydantic model instance

        Raises:
            ValueError: If validation fails
        """
        try:
            validated_data = response_model.model_validate(structured_data)
            self._emit_call_completed_event(
                response=validated_data.model_dump_json(),
                call_type=LLMCallType.LLM_CALL,
                from_task=from_task,
                from_agent=from_agent,
                messages=self._convert_contents_to_dict(contents),
                usage=usage,
                finish_reason=finish_reason,
                response_id=response_id,
            )
            return validated_data
        except Exception as e:
            error_msg = (
                f"Failed to validate {STRUCTURED_OUTPUT_TOOL_NAME} tool response "
                f"with model {response_model.__name__}: {e}"
            )
            logging.error(error_msg)
            raise ValueError(error_msg) from e

    @staticmethod
    def _extract_non_structured_function_calls(
        parts: list[Any],
    ) -> list[tuple[str, dict[str, Any]]]:
        """Extract ``(name, args)`` pairs for non-structured Gemini function calls."""
        calls: list[tuple[str, dict[str, Any]]] = []
        for part in parts:
            if not part.function_call:
                continue
            function_name = part.function_call.name
            if function_name is None or function_name == STRUCTURED_OUTPUT_TOOL_NAME:
                continue
            function_args = (
                dict(part.function_call.args) if part.function_call.args else {}
            )
            calls.append((function_name, function_args))
        return calls

    def _resolve_response_function_calls(
        self,
        response: GenerateContentResponse,
        contents: list[types.Content],
        available_functions: dict[str, Any] | None,
        from_task: Any | None,
        from_agent: Any | None,
        response_model: type[BaseModel] | None,
        usage: dict[str, Any] | None,
        finish_reason: str | None,
        response_id: str | None,
    ) -> tuple[bool, Any, list[tuple[str, dict[str, Any]]]]:
        """Inspect Gemini response parts for structured output or executable tool calls.

        Returns ``(handled, immediate_result, executable_calls)``.
        """
        if not (response.candidates and (self.tools or available_functions)):
            return False, None, []

        candidate = response.candidates[0]
        if not (candidate.content and candidate.content.parts):
            return False, None, []

        function_call_parts = [
            part for part in candidate.content.parts if part.function_call
        ]

        # structured_output pseudo-tool is used when tools + response_model are both set
        if response_model and function_call_parts:
            for part in function_call_parts:
                if (
                    part.function_call
                    and part.function_call.name == STRUCTURED_OUTPUT_TOOL_NAME
                ):
                    structured_data = (
                        dict(part.function_call.args) if part.function_call.args else {}
                    )
                    return (
                        True,
                        self._handle_structured_output_tool_call(
                            structured_data=structured_data,
                            response_model=response_model,
                            contents=contents,
                            from_task=from_task,
                            from_agent=from_agent,
                            usage=usage,
                            finish_reason=finish_reason,
                            response_id=response_id,
                        ),
                        [],
                    )

        non_structured_output_parts = [
            part
            for part in function_call_parts
            if not (
                part.function_call
                and part.function_call.name == STRUCTURED_OUTPUT_TOOL_NAME
            )
        ]

        # Without available_functions, return calls so the executor handles them
        # (matches OpenAI/Anthropic behavior).
        if non_structured_output_parts and not available_functions:
            self._emit_call_completed_event(
                response=non_structured_output_parts,
                call_type=LLMCallType.TOOL_CALL,
                from_task=from_task,
                from_agent=from_agent,
                messages=self._convert_contents_to_dict(contents),
                usage=usage,
                finish_reason=finish_reason,
                response_id=response_id,
            )
            return True, non_structured_output_parts, []

        return (
            False,
            None,
            self._extract_non_structured_function_calls(candidate.content.parts),
        )

    def _finalize_text_response(
        self,
        response: GenerateContentResponse,
        contents: list[types.Content],
        from_task: Any | None,
        from_agent: Any | None,
        response_model: type[BaseModel] | None,
        usage: dict[str, Any] | None,
        finish_reason: str | None,
        response_id: str | None,
    ) -> str | BaseModel:
        """Extract text from a Gemini response and run completion finalization."""
        content = self._extract_text_from_response(response)

        effective_response_model = None if self.tools else response_model
        if not response_model:
            content = self._apply_stop_words(content)

        return self._finalize_completion_response(
            content=content,
            contents=contents,
            response_model=effective_response_model,
            from_task=from_task,
            from_agent=from_agent,
            usage=usage,
            finish_reason=finish_reason,
            response_id=response_id,
        )

    def _process_response_with_tools(
        self,
        response: GenerateContentResponse,
        contents: list[types.Content],
        available_functions: dict[str, Any] | None = None,
        from_task: Any | None = None,
        from_agent: Any | None = None,
        response_model: type[BaseModel] | None = None,
        usage: dict[str, Any] | None = None,
    ) -> str | Any:
        """Process response, execute function calls, and finalize completion.

        Args:
            response: The completion response
            contents: Original contents for event conversion
            available_functions: Available functions for function calling
            from_task: Task that initiated the call
            from_agent: Agent that initiated the call
            response_model: Pydantic model for structured output validation

        Returns:
            Final response content or function call result
        """
        finish_reason, response_id = self._extract_finish_reason_and_id(response)

        handled, immediate, calls = self._resolve_response_function_calls(
            response=response,
            contents=contents,
            available_functions=available_functions,
            from_task=from_task,
            from_agent=from_agent,
            response_model=response_model,
            usage=usage,
            finish_reason=finish_reason,
            response_id=response_id,
        )
        if handled:
            return immediate

        for function_name, function_args in calls:
            result = self._handle_tool_execution(
                function_name=function_name,
                function_args=function_args,
                available_functions=available_functions or {},
                from_task=from_task,
                from_agent=from_agent,
            )
            if result is not None:
                return result

        return self._finalize_text_response(
            response=response,
            contents=contents,
            from_task=from_task,
            from_agent=from_agent,
            response_model=response_model,
            usage=usage,
            finish_reason=finish_reason,
            response_id=response_id,
        )

    async def _aprocess_response_with_tools(
        self,
        response: GenerateContentResponse,
        contents: list[types.Content],
        available_functions: dict[str, Any] | None = None,
        from_task: Any | None = None,
        from_agent: Any | None = None,
        response_model: type[BaseModel] | None = None,
        usage: dict[str, Any] | None = None,
    ) -> str | Any:
        """Async counterpart of ``_process_response_with_tools``."""
        finish_reason, response_id = self._extract_finish_reason_and_id(response)

        handled, immediate, calls = self._resolve_response_function_calls(
            response=response,
            contents=contents,
            available_functions=available_functions,
            from_task=from_task,
            from_agent=from_agent,
            response_model=response_model,
            usage=usage,
            finish_reason=finish_reason,
            response_id=response_id,
        )
        if handled:
            return immediate

        for function_name, function_args in calls:
            result = await self._ahandle_tool_execution(
                function_name=function_name,
                function_args=function_args,
                available_functions=available_functions or {},
                from_task=from_task,
                from_agent=from_agent,
            )
            if result is not None:
                return result

        return self._finalize_text_response(
            response=response,
            contents=contents,
            from_task=from_task,
            from_agent=from_agent,
            response_model=response_model,
            usage=usage,
            finish_reason=finish_reason,
            response_id=response_id,
        )

    def _process_stream_chunk(
        self,
        chunk: GenerateContentResponse,
        full_response: str,
        function_calls: dict[int, dict[str, Any]],
        usage_data: dict[str, int] | None,
        from_task: Any | None = None,
        from_agent: Any | None = None,
    ) -> tuple[
        str,
        dict[int, dict[str, Any]],
        dict[str, int] | None,
        str | None,
        str | None,
    ]:
        """Process a single streaming chunk.

        Args:
            chunk: The streaming chunk response
            full_response: Accumulated response text
            function_calls: Accumulated function calls keyed by sequential index
            usage_data: Accumulated usage data
            from_task: Task that initiated the call
            from_agent: Agent that initiated the call

        Returns:
            Tuple of (updated full_response, updated function_calls, updated
            usage_data, chunk finish_reason, chunk response_id).
        """
        response_id = chunk.response_id if hasattr(chunk, "response_id") else None
        chunk_finish_reason, chunk_response_id = self._extract_finish_reason_and_id(
            chunk
        )
        if chunk.usage_metadata:
            usage_data = self._extract_token_usage(chunk)

        if chunk.candidates:
            candidate = chunk.candidates[0]
            if candidate.content and candidate.content.parts:
                for part in candidate.content.parts:
                    if part.function_call:
                        call_index = len(function_calls)
                        # Stamp the ID on the part so the executor, which reads
                        # it from the returned raw part, records the same ID
                        # this chunk event carries.
                        call_id = part.function_call.id or generate_tool_call_id()
                        part.function_call.id = call_id
                        args_dict = (
                            dict(part.function_call.args)
                            if part.function_call.args
                            else {}
                        )
                        args_json = json.dumps(args_dict)

                        function_calls[call_index] = {
                            "id": call_id,
                            "name": part.function_call.name,
                            "args": args_dict,
                            "raw_part": part,
                        }

                        self._emit_stream_chunk_event(
                            chunk=args_json,
                            from_task=from_task,
                            from_agent=from_agent,
                            tool_call={
                                "id": call_id,
                                "function": {
                                    "name": part.function_call.name or "",
                                    "arguments": args_json,
                                },
                                "type": "function",
                                "index": call_index,
                            },
                            call_type=LLMCallType.TOOL_CALL,
                            response_id=response_id,
                        )
                    elif part.thought and part.text:
                        self._emit_thinking_chunk_event(
                            chunk=part.text,
                            from_task=from_task,
                            from_agent=from_agent,
                            response_id=response_id,
                        )
                    elif part.text:
                        full_response += part.text
                        self._emit_stream_chunk_event(
                            chunk=part.text,
                            from_task=from_task,
                            from_agent=from_agent,
                            response_id=response_id,
                        )

        return (
            full_response,
            function_calls,
            usage_data,
            chunk_finish_reason,
            chunk_response_id,
        )

    def _resolve_streaming_function_calls(
        self,
        function_calls: dict[int, dict[str, Any]],
        usage_data: dict[str, int] | None,
        contents: list[types.Content],
        available_functions: dict[str, Any] | None,
        from_task: Any | None,
        from_agent: Any | None,
        response_model: type[BaseModel] | None,
        finish_reason: str | None,
        response_id: str | None,
    ) -> tuple[
        BaseModel | list[dict[str, Any]] | None, list[tuple[str, dict[str, Any]]]
    ]:
        """Handle usage, structured output, and unexecuted streamed tool calls.

        Returns ``(immediate_result, executable_calls)``.
        """
        if usage_data:
            self._track_token_usage_internal(usage_data)

        if response_model and function_calls:
            for call_data in function_calls.values():
                if call_data.get("name") == STRUCTURED_OUTPUT_TOOL_NAME:
                    structured_data = call_data.get("args", {})
                    return (
                        self._handle_structured_output_tool_call(
                            structured_data=structured_data,
                            response_model=response_model,
                            contents=contents,
                            from_task=from_task,
                            from_agent=from_agent,
                            usage=usage_data,
                            finish_reason=finish_reason,
                            response_id=response_id,
                        ),
                        [],
                    )

        non_structured_output_calls = {
            idx: call_data
            for idx, call_data in function_calls.items()
            if call_data.get("name") != STRUCTURED_OUTPUT_TOOL_NAME
        }

        if non_structured_output_calls and not available_functions:
            raw_parts = [
                call_data["raw_part"]
                for call_data in non_structured_output_calls.values()
            ]
            self._emit_call_completed_event(
                response=raw_parts,
                call_type=LLMCallType.TOOL_CALL,
                from_task=from_task,
                from_agent=from_agent,
                messages=self._convert_contents_to_dict(contents),
                usage=usage_data,
                finish_reason=finish_reason,
                response_id=response_id,
            )
            return raw_parts, []

        executable_calls: list[tuple[str, dict[str, Any]]] = []
        if non_structured_output_calls and available_functions:
            for call_data in non_structured_output_calls.values():
                function_name = call_data["name"]
                function_args = call_data["args"]
                if not isinstance(function_name, str):
                    continue
                if not isinstance(function_args, dict):
                    function_args = {}
                executable_calls.append((function_name, function_args))

        return None, executable_calls

    def _finalize_streaming_response(
        self,
        full_response: str,
        function_calls: dict[int, dict[str, Any]],
        usage_data: dict[str, int] | None,
        contents: list[types.Content],
        available_functions: dict[str, Any] | None = None,
        from_task: Any | None = None,
        from_agent: Any | None = None,
        response_model: type[BaseModel] | None = None,
        finish_reason: str | None = None,
        response_id: str | None = None,
    ) -> str | BaseModel | list[dict[str, Any]]:
        """Finalize streaming response with usage tracking, function execution, and events.

        Args:
            full_response: The complete streamed response content
            function_calls: Dictionary of function calls accumulated during streaming
            usage_data: Token usage data from the stream, or None if unavailable
            contents: Original contents for event conversion
            available_functions: Available functions for function calling
            from_task: Task that initiated the call
            from_agent: Agent that initiated the call
            response_model: Pydantic model for structured output validation

        Returns:
            Final response content after processing
        """
        immediate, executable_calls = self._resolve_streaming_function_calls(
            function_calls=function_calls,
            usage_data=usage_data,
            contents=contents,
            available_functions=available_functions,
            from_task=from_task,
            from_agent=from_agent,
            response_model=response_model,
            finish_reason=finish_reason,
            response_id=response_id,
        )
        if immediate is not None:
            return immediate

        if executable_calls and available_functions:
            for function_name, function_args in executable_calls:
                result = self._handle_tool_execution(
                    function_name=function_name,
                    function_args=function_args,
                    available_functions=available_functions,
                    from_task=from_task,
                    from_agent=from_agent,
                )

                if result is not None:
                    return result

        # When tools are present, structured output should come via the structured_output
        # pseudo-tool, not via direct text response. If we reach here with tools present,
        # the LLM chose to return plain text instead of calling structured_output.
        effective_response_model = None if self.tools else response_model

        return self._finalize_completion_response(
            content=full_response,
            contents=contents,
            response_model=effective_response_model,
            from_task=from_task,
            from_agent=from_agent,
            usage=usage_data,
            finish_reason=finish_reason,
            response_id=response_id,
        )

    async def _afinalize_streaming_response(
        self,
        full_response: str,
        function_calls: dict[int, dict[str, Any]],
        usage_data: dict[str, int] | None,
        contents: list[types.Content],
        available_functions: dict[str, Any] | None = None,
        from_task: Any | None = None,
        from_agent: Any | None = None,
        response_model: type[BaseModel] | None = None,
        finish_reason: str | None = None,
        response_id: str | None = None,
    ) -> str | BaseModel | list[dict[str, Any]]:
        """Async counterpart of ``_finalize_streaming_response``."""
        immediate, executable_calls = self._resolve_streaming_function_calls(
            function_calls=function_calls,
            usage_data=usage_data,
            contents=contents,
            available_functions=available_functions,
            from_task=from_task,
            from_agent=from_agent,
            response_model=response_model,
            finish_reason=finish_reason,
            response_id=response_id,
        )
        if immediate is not None:
            return immediate

        if executable_calls and available_functions:
            for function_name, function_args in executable_calls:
                result = await self._ahandle_tool_execution(
                    function_name=function_name,
                    function_args=function_args,
                    available_functions=available_functions,
                    from_task=from_task,
                    from_agent=from_agent,
                )

                if result is not None:
                    return result

        effective_response_model = None if self.tools else response_model

        return self._finalize_completion_response(
            content=full_response,
            contents=contents,
            response_model=effective_response_model,
            from_task=from_task,
            from_agent=from_agent,
            usage=usage_data,
            finish_reason=finish_reason,
            response_id=response_id,
        )

    def _handle_completion(
        self,
        contents: list[types.Content],
        config: types.GenerateContentConfig,
        available_functions: dict[str, Any] | None = None,
        from_task: Any | None = None,
        from_agent: Any | None = None,
        response_model: type[BaseModel] | None = None,
    ) -> str | Any:
        """Handle non-streaming content generation."""
        try:
            # The API accepts list[Content] but mypy is overly strict about variance
            contents_for_api: Any = contents
            response = self._get_sync_client().models.generate_content(
                model=self.model,
                contents=contents_for_api,
                config=config,
            )

            usage = self._extract_token_usage(response)
        except Exception as e:
            if is_context_length_exceeded(e):
                logging.error(f"Context window exceeded: {e}")
                raise LLMContextLengthExceededError(str(e)) from e
            raise

        self._track_token_usage_internal(usage)

        return self._process_response_with_tools(
            response=response,
            contents=contents,
            available_functions=available_functions,
            from_task=from_task,
            from_agent=from_agent,
            response_model=response_model,
            usage=usage,
        )

    def _handle_streaming_completion(
        self,
        contents: list[types.Content],
        config: types.GenerateContentConfig,
        available_functions: dict[str, Any] | None = None,
        from_task: Any | None = None,
        from_agent: Any | None = None,
        response_model: type[BaseModel] | None = None,
    ) -> str | BaseModel | list[dict[str, Any]] | Any:
        """Handle streaming content generation."""
        full_response = ""
        function_calls: dict[int, dict[str, Any]] = {}
        usage_data: dict[str, int] | None = None
        stream_finish_reason: str | None = None
        stream_response_id: str | None = None

        # The API accepts list[Content] but mypy is overly strict about variance
        contents_for_api: Any = contents
        for chunk in self._get_sync_client().models.generate_content_stream(
            model=self.model,
            contents=contents_for_api,
            config=config,
        ):
            (
                full_response,
                function_calls,
                usage_data,
                chunk_finish_reason,
                chunk_response_id,
            ) = self._process_stream_chunk(
                chunk=chunk,
                full_response=full_response,
                function_calls=function_calls,
                usage_data=usage_data,
                from_task=from_task,
                from_agent=from_agent,
            )
            if chunk_finish_reason:
                stream_finish_reason = chunk_finish_reason
            if chunk_response_id:
                stream_response_id = chunk_response_id

        return self._finalize_streaming_response(
            full_response=full_response,
            function_calls=function_calls,
            usage_data=usage_data,
            contents=contents,
            available_functions=available_functions,
            from_task=from_task,
            from_agent=from_agent,
            response_model=response_model,
            finish_reason=stream_finish_reason,
            response_id=stream_response_id,
        )

    async def _ahandle_completion(
        self,
        contents: list[types.Content],
        config: types.GenerateContentConfig,
        available_functions: dict[str, Any] | None = None,
        from_task: Any | None = None,
        from_agent: Any | None = None,
        response_model: type[BaseModel] | None = None,
    ) -> str | Any:
        """Handle async non-streaming content generation."""
        try:
            # The API accepts list[Content] but mypy is overly strict about variance
            contents_for_api: Any = contents
            response = await self._get_async_client().aio.models.generate_content(
                model=self.model,
                contents=contents_for_api,
                config=config,
            )

            usage = self._extract_token_usage(response)
        except Exception as e:
            if is_context_length_exceeded(e):
                logging.error(f"Context window exceeded: {e}")
                raise LLMContextLengthExceededError(str(e)) from e
            raise

        self._track_token_usage_internal(usage)

        return await self._aprocess_response_with_tools(
            response=response,
            contents=contents,
            available_functions=available_functions,
            from_task=from_task,
            from_agent=from_agent,
            response_model=response_model,
            usage=usage,
        )

    async def _ahandle_streaming_completion(
        self,
        contents: list[types.Content],
        config: types.GenerateContentConfig,
        available_functions: dict[str, Any] | None = None,
        from_task: Any | None = None,
        from_agent: Any | None = None,
        response_model: type[BaseModel] | None = None,
    ) -> str | Any:
        """Handle async streaming content generation."""
        full_response = ""
        function_calls: dict[int, dict[str, Any]] = {}
        usage_data: dict[str, int] | None = None
        stream_finish_reason: str | None = None
        stream_response_id: str | None = None

        # The API accepts list[Content] but mypy is overly strict about variance
        contents_for_api: Any = contents
        stream = await self._get_async_client().aio.models.generate_content_stream(
            model=self.model,
            contents=contents_for_api,
            config=config,
        )
        async for chunk in stream:
            (
                full_response,
                function_calls,
                usage_data,
                chunk_finish_reason,
                chunk_response_id,
            ) = self._process_stream_chunk(
                chunk=chunk,
                full_response=full_response,
                function_calls=function_calls,
                usage_data=usage_data,
                from_task=from_task,
                from_agent=from_agent,
            )
            if chunk_finish_reason:
                stream_finish_reason = chunk_finish_reason
            if chunk_response_id:
                stream_response_id = chunk_response_id

        return await self._afinalize_streaming_response(
            full_response=full_response,
            function_calls=function_calls,
            usage_data=usage_data,
            contents=contents,
            available_functions=available_functions,
            from_task=from_task,
            from_agent=from_agent,
            response_model=response_model,
            finish_reason=stream_finish_reason,
            response_id=stream_response_id,
        )

    def supports_function_calling(self) -> bool:
        """Check if the model supports function calling."""
        return self.supports_tools

    def supports_stop_words(self) -> bool:
        """Check if the model supports stop words."""
        return True

    def get_context_window_size(self) -> int:
        """Get the context window size for the model."""
        from crewai.llms.context_window import (
            GEMINI_CONTEXT_WINDOWS,
            resolve_context_window_size,
        )

        return resolve_context_window_size(
            self.model,
            GEMINI_CONTEXT_WINDOWS,
            default=1_048_576,
            configured=self.context_window_size,
        )

    def _effective_max_tokens(self) -> int | float | None:
        """Gemini caps generation via ``max_output_tokens``."""
        return self.max_output_tokens or self.max_tokens

    @staticmethod
    def _extract_finish_reason_and_id(
        response: Any,
    ) -> tuple[str | None, str | None]:
        """Extract raw finish_reason and response_id from a Gemini
        ``GenerateContentResponse``. ``finish_reason`` is the protobuf enum's
        ``.name`` attribute (e.g. ``"STOP"``, ``"MAX_TOKENS"``); we forward
        it raw and let downstream telemetry map to the OTel GenAI enum.
        """
        raw_response_id = getattr(response, "response_id", None)
        response_id = raw_response_id if isinstance(raw_response_id, str) else None

        finish_reason: str | None = None
        candidates = getattr(response, "candidates", None)
        if candidates:
            try:
                candidate_finish = getattr(candidates[0], "finish_reason", None)
            except (IndexError, TypeError, KeyError):
                candidate_finish = None
            if candidate_finish is not None:
                name = getattr(candidate_finish, "name", None)
                finish_reason = name if isinstance(name, str) else None
        return finish_reason, response_id

    @staticmethod
    def _extract_token_usage(response: GenerateContentResponse) -> dict[str, Any]:
        """Extract token usage and response metadata from Gemini response."""
        if response.usage_metadata:
            usage = response.usage_metadata
            cached_tokens = getattr(usage, "cached_content_token_count", 0) or 0
            thinking_tokens = getattr(usage, "thoughts_token_count", 0) or 0
            candidates_tokens = getattr(usage, "candidates_token_count", 0) or 0
            result: dict[str, Any] = {
                "prompt_token_count": getattr(usage, "prompt_token_count", 0),
                "candidates_token_count": candidates_tokens,
                "completion_tokens": candidates_tokens + thinking_tokens,
                "total_token_count": getattr(usage, "total_token_count", 0),
                "total_tokens": getattr(usage, "total_token_count", 0),
                "cached_prompt_tokens": cached_tokens,
                "reasoning_tokens": thinking_tokens,
            }
            return result
        return {"total_tokens": 0}

    @staticmethod
    def _extract_text_from_response(response: GenerateContentResponse) -> str:
        """Extract text content from Gemini response without triggering warnings.

        This method directly accesses the response parts to extract text content,
        avoiding the warning that occurs when using response.text on responses
        containing non-text parts (e.g., 'thought_signature' from thinking models).

        Args:
            response: The Gemini API response

        Returns:
            Concatenated text content from all text parts
        """
        if not response.candidates:
            return ""

        candidate = response.candidates[0]
        if not candidate.content or not candidate.content.parts:
            return ""

        text_parts = [
            part.text
            for part in candidate.content.parts
            if part.text and not part.thought
        ]

        return "".join(text_parts)

    @staticmethod
    def _add_property_ordering(schema: dict[str, Any]) -> dict[str, Any]:
        """Add propertyOrdering to JSON schema for Gemini 2.0 compatibility.

        Gemini 2.0 models require an explicit propertyOrdering list to define
        the preferred structure of JSON objects. This recursively adds
        propertyOrdering to all objects in the schema.

        Args:
            schema: JSON schema dictionary.

        Returns:
            Modified schema with propertyOrdering added to all objects.
        """
        if isinstance(schema, dict):
            if schema.get("type") == "object" and "properties" in schema:
                properties = schema["properties"]
                if properties and "propertyOrdering" not in schema:
                    schema["propertyOrdering"] = list(properties.keys())

            for value in schema.values():
                if isinstance(value, dict):
                    GeminiCompletion._add_property_ordering(value)
                elif isinstance(value, list):
                    for item in value:
                        if isinstance(item, dict):
                            GeminiCompletion._add_property_ordering(item)

        return schema

    @staticmethod
    def _convert_contents_to_dict(
        contents: list[types.Content],
    ) -> list[LLMMessage]:
        """Convert contents to dict format."""
        result: list[LLMMessage] = []
        for content_obj in contents:
            role = content_obj.role
            if role == "model":
                role = "assistant"
            elif role is None:
                role = "user"

            parts = content_obj.parts or []
            content = " ".join(
                part.text for part in parts if hasattr(part, "text") and part.text
            )

            result.append(
                LLMMessage(
                    role=cast(Literal["user", "assistant", "system"], role),
                    content=content,
                )
            )
        return result

    def supports_multimodal(self) -> bool:
        """Check if the model supports multimodal inputs.

        Gemini models support images, audio, video, and PDFs.

        Returns:
            True if the model supports multimodal inputs.
        """
        return True

    def format_text_content(self, text: str) -> dict[str, Any]:
        """Format text as a Gemini content block.

        Gemini uses {"text": "..."} format instead of {"type": "text", "text": "..."}.

        Args:
            text: The text content to format.

        Returns:
            A content block in Gemini's expected format.
        """
        return {"text": text}

    def get_file_uploader(self) -> Any:
        """Get a Gemini file uploader using this LLM's client.

        Returns:
            GeminiFileUploader instance with pre-configured client.
        """
        try:
            from crewai_files.uploaders.gemini import GeminiFileUploader

            return GeminiFileUploader(client=self._get_sync_client())
        except ImportError:
            return None
