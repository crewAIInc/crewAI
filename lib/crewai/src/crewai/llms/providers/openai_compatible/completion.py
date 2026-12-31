"""OpenAI-compatible providers implementation.

This module provides a thin subclass of OpenAICompletion that supports
various OpenAI-compatible APIs like OpenRouter, DeepSeek, Ollama, vLLM,
Cerebras, and Dashscope (Alibaba/Qwen).

Usage:
    llm = LLM(model="deepseek/deepseek-chat")  # Uses DeepSeek API
    llm = LLM(model="openrouter/anthropic/claude-3-opus")  # Uses OpenRouter
    llm = LLM(model="ollama/llama3")  # Uses local Ollama
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from pydantic import model_validator

from crewai.llms.base_llm import MissingAPIKeyError, _without_placeholder
from crewai.llms.providers.openai.completion import OpenAICompletion


@dataclass(frozen=True)
class ProviderConfig:
    """Configuration for an OpenAI-compatible provider.

    Attributes:
        base_url: Default base URL for the provider's API endpoint.
        api_key_env: Environment variable name for the API key.
        base_url_env: Environment variable name for a custom base URL override.
        default_headers: HTTP headers to include in all requests.
        api_key_required: Whether an API key is required for this provider.
        default_api_key: Default API key to use if none is provided and not required.
    """

    base_url: str
    api_key_env: str
    base_url_env: str | None = None
    default_headers: dict[str, str] = field(default_factory=dict)
    api_key_required: bool = True
    default_api_key: str | None = None


OPENAI_COMPATIBLE_PROVIDERS: dict[str, ProviderConfig] = {
    "openrouter": ProviderConfig(
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        base_url_env="OPENROUTER_BASE_URL",
        default_headers={"HTTP-Referer": "https://crewai.com"},
        api_key_required=True,
    ),
    "deepseek": ProviderConfig(
        base_url="https://api.deepseek.com/v1",
        api_key_env="DEEPSEEK_API_KEY",
        base_url_env="DEEPSEEK_BASE_URL",
        api_key_required=True,
    ),
    "ollama": ProviderConfig(
        base_url="http://localhost:11434/v1",
        api_key_env="OLLAMA_API_KEY",
        base_url_env="OLLAMA_HOST",
        api_key_required=False,
        default_api_key="ollama",
    ),
    "ollama_chat": ProviderConfig(
        base_url="http://localhost:11434/v1",
        api_key_env="OLLAMA_API_KEY",
        base_url_env="OLLAMA_HOST",
        api_key_required=False,
        default_api_key="ollama",
    ),
    "hosted_vllm": ProviderConfig(
        base_url="http://localhost:8000/v1",
        api_key_env="VLLM_API_KEY",
        base_url_env="VLLM_BASE_URL",
        api_key_required=False,
        default_api_key="dummy",
    ),
    "cerebras": ProviderConfig(
        base_url="https://api.cerebras.ai/v1",
        api_key_env="CEREBRAS_API_KEY",
        base_url_env="CEREBRAS_BASE_URL",
        api_key_required=True,
    ),
    "dashscope": ProviderConfig(
        base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        api_key_env="DASHSCOPE_API_KEY",
        base_url_env="DASHSCOPE_BASE_URL",
        api_key_required=True,
    ),
    "deepinfra": ProviderConfig(
        base_url="https://api.deepinfra.com/v1/openai",
        api_key_env="DEEPINFRA_API_KEY",
        base_url_env="DEEPINFRA_BASE_URL",
        api_key_required=True,
    ),
    "fireworks_ai": ProviderConfig(
        base_url="https://api.fireworks.ai/inference/v1",
        api_key_env="FIREWORKS_API_KEY",
        base_url_env="FIREWORKS_BASE_URL",
        api_key_required=True,
    ),
}

_OLLAMA_DEFAULT_PORT = 11434


def _normalize_ollama_base_url(base_url: str) -> str:
    """Normalize an Ollama base URL into a full OpenAI-compatible endpoint.

    ``OLLAMA_HOST`` follows Ollama's own convention and may be a bare host
    (``0.0.0.0``), a ``host:port`` pair (``127.0.0.1:11434``), or a full URL.
    Whichever parts are missing are filled in: ``http://`` when no scheme is
    given, the default Ollama port when none is given and the scheme is
    ``http`` (``https`` implies 443), and the ``/v1`` suffix that the
    OpenAI-compatible endpoint requires.

    Args:
        base_url: The base URL, potentially missing scheme, port or /v1.

    Returns:
        A fully-qualified base URL ending in /v1.
    """
    if "://" not in base_url:
        base_url = f"http://{base_url}"

    parts = urlsplit(base_url)

    netloc = parts.netloc
    if parts.scheme == "http" and parts.port is None:
        netloc = f"{netloc}:{_OLLAMA_DEFAULT_PORT}"

    path = parts.path.rstrip("/")
    if not path.endswith("/v1"):
        path = f"{path}/v1"

    return urlunsplit((parts.scheme, netloc, path, parts.query, parts.fragment))


# LiteLLM catalog prefix for providers whose catalog name differs from the
# provider name used here.
_CATALOG_PROVIDER_PREFIXES: dict[str, str] = {}


class OpenAICompatibleCompletion(OpenAICompletion):
    """OpenAI-compatible completion implementation.

    This class provides support for various OpenAI-compatible APIs by
    automatically configuring the base URL, API key, and headers based
    on the provider name.

    Supported providers:
        - openrouter: OpenRouter (https://openrouter.ai)
        - deepseek: DeepSeek (https://deepseek.com)
        - ollama: Ollama local server (https://ollama.ai)
        - ollama_chat: Alias for ollama
        - hosted_vllm: vLLM server (https://github.com/vllm-project/vllm)
        - cerebras: Cerebras (https://cerebras.ai)
        - dashscope: Alibaba Dashscope/Qwen (https://dashscope.aliyun.com)
        - deepinfra: DeepInfra (https://deepinfra.com)

    Example:
        # Using provider prefix
        llm = LLM(model="deepseek/deepseek-chat")

        # Using explicit provider parameter
        llm = LLM(model="llama3", provider="ollama")

        # With custom configuration
        llm = LLM(
            model="deepseek-chat",
            provider="deepseek",
            api_key="my-key",
            temperature=0.7
        )
    """

    @model_validator(mode="before")
    @classmethod
    def _resolve_provider_config(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data

        provider = data.get("provider", "")
        config = OPENAI_COMPATIBLE_PROVIDERS.get(provider)
        if config is None:
            supported = ", ".join(sorted(OPENAI_COMPATIBLE_PROVIDERS.keys()))
            raise ValueError(
                f"Unknown OpenAI-compatible provider: {provider}. "
                f"Supported providers: {supported}"
            )

        data["api_key"] = cls._configured_api_key(data.get("api_key"), config)
        # Like OpenAICompletion and Snowflake, accept api_base as the fallback for
        # base_url; otherwise the provider default is stored as base_url and wins.
        data["base_url"] = cls._resolve_base_url(
            data.get("base_url") or data.get("api_base"), config, provider
        )
        data["default_headers"] = cls._resolve_headers(
            data.get("default_headers"), config
        )
        return data

    @staticmethod
    def _configured_api_key(api_key: str | None, config: ProviderConfig) -> str | None:
        """The key from an explicit value, the provider's env var, or its default.

        None when a required key is not set: like the native providers, it is
        checked on the first call (``_get_client_params``), so the model can be
        built before the key is, at import or in an ``Agent``'s own validation.

        Args:
            api_key: Explicitly provided API key.
            config: Provider configuration.

        Returns:
            The key, or None when a required one is not set.
        """
        return (
            _without_placeholder(api_key)
            or _without_placeholder(os.getenv(config.api_key_env))
            or (None if config.api_key_required else config.default_api_key)
        )

    def _get_client_params(self) -> dict[str, Any]:
        """The OpenAI client's parameters, with this provider's key.

        Raises:
            MissingAPIKeyError: If the provider needs a key and none is set.
        """
        config = OPENAI_COMPATIBLE_PROVIDERS[self.provider]
        self.api_key = self._configured_api_key(self.api_key, config)
        if self.api_key is None:
            raise MissingAPIKeyError(config.api_key_env, self.model)
        return super()._get_client_params()

    @staticmethod
    def _resolve_base_url(
        base_url: str | None,
        config: ProviderConfig,
        provider: str,
    ) -> str:
        """Resolve the base URL from explicit value, env var, or default.

        Args:
            base_url: Explicitly provided base URL.
            config: Provider configuration.
            provider: Provider name (used for special handling like Ollama).

        Returns:
            The resolved base URL.
        """
        if base_url:
            resolved = base_url
        elif config.base_url_env:
            env_value = os.getenv(config.base_url_env)
            resolved = env_value if env_value else config.base_url
        else:
            resolved = config.base_url

        if provider in ("ollama", "ollama_chat"):
            resolved = _normalize_ollama_base_url(resolved)

        return resolved

    @staticmethod
    def _resolve_headers(
        headers: dict[str, str] | None,
        config: ProviderConfig,
    ) -> dict[str, str] | None:
        """Merge user headers with provider default headers.

        Args:
            headers: User-provided headers.
            config: Provider configuration.

        Returns:
            Merged headers dict, or None if empty.
        """
        if not config.default_headers and not headers:
            return None

        merged = dict(config.default_headers)
        if headers:
            merged.update(headers)

        return merged if merged else None

    def get_context_window_size(self) -> int:
        """Look the model up under its provider in the LiteLLM catalog first.

        The inherited lookup only searches OpenAI's map and bare model names,
        so path-style ids such as Fireworks' ``accounts/fireworks/models/<id>``
        never match and fall back to the default window.
        """
        if self.context_window_size is None:
            from crewai.llms.context_window import (
                CONTEXT_WINDOW_USAGE_RATIO,
                LLM_CONTEXT_WINDOW_SIZES,
            )

            prefix = _CATALOG_PROVIDER_PREFIXES.get(self.provider, self.provider)
            size = LLM_CONTEXT_WINDOW_SIZES.get(f"{prefix}/{self.model}")
            if size is not None:
                return int(size * CONTEXT_WINDOW_USAGE_RATIO)
        return super().get_context_window_size()

    def supports_function_calling(self) -> bool:
        """Check if the provider supports function calling.

        Delegates to the parent OpenAI implementation which handles
        edge cases like o1 models (which may be routed through
        OpenRouter or other compatible providers).

        Returns:
            Whether the model supports function calling.
        """
        return super().supports_function_calling()

    def get_context_window_size(self) -> int:
        """Get the context window size for the model.

        The catalog lists these providers' models under provider-qualified
        ids such as ``deepinfra/meta-llama/Llama-3.3-70B-Instruct``. When that
        exact entry exists it is used; otherwise the OpenAI lookup applies, so
        models the catalog does not list under this provider (for example
        self-hosted vLLM or Ollama models) keep their current window.

        Returns:
            The usable context window size in tokens.
        """
        from crewai.llms.context_window import (
            DEFAULT_CONTEXT_WINDOW_SIZE,
            LLM_CONTEXT_WINDOW_SIZES,
            resolve_context_window_size,
        )

        provider_model = f"{self.provider}/{self.model}"
        if provider_model not in LLM_CONTEXT_WINDOW_SIZES:
            return super().get_context_window_size()
        return resolve_context_window_size(
            provider_model,
            LLM_CONTEXT_WINDOW_SIZES,
            default=DEFAULT_CONTEXT_WINDOW_SIZE,
            configured=self.context_window_size,
        )
