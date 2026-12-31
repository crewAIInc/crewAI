"""Usage metrics tracking for CrewAI execution.

This module provides models for tracking token usage and request metrics
during crew and agent execution.
"""

from typing import Any

from pydantic import BaseModel, Field
from typing_extensions import Self


def _coerce_int(value: Any) -> int:
    if value is None:
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _first_int(usage_data: dict[str, Any], *keys: str) -> int:
    """Return the first integer-coercible value from ``usage_data`` under any
    of ``keys``. Falls back to ``0`` when nothing matches."""
    for key in keys:
        coerced = _coerce_int(usage_data.get(key))
        if coerced:
            return coerced
    return 0


def _nested_int(usage_data: dict[str, Any], container_key: str, key: str) -> int:
    """Return ``usage_data[container_key][key]`` as an int, or ``0``.

    Providers nest sub-counts under ``*_details`` objects (dicts after
    serialization, attribute objects before it); accept both shapes.
    """
    container = usage_data.get(container_key)
    if isinstance(container, dict):
        return _coerce_int(container.get(key))
    return _coerce_int(getattr(container, key, None))


class UsageMetrics(BaseModel):
    """Track usage metrics for crew execution.

    Attributes:
        total_tokens: Total number of tokens used.
        prompt_tokens: Number of tokens used in prompts.
        cached_prompt_tokens: Number of cached prompt tokens used.
        completion_tokens: Number of tokens used in completions.
        successful_requests: Number of successful requests made.
    """

    total_tokens: int = Field(default=0, description="Total number of tokens used.")
    prompt_tokens: int = Field(
        default=0, description="Number of tokens used in prompts."
    )
    cached_prompt_tokens: int = Field(
        default=0, description="Number of cached prompt tokens used."
    )
    completion_tokens: int = Field(
        default=0, description="Number of tokens used in completions."
    )
    reasoning_tokens: int = Field(
        default=0,
        description="Number of reasoning/thinking tokens (e.g. OpenAI o-series, Gemini thinking).",
    )
    cache_creation_tokens: int = Field(
        default=0,
        description="Number of cache creation tokens (e.g. Anthropic cache writes).",
    )
    successful_requests: int = Field(
        default=0, description="Number of successful requests made."
    )

    def add_usage_metrics(self, usage_metrics: Self) -> None:
        """Add usage metrics from another UsageMetrics object.

        Args:
            usage_metrics: The usage metrics to add.
        """
        self.total_tokens += usage_metrics.total_tokens
        self.prompt_tokens += usage_metrics.prompt_tokens
        self.cached_prompt_tokens += usage_metrics.cached_prompt_tokens
        self.completion_tokens += usage_metrics.completion_tokens
        self.reasoning_tokens += usage_metrics.reasoning_tokens
        self.cache_creation_tokens += usage_metrics.cache_creation_tokens
        self.successful_requests += usage_metrics.successful_requests

    def delta_since(self, baseline: Self) -> Self:
        """Return the per-call usage accrued since ``baseline`` was captured.

        Both objects must come from the same monotonically increasing
        accumulator (e.g. an LLM instance's lifetime counters). Differences
        are clamped at zero so a reset accumulator can't produce negative
        usage.

        Args:
            baseline: A snapshot of the same accumulator taken earlier.

        Returns:
            A new UsageMetrics with the field-wise difference.
        """
        return type(self)(
            total_tokens=max(0, self.total_tokens - baseline.total_tokens),
            prompt_tokens=max(0, self.prompt_tokens - baseline.prompt_tokens),
            cached_prompt_tokens=max(
                0, self.cached_prompt_tokens - baseline.cached_prompt_tokens
            ),
            completion_tokens=max(
                0, self.completion_tokens - baseline.completion_tokens
            ),
            reasoning_tokens=max(0, self.reasoning_tokens - baseline.reasoning_tokens),
            cache_creation_tokens=max(
                0, self.cache_creation_tokens - baseline.cache_creation_tokens
            ),
            successful_requests=max(
                0, self.successful_requests - baseline.successful_requests
            ),
        )

    @staticmethod
    def _has_unreconciled_anthropic_cache_keys(usage_data: dict[str, Any]) -> bool:
        """Detect raw Anthropic usage that still splits cache from ``input_tokens``.

        The native ``AnthropicCompletion`` provider folds cache read/creation
        counters into ``input_tokens`` before usage reaches this normalizer.
        LiteLLM and flow-level event aggregation can still deliver the raw
        Anthropic API shape, where ``input_tokens`` is only the uncached
        portion and cache counters arrive as separate keys. Without
        reconciling here, ``prompt_tokens`` and ``total_tokens`` undercount
        billed usage on cached Anthropic workloads.
        """
        return "input_tokens" in usage_data and (
            "cache_read_input_tokens" in usage_data
            or "cache_creation_input_tokens" in usage_data
        )

    @staticmethod
    def _resolve_billed_prompt_tokens(usage_data: dict[str, Any]) -> int:
        """Return the full billed prompt/input token count for a usage dict."""
        if UsageMetrics._has_unreconciled_anthropic_cache_keys(usage_data):
            return (
                _coerce_int(usage_data.get("input_tokens"))
                + _coerce_int(usage_data.get("cache_read_input_tokens"))
                + _coerce_int(usage_data.get("cache_creation_input_tokens"))
            )

        if "inputTokens" in usage_data:
            # Bedrock Converse: ``inputTokens`` excludes cache reads/writes.
            return (
                _coerce_int(usage_data.get("inputTokens"))
                + _coerce_int(usage_data.get("cacheReadInputTokens"))
                + _coerce_int(usage_data.get("cacheWriteInputTokens"))
            )

        return _first_int(
            usage_data, "prompt_tokens", "prompt_token_count", "input_tokens"
        )

    @classmethod
    def from_provider_dict(cls, usage_data: dict[str, Any] | None) -> Self | None:
        """Normalize a provider's raw usage dict into a ``UsageMetrics``.

        Accepts the full set of key aliases CrewAI providers emit:
        ``prompt_tokens`` / ``prompt_token_count`` (Gemini) / ``input_tokens``
        (Anthropic), and the equivalent completion / cached-prompt aliases.
        Mirrors ``BaseLLM._track_token_usage_internal`` so per-LLM totals,
        flow-level aggregation, and OTel spans agree on every provider.

        Returns ``None`` for missing/empty input so callers can decide
        whether to skip the event entirely or treat it as a zero-token
        successful request.
        """
        if not usage_data:
            return None

        prompt_tokens = cls._resolve_billed_prompt_tokens(usage_data)
        completion_tokens = _first_int(
            usage_data,
            "completion_tokens",
            "candidates_token_count",
            "output_tokens",
            "outputTokens",
        )
        cached_prompt_tokens = _first_int(
            usage_data,
            "cached_tokens",
            "cached_prompt_tokens",
            "cache_read_input_tokens",
            "cacheReadInputTokens",
        )
        if not cached_prompt_tokens:
            # Raw OpenAI shapes nest the cached sub-count: Chat Completions
            # under prompt_tokens_details, Responses under
            # input_tokens_details. It is part of prompt_tokens already, so
            # it is reported but never added to the totals.
            cached_prompt_tokens = _nested_int(
                usage_data, "prompt_tokens_details", "cached_tokens"
            ) or _nested_int(usage_data, "input_tokens_details", "cached_tokens")

        reasoning_tokens = (
            _coerce_int(usage_data.get("reasoning_tokens"))
            or _nested_int(usage_data, "completion_tokens_details", "reasoning_tokens")
            or _nested_int(usage_data, "output_tokens_details", "reasoning_tokens")
        )

        cache_creation_tokens = _coerce_int(
            usage_data.get("cache_creation_tokens")
        ) or _coerce_int(
            usage_data.get("cache_creation_input_tokens")
            or usage_data.get("cacheWriteInputTokens")
        )

        return cls(
            total_tokens=prompt_tokens + completion_tokens,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_prompt_tokens=cached_prompt_tokens,
            reasoning_tokens=reasoning_tokens,
            cache_creation_tokens=cache_creation_tokens,
            successful_requests=1,
        )
