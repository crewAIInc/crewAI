from __future__ import annotations

from typing import TYPE_CHECKING, Any, Generic, TypeGuard, TypeVar

from pydantic import BaseModel

from crewai.utilities.logger_utils import suppress_warnings


if TYPE_CHECKING:
    from crewai.agent import Agent
    from crewai.llm import LLM
    from crewai.llms.base_llm import BaseLLM
    from crewai.utilities.types import LLMMessage


T = TypeVar("T", bound=BaseModel)


def _is_valid_llm(llm: Any) -> TypeGuard[str | LLM | BaseLLM]:
    """Type guard to ensure LLM is valid and not None.

    Args:
        llm: The LLM to validate

    Returns:
        True if LLM is valid (string or has model attribute), False otherwise
    """
    return llm is not None and (isinstance(llm, str) or hasattr(llm, "model"))


class InternalInstructor(Generic[T]):
    """Class that wraps an agent LLM with instructor for structured output generation.

    Attributes:
        content: The content to be processed
        model: The Pydantic model class for the response
        agent: The agent with LLM
        llm: The LLM instance or model name
    """

    def __init__(
        self,
        content: str,
        model: type[T],
        agent: Agent | None = None,
        llm: LLM | BaseLLM | str | None = None,
    ) -> None:
        """Initialize InternalInstructor.

        Args:
            content: The content to be processed
            model: The Pydantic model class for the response
            agent: The agent with LLM
            llm: The LLM instance or model name
        """
        self.content = content
        self.agent = agent
        self.model = model
        self.llm = llm or (agent.function_calling_llm or agent.llm if agent else None)

        with suppress_warnings():
            try:
                import instructor
            except ImportError as e:
                raise ImportError(
                    "instructor is required for structured output through LiteLLM; "
                    "install it with: pip install 'crewai[litellm]'"
                ) from e

            if (
                self.llm is not None
                and hasattr(self.llm, "is_litellm")
                and self.llm.is_litellm
            ):
                from litellm import completion

                self._client = instructor.from_litellm(completion)
            else:
                self._client = self._create_instructor_client()

    def _create_instructor_client(self) -> Any:
        """Create instructor client using the modern from_provider pattern.

        Returns:
            Instructor client configured for the LLM provider

        Raises:
            ValueError: If the provider is not supported
        """
        import instructor

        if isinstance(self.llm, str):
            model_string = self.llm
        elif self.llm is not None and hasattr(self.llm, "model"):
            model_string = self.llm.model
        else:
            raise ValueError("LLM must be a string or have a model attribute")

        if isinstance(self.llm, str):
            provider = self._extract_provider()
        elif self.llm is not None and hasattr(self.llm, "provider"):
            provider = self.llm.provider
        else:
            provider = "openai"  # Default fallback

        extra_kwargs: dict[str, Any] = {}
        if self.llm is not None and not isinstance(self.llm, str):
            for attr in ("base_url", "api_key"):
                value = getattr(self.llm, attr, None)
                if value is not None:
                    extra_kwargs[attr] = value

        qualified_model = (
            model_string
            if not provider or model_string.startswith(f"{provider}/")
            else f"{provider}/{model_string}"
        )
        return instructor.from_provider(qualified_model, **extra_kwargs)

    def _extract_provider(self) -> str:
        """Extract provider from LLM model name.

        Returns:
            Provider name (e.g., 'openai', 'anthropic', etc.)
        """
        if self.llm is not None and hasattr(self.llm, "provider") and self.llm.provider:
            return self.llm.provider

        if isinstance(self.llm, str):
            return self.llm.partition("/")[0] if "/" in self.llm else "openai"
        if self.llm is not None and hasattr(self.llm, "model"):
            model = self.llm.model
            return model.partition("/")[0] if "/" in model else "openai"
        return "openai"

    def to_json(self) -> str:
        """Convert the structured output to JSON format.

        Returns:
            JSON string representation of the structured output
        """
        pydantic_model = self.to_pydantic()
        return pydantic_model.model_dump_json(indent=2)

    def to_pydantic(self) -> T:
        """Generate structured output using the specified Pydantic model.

        Returns:
            Instance of the specified Pydantic model with structured data

        Raises:
            ValueError: If LLM is not provided or invalid, or if a hook blocked
                the call by returning ``False``.
            HookAborted: If a hook denied the call.
        """
        return self._client.chat.completions.create(  # type: ignore[no-any-return]
            **self._request_kwargs()
        )

    def to_pydantic_with_completion(self) -> tuple[T, Any]:
        """Generate structured output and return the raw provider completion too.

        The completion carries the token usage of the call, summed across
        instructor's retries, which ``to_pydantic`` discards.

        Returns:
            Tuple of the Pydantic model instance and the raw completion

        Raises:
            ValueError: If LLM is not provided or invalid, or if a hook blocked
                the call by returning ``False``.
            HookAborted: If a hook denied the call.
        """
        return self._client.chat.completions.create_with_completion(  # type: ignore[no-any-return]
            **self._request_kwargs()
        )

    def _request_kwargs(self) -> dict[str, Any]:
        """Validate the LLM, dispatch before-call hooks and build the request."""
        from crewai.llms.base_llm import BaseLLM

        messages: list[LLMMessage] = [{"role": "user", "content": self.content}]

        if not _is_valid_llm(self.llm):
            raise ValueError(
                "LLM must be provided and have a model attribute or be a string"
            )

        if isinstance(self.llm, str):
            model_name = self.llm
        else:
            model_name = self.llm.model

        if isinstance(self.llm, BaseLLM):
            # This reaches the provider client directly, so the hooks the LLM
            # layer would have dispatched are dispatched here instead.
            self.llm._invoke_before_llm_call_hooks(messages, self.agent)

        return {"model": model_name, "response_model": self.model, "messages": messages}
