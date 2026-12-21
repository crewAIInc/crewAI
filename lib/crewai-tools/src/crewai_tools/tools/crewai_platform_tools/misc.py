import os

from crewai.context import get_platform_integration_token as get_context_token


def get_platform_integration_token() -> str:
    """Get the Platform integration token for the current context.

    The token set with ``crewai.context.platform_context`` comes first, then the
    ``CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN`` and
    ``CREWAI_PLATFORM_INTEGRATION_TOKEN`` environment variables.
    """
    token = get_context_token() or os.getenv("CREWAI_PLATFORM_INTEGRATION_TOKEN", "")
    if not token:
        raise ValueError(
            "No Enterprise Action Auth Token found, please set the "
            "CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN environment variable"
        )
    return token
