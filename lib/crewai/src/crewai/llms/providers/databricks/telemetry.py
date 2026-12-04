"""Identifies the Databricks provider's own requests.

Set only on this provider's requests (SDK ``Config(product=..., product_version=...)``
and the Databricks Unity Gateway clients), never through the SDK's process-wide
registry, so the host application's own Databricks SDK traffic is unchanged.
"""

from __future__ import annotations

from typing import Final

from crewai_core.version import get_crewai_version


#: Product identifier for this integration's requests.
USER_AGENT_PRODUCT: Final[str] = "crewai_oss"


def user_agent_version() -> str:
    """Return the crewAI version sent with the identifier (``"unknown"`` if absent)."""
    return get_crewai_version() or "unknown"


def user_agent() -> str:
    """Return the ``<product>/<version>`` identifier for this integration's requests."""
    return f"{USER_AGENT_PRODUCT}/{user_agent_version()}"


def with_user_agent(existing: str | None) -> str:
    """Prefix ``existing`` (the client SDK's own value) with this integration's, once.

    The client SDK's identifier (``OpenAI/Python 2.x``, ``Anthropic/Python``, ...)
    is kept as a suffix.
    """
    ua = user_agent()
    existing = (existing or "").strip()
    if not existing:
        return ua
    if existing.startswith(f"{USER_AGENT_PRODUCT}/"):
        return existing
    return f"{ua} {existing}"
