"""The CLI's side of temporary AMP accounts (`crewai_core.auth.placeholder`):
using one for `crewai deploy` and `crewai eval --models`, and saying so when AMP
no longer accepts one."""

from __future__ import annotations

from crewai_core.auth.placeholder import (
    Placeholder,
    PlaceholderRefusedError,
    PlaceholderSource,
    announce_created,
    create_placeholder,
    forget_placeholder,
    may_create_placeholder,
    origin_of,
    saved_placeholder,
)
from crewai_core.telemetry import Telemetry
import httpx
from rich.console import Console
from rich.text import Text

from crewai_cli.plus_api import PlusAPI


REJECTED = (
    "CrewAI AMP no longer accepts the temporary account (it expired or was "
    "removed), so it was discarded."
)
console = Console()


def discard_rejected_placeholder() -> None:
    """AMP answered 401 to the temporary account: say so and drop it."""
    Telemetry().feature_usage_span("placeholder:rejected")
    forget_placeholder()
    console.print(Text(REJECTED), style="yellow")


def placeholder_for(base_url: str, *, source: PlaceholderSource) -> Placeholder | None:
    """The temporary account to use with BASE_URL's AMP: the saved one, else a
    new one when this caller may have one. None means "log in first": the caller
    shows its usual message, and crewai_core counts why no account was made."""
    saved = saved_placeholder(base_url)
    if saved is not None or not may_create_placeholder(base_url):
        return saved
    try:
        placeholder = create_placeholder(base_url, source=source)
    except (httpx.HTTPError, PlaceholderRefusedError):
        return None
    announce_created(placeholder)
    return placeholder


def placeholder_client(placeholder: Placeholder, base_url: str) -> PlusAPI:
    """A client for BASE_URL that carries the temporary account."""
    if origin_of(base_url) != placeholder.origin:
        raise ValueError("The temporary account was issued by another CrewAI AMP")
    return PlusAPI(
        api_key=placeholder.token,
        base_url=base_url,
        organization_id=placeholder.organization_uuid,
    )
