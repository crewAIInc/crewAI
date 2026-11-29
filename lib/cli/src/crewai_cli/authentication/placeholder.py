"""The CLI's side of temporary AMP accounts (`crewai_core.auth.placeholder`):
using one for `crewai deploy` and `crewai eval --models`, and saying why when
AMP does not create or accept one."""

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


NOT_CREATED = "A temporary CrewAI account could not be created: {reason}."
REJECTED = (
    "CrewAI AMP no longer accepts the temporary account (it expired or was "
    "removed), so it was discarded."
)
_REFUSALS = {
    429: "the limit for new temporary accounts was reached, try again later",
    503: "temporary accounts are not available right now",
    403: "temporary accounts are not available from this network",
}

console = Console()


def discard_rejected_placeholder() -> None:
    """AMP answered 401 to the temporary account: say so and drop it."""
    Telemetry().feature_usage_span("placeholder:rejected")
    forget_placeholder()
    console.print(Text(REJECTED), style="yellow")


def placeholder_for(base_url: str, *, source: PlaceholderSource) -> Placeholder | None:
    """The temporary account to use with BASE_URL's AMP: the saved one, else a
    new one when this caller may have one. None means "log in first", with one
    line saying why when AMP did not create one."""
    saved = saved_placeholder(base_url)
    if saved is not None or not may_create_placeholder(base_url):
        return saved
    try:
        placeholder = create_placeholder(base_url, source=source)
    except httpx.HTTPError as error:
        _say_not_created(f"could not reach CrewAI AMP ({type(error).__name__})")
        return None
    except PlaceholderRefusedError as refused:
        _say_not_created(
            _REFUSALS.get(refused.status_code)
            or (
                "CrewAI AMP's answer was not a usable account"
                if refused.status_code == 201
                else f"CrewAI AMP answered {refused.status_code}"
            )
        )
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


def _say_not_created(reason: str) -> None:
    console.print(Text(NOT_CREATED.format(reason=reason)), style="yellow")
