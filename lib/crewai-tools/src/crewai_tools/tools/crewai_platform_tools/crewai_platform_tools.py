from concurrent.futures import Future, ThreadPoolExecutor
import contextvars

from crewai.tools import BaseTool
from crewai_core.platform_apps import PlatformAppsUnavailableError

from crewai_tools.tools.crewai_platform_tools.crewai_platform_action_tool import (
    CrewAIPlatformActionTool,
)
from crewai_tools.tools.crewai_platform_tools.integrations_client import (
    ApplicationSelector,
    IntegrationsClient,
    ToolInfo,
    client_for_selector,
)


# Clipper lists one application per request, so connection selectors are
# fetched in parallel; this bounds how many requests one agent sends at once.
_MAX_PARALLEL_REQUESTS = 10

_Listing = tuple[IntegrationsClient, list[ToolInfo]]


def CrewaiPlatformTools(  # noqa: N802
    apps: list[str],
) -> list[BaseTool]:
    """Factory function that returns crewai platform tools.

    Selectors without a connection are resolved in one request; selectors with
    a connection are resolved in parallel.

    Args:
        apps: List of platform apps to get tools that are available on the platform.

    Returns:
        A list of BaseTool instances for platform actions, in the order of
        ``apps``.

    Raises:
        PlatformAppsUnavailableError: CrewAI AMP could not resolve one or more
            of the apps; it names every one and the selectors it refused.
    """
    selectors = [ApplicationSelector.from_string(app) for app in apps]
    builtin = [
        i for i, selector in enumerate(selectors) if selector.connection_id is None
    ]
    listings: dict[int, Future[_Listing]] = {}
    batch_error: PlatformAppsUnavailableError | None = None

    with ThreadPoolExecutor(max_workers=_MAX_PARALLEL_REQUESTS) as pool:

        def submit(batch: list[ApplicationSelector]) -> Future[_Listing]:
            # The integration token lives in a ContextVar; a worker thread sees
            # it only when the request runs in a copy of the caller's context.
            return pool.submit(contextvars.copy_context().run, _get_actions, batch)

        batch = submit([selectors[i] for i in builtin]) if builtin else None
        for i, selector in enumerate(selectors):
            if selector.connection_id is not None:
                listings[i] = submit([selector])
        if batch is not None:
            try:
                client, tool_infos = batch.result()
            except PlatformAppsUnavailableError as error:
                batch_error = error
            else:
                for i in builtin:
                    answered = [
                        info for info in tool_infos if _answers(selectors[i], info)
                    ]
                    # AMP reports a missing app only when no requested action of
                    # it matched, and it may file actions under another name for
                    # the app; ask about a selector the batch did not answer alone.
                    listings[i] = (
                        _done((client, answered))
                        if answered
                        else submit([selectors[i]])
                    )

    tools: list[BaseTool] = []
    missing_apps: list[str] = []
    refused: list[str] = []
    if batch_error is not None:
        missing_apps.extend(batch_error.missing_apps)
        refused.extend(apps[i] for i in builtin if apps[i] in batch_error.missing_apps)
    for i in sorted(listings):
        try:
            client, tool_infos = listings[i].result()
        except PlatformAppsUnavailableError as error:
            missing_apps.extend(error.missing_apps)
            refused.append(apps[i])
            continue
        tools.extend(
            CrewAIPlatformActionTool(info, client=client) for info in tool_infos
        )

    if missing_apps:
        raise PlatformAppsUnavailableError(
            list(dict.fromkeys(missing_apps)), selectors=refused
        )
    return tools


def _get_actions(selectors: list[ApplicationSelector]) -> _Listing:
    client = client_for_selector(selectors[0])
    return client, client.get_actions(selectors)


def _answers(selector: ApplicationSelector, info: ToolInfo) -> bool:
    """Whether AMP lists this action for this selector when asked about it alone.

    Stricter than AMP, which also resolves app and action aliases; a selector
    this misses is asked about on its own instead.
    """
    if info.app.lower() != selector.app.lower():
        return False
    return selector.action is None or selector.action.lower() in info.action.lower()


def _done(listing: _Listing) -> Future[_Listing]:
    future: Future[_Listing] = Future()
    future.set_result(listing)
    return future
