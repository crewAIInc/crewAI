from concurrent.futures import ThreadPoolExecutor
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
            of the apps; it names every one.
    """
    selectors = [ApplicationSelector.from_string(app) for app in apps]
    builtin = [selector for selector in selectors if selector.connection_id is None]
    batches = [
        [selector] for selector in selectors if selector.connection_id is not None
    ]
    if builtin:
        batches.insert(0, builtin)
    if not batches:
        return []

    with ThreadPoolExecutor(
        max_workers=min(len(batches), _MAX_PARALLEL_REQUESTS)
    ) as pool:
        # The integration token lives in a ContextVar; a worker thread sees it
        # only when the request runs in a copy of the caller's context.
        futures = [
            pool.submit(contextvars.copy_context().run, _get_actions, batch)
            for batch in batches
        ]

    batch_tools: list[list[CrewAIPlatformActionTool]] = []
    missing_apps: list[str] = []
    for future in futures:
        try:
            client, tool_infos = future.result()
        except PlatformAppsUnavailableError as error:
            missing_apps.extend(error.missing_apps)
            continue
        batch_tools.append(
            [CrewAIPlatformActionTool(info, client=client) for info in tool_infos]
        )
    if missing_apps:
        raise PlatformAppsUnavailableError(list(dict.fromkeys(missing_apps)))

    # AMP groups one request's actions by app in its own order; put each app's
    # actions back at its selector. Apps AMP names differently go last.
    builtin_tools: dict[str, list[CrewAIPlatformActionTool]] = {}
    if builtin:
        for tool in batch_tools.pop(0):
            builtin_tools.setdefault(tool.app, []).append(tool)
    connection_tools = iter(batch_tools)

    tools: list[BaseTool] = []
    for selector in selectors:
        if selector.connection_id is None:
            tools.extend(builtin_tools.pop(selector.app, []))
        else:
            tools.extend(next(connection_tools))
    for remaining in builtin_tools.values():
        tools.extend(remaining)
    return tools


def _get_actions(
    selectors: list[ApplicationSelector],
) -> tuple[IntegrationsClient, list[ToolInfo]]:
    client = client_for_selector(selectors[0])
    return client, client.get_actions(selectors)
