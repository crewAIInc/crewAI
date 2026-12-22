from dataclasses import FrozenInstanceError
from typing import Any
from unittest.mock import Mock, call, patch
from uuid import UUID

import pytest
from requests.exceptions import JSONDecodeError

from crewai_tools.tools.crewai_platform_tools.integrations_client import (
    ApplicationSelector,
    ClipperClient,
    IntegrationsClient,
    LegacyClient,
    ToolExecutionFailure,
    ToolExecutionSuccess,
    ToolInfo,
)


@patch.dict(
    "os.environ",
    {
        "CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token",
        "CREWAI_DEPLOYMENT_INSTANCE_UUID": "deployment-instance-id",
        "CREWAI_FACTORY": "false",
        "CREWAI_PLUS_URL": "https://platform.example.test/",
    },
)
@patch(
    "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.get"
)
def test_clipper_client_discovers_selected_actions(mock_get: Mock) -> None:
    index_response = Mock()
    index_response.raise_for_status.return_value = None
    index_response.json.return_value = {
        "data": [
            {
                "slug": "create_issue",
                "description": "Create a GitHub issue",
                "input_schema": {"type": "object"},
            }
        ]
    }
    show_response = Mock()
    show_response.raise_for_status.return_value = None
    show_response.json.return_value = {
        "data": {
            "slug": "create_issue",
            "description": "Create a GitHub issue",
            "input_schema": {"type": "object"},
        }
    }
    mock_get.side_effect = [index_response, show_response]
    connection_id = UUID("550e8400-e29b-41d4-a716-446655440000")

    tools = ClipperClient(base_url="https://configured.example.test/").get_actions(
        [
            ApplicationSelector.from_string(f"github@{connection_id}"),
            ApplicationSelector.from_string("github/create_issue"),
        ]
    )

    expected_tool = ToolInfo(
        app="github",
        action="create_issue",
        connection_id=connection_id,
        description="Create a GitHub issue",
        parameters={"type": "object"},
    )
    assert tools == [
        expected_tool,
        ToolInfo(
            app="github",
            action="create_issue",
            connection_id=None,
            description="Create a GitHub issue",
            parameters={"type": "object"},
        ),
    ]
    headers = {
        "Authorization": "Bearer test_token",
        "X-Crewai-Deployment-Instance-Id": "deployment-instance-id",
    }
    assert mock_get.call_args_list == [
        call(
            "https://configured.example.test/clipper/v1/applications/github/tools",
            headers=headers,
            params={"connection_id": str(connection_id)},
            timeout=30,
            verify=True,
        ),
        call(
            "https://configured.example.test/clipper/v1/applications/github/tools/create_issue",
            headers=headers,
            params={},
            timeout=30,
            verify=True,
        ),
    ]
    index_response.raise_for_status.assert_called_once_with()
    show_response.raise_for_status.assert_called_once_with()


@pytest.mark.parametrize(
    ("factory_value", "verify"),
    [
        (None, True),
        ("false", True),
        ("FALSE", True),
        ("true", False),
        ("TRUE", False),
    ],
)
@patch.dict(
    "os.environ",
    {
        "CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token",
        "CREWAI_DEPLOYMENT_INSTANCE_UUID": "deployment-instance-id",
    },
)
@patch(
    "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.get"
)
def test_clipper_client_preserves_discovery_ssl_behavior(
    mock_get: Mock,
    factory_value: str | None,
    verify: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if factory_value is None:
        monkeypatch.delenv("CREWAI_FACTORY", raising=False)
    else:
        monkeypatch.setenv("CREWAI_FACTORY", factory_value)
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"data": []}
    mock_get.return_value = response

    ClipperClient().get_actions([ApplicationSelector.from_string("github")])

    assert mock_get.call_args.kwargs["verify"] is verify


@patch.dict(
    "os.environ",
    {
        "CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token",
        "CREWAI_DEPLOYMENT_INSTANCE_UUID": "deployment-instance-id",
        "CREWAI_FACTORY": "false",
        "CREWAI_PLUS_URL": "https://platform.example.test/",
    },
)
@patch(
    "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.post"
)
@pytest.mark.parametrize(
    ("arguments", "connection_id"),
    [
        ({}, UUID("550e8400-e29b-41d4-a716-446655440000")),
        (
            {
                "filters": {"labels": ["urgent"], "enabled": True},
                "values": [1, {"key": "value"}],
            },
            None,
        ),
    ],
)
def test_clipper_client_executes_action(
    mock_post: Mock,
    arguments: dict[str, Any],
    connection_id: UUID | None,
) -> None:
    response = Mock(status_code=200)
    response.json.return_value = {"data": {"output": {"issue": 42}}}
    mock_post.return_value = response
    tool = ToolInfo(
        app="github",
        action="create_issue",
        connection_id=connection_id,
        description="Create an issue",
        parameters={},
    )

    result = ClipperClient().execute_action(tool, arguments)

    assert result == ToolExecutionSuccess(output={"issue": 42})
    expected_payload: dict[str, Any] = {"arguments": arguments}
    if connection_id is not None:
        expected_payload["connection_id"] = str(connection_id)
    mock_post.assert_called_once_with(
        "https://platform.example.test/clipper/v1/applications/github/tools/create_issue/execute",
        headers={
            "Authorization": "Bearer test_token",
            "X-Crewai-Deployment-Instance-Id": "deployment-instance-id",
        },
        json=expected_payload,
        timeout=60,
        verify=True,
    )


@patch.dict(
    "os.environ",
    {
        "CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token",
        "CREWAI_DEPLOYMENT_INSTANCE_UUID": "deployment-instance-id",
        "CREWAI_FACTORY": "false",
        "CREWAI_PLUS_URL": "https://platform.example.test/",
    },
)
@patch(
    "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.post"
)
@pytest.mark.parametrize(
    ("status_code", "code", "detail", "retryable"),
    [
        (
            422,
            "tool_execution_failed",
            "The provider rejected the request.",
            False,
        ),
        (
            503,
            "service_unavailable",
            "The tool provider is unavailable.",
            True,
        ),
    ],
)
def test_clipper_client_normalizes_execution_failure(
    mock_post: Mock,
    status_code: int,
    code: str,
    detail: str,
    retryable: bool,
) -> None:
    response = Mock(status_code=status_code)
    response.json.return_value = {
        "errors": [
            {
                "code": code,
                "detail": detail,
            }
        ]
    }
    mock_post.return_value = response
    tool = ToolInfo(
        app="github",
        action="create_issue",
        connection_id=None,
        description="Create an issue",
        parameters={},
    )

    result = ClipperClient().execute_action(tool, {"title": "Contract test"})

    assert result == ToolExecutionFailure(
        message=detail,
        code=code,
        retryable=retryable,
    )


@patch.dict(
    "os.environ",
    {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token"},
    clear=True,
)
@patch(
    "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.post"
)
def test_clipper_client_normalizes_non_json_service_failure(
    mock_post: Mock,
) -> None:
    response = Mock(status_code=503)
    response.json.side_effect = JSONDecodeError("Expecting value", "", 0)
    mock_post.return_value = response
    tool = ToolInfo(
        app="github",
        action="create_issue",
        connection_id=None,
        description="Create an issue",
        parameters={},
    )

    result = ClipperClient().execute_action(tool, {"title": "Contract test"})

    assert result == ToolExecutionFailure(
        message="Upstream API request failed with status 503.",
        code="503",
        retryable=True,
    )


@patch.dict(
    "os.environ",
    {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token"},
    clear=True,
)
@patch(
    "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.get"
)
def test_clipper_client_discovers_without_deployment_instance_uuid(
    mock_get: Mock,
) -> None:
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"data": []}
    mock_get.return_value = response

    assert ClipperClient().get_actions(
        [ApplicationSelector.from_string("github")]
    ) == []
    assert mock_get.call_args.kwargs["headers"] == {
        "Authorization": "Bearer test_token"
    }


@patch.dict(
    "os.environ",
    {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token"},
    clear=True,
)
@patch(
    "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.post"
)
def test_clipper_client_executes_without_deployment_instance_uuid(
    mock_post: Mock,
) -> None:
    response = Mock(status_code=200)
    response.json.return_value = {"data": {"output": {"issue": 42}}}
    mock_post.return_value = response
    tool = ToolInfo(
        app="github",
        action="create_issue",
        connection_id=None,
        description="Create an issue",
        parameters={},
    )

    result = ClipperClient().execute_action(tool, {})

    assert result == ToolExecutionSuccess(output={"issue": 42})
    assert mock_post.call_args.kwargs["headers"] == {
        "Authorization": "Bearer test_token"
    }


@patch.dict(
    "os.environ",
    {"CREWAI_DEPLOYMENT_INSTANCE_UUID": "deployment-instance-id"},
    clear=True,
)
@patch(
    "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.post"
)
def test_clipper_client_requires_platform_integration_token(
    mock_post: Mock,
) -> None:
    tool = ToolInfo(
        app="github",
        action="create_issue",
        connection_id=None,
        description="Create an issue",
        parameters={},
    )

    with pytest.raises(ValueError, match="CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN"):
        ClipperClient().execute_action(tool, {})

    mock_post.assert_not_called()


@patch.dict(
    "os.environ",
    {"CREWAI_PLATFORM_INTEGRATION_TOKEN": "old_token"},
    clear=True,
)
@patch(
    "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.post"
)
def test_clipper_client_supports_legacy_platform_integration_token(
    mock_post: Mock,
) -> None:
    response = Mock(status_code=200)
    response.json.return_value = {"data": {"output": {}}}
    mock_post.return_value = response
    tool = ToolInfo(
        app="github",
        action="create_issue",
        connection_id=None,
        description="Create an issue",
        parameters={},
    )

    ClipperClient().execute_action(tool, {})

    assert mock_post.call_args.kwargs["headers"] == {
        "Authorization": "Bearer old_token"
    }


@patch.dict(
    "os.environ",
    {
        "CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "new_token",
        "CREWAI_PLATFORM_INTEGRATION_TOKEN": "old_token",
    },
    clear=True,
)
@patch(
    "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.post"
)
def test_clipper_client_ignores_the_old_token_when_the_new_one_is_set(
    mock_post: Mock,
) -> None:
    response = Mock(status_code=200)
    response.json.return_value = {"data": {"output": {}}}
    mock_post.return_value = response
    tool = ToolInfo(
        app="github",
        action="create_issue",
        connection_id=None,
        description="Create an issue",
        parameters={},
    )

    ClipperClient().execute_action(tool, {})

    assert mock_post.call_args.kwargs["headers"]["Authorization"] == "Bearer new_token"


@patch.dict(
    "os.environ",
    {
        "CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "process_token",
        "CREWAI_PLATFORM_INTEGRATION_TOKEN": "old_token",
    },
    clear=True,
)
def test_the_callers_context_token_comes_before_the_environment() -> None:
    from crewai.context import platform_context

    from crewai_tools.tools.crewai_platform_tools.misc import (
        get_platform_integration_token,
    )

    with platform_context("caller_token"):
        assert get_platform_integration_token() == "caller_token"
    assert get_platform_integration_token() == "process_token"


@patch.dict("os.environ", {}, clear=True)
def test_a_missing_token_names_the_variable_to_set() -> None:
    from crewai_tools.tools.crewai_platform_tools.misc import (
        get_platform_integration_token,
    )

    with pytest.raises(
        ValueError,
        match="^No Enterprise Action Auth Token found, please set the "
        "CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN environment variable$",
    ):
        get_platform_integration_token()


@pytest.mark.parametrize("client_class", [LegacyClient, ClipperClient])
@patch.dict(
    "os.environ",
    {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "process_token"},
    clear=True,
)
@patch(
    "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.post"
)
def test_running_an_action_sends_the_callers_context_token(
    mock_post: Mock, client_class: type
) -> None:
    from crewai.context import platform_context

    response = Mock(status_code=200)
    response.json.return_value = {"data": {"output": {}}}
    mock_post.return_value = response
    tool = ToolInfo(
        app="github",
        action="create_issue",
        connection_id=None,
        description="Create an issue",
        parameters={},
    )

    with platform_context("caller_token"):
        client_class().execute_action(tool, {})

    assert (
        mock_post.call_args.kwargs["headers"]["Authorization"] == "Bearer caller_token"
    )


@patch.dict("os.environ", {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token"})
@patch(
    "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.get"
)
def test_legacy_client_normalizes_discovered_actions(mock_get: Mock) -> None:
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {
        "actions": {
            "github": [
                {
                    "name": "create_issue",
                    "description": "Create a GitHub issue",
                    "parameters": {
                        "type": "object",
                        "properties": {"title": {"type": "string"}},
                    },
                }
            ]
        }
    }
    mock_get.return_value = response
    tools = LegacyClient().get_actions(
        [ApplicationSelector.from_string("github/create_issue")]
    )

    assert tools == [
        ToolInfo(
            app="github",
            action="create_issue",
            connection_id=None,
            description="Create a GitHub issue",
            parameters={
                "type": "object",
                "properties": {"title": {"type": "string"}},
            },
        )
    ]
    response.raise_for_status.assert_called_once_with()
    assert mock_get.call_args.kwargs["params"] == {"apps": "github/create_issue"}


@patch.dict("os.environ", {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token"})
@patch(
    "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.get"
)
def test_legacy_client_sends_multiple_selectors_in_one_request(
    mock_get: Mock,
) -> None:
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {
        "actions": {
            "github": [
                {
                    "name": "create_issue",
                    "description": "Create a GitHub issue",
                    "parameters": {},
                }
            ]
        }
    }
    mock_get.return_value = response
    tools = LegacyClient().get_actions(
        [
            ApplicationSelector.from_string("github"),
            ApplicationSelector.from_string("github/create_issue"),
        ]
    )

    assert tools == [
        ToolInfo(
            app="github",
            action="create_issue",
            connection_id=None,
            description="Create a GitHub issue",
            parameters={},
        )
    ]
    assert mock_get.call_args.kwargs["params"] == {
        "apps": "github,github/create_issue"
    }


@patch.dict("os.environ", {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token"})
@patch(
    "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.get"
)
@pytest.mark.parametrize(
    "selector",
    [
        "share_point",
        "share_point/download_file_by_server_relative_url",
    ],
)
def test_legacy_client_accepts_canonicalized_actions(
    mock_get: Mock, selector: str
) -> None:
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {
        "actions": {
            "microsoft_sharepoint": [
                {
                    "name": "SHARE_POINT_DOWNLOAD_FILE_BY_SERVER_RELATIVE_URL",
                    "description": "Download a SharePoint file",
                    "parameters": {},
                }
            ]
        }
    }
    mock_get.return_value = response

    tools = LegacyClient().get_actions([ApplicationSelector.from_string(selector)])

    assert tools == [
        ToolInfo(
            app="microsoft_sharepoint",
            action="SHARE_POINT_DOWNLOAD_FILE_BY_SERVER_RELATIVE_URL",
            connection_id=None,
            description="Download a SharePoint file",
            parameters={},
        )
    ]


def test_tool_info_is_immutable() -> None:
    tool_info = ToolInfo(
        app="github",
        action="create_issue",
        connection_id=None,
        description="Create an issue",
        parameters={},
    )

    with pytest.raises(FrozenInstanceError):
        tool_info.action = "delete_issue"


@pytest.mark.parametrize(
    ("result", "field", "value"),
    [
        (ToolExecutionSuccess(output={"issue": 42}), "output", {"issue": 43}),
        (
            ToolExecutionFailure(
                message="Request failed", code="400", retryable=False
            ),
            "message",
            "Another failure",
        ),
    ],
)
def test_tool_execution_results_are_immutable(
    result: ToolExecutionSuccess | ToolExecutionFailure,
    field: str,
    value: Any,
) -> None:
    with pytest.raises(FrozenInstanceError):
        setattr(result, field, value)


def test_application_selector_is_immutable() -> None:
    selector = ApplicationSelector.from_string(
        "github/create_issue@550e8400-e29b-41d4-a716-446655440000"
    )

    assert selector.app == "github"
    assert selector.action == "create_issue"
    assert selector.connection_id == UUID("550e8400-e29b-41d4-a716-446655440000")
    with pytest.raises(FrozenInstanceError):
        selector.action = "delete_issue"


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("", "cannot be empty"),
        (
            "@550e8400-e29b-41d4-a716-446655440000",
            "application cannot be empty",
        ),
        ("github/", "action cannot be empty"),
        ("github@", "connection ID cannot be empty"),
        ("github@not-a-uuid", "connection ID must be a valid UUID"),
        (
            "github@550e8400-e29b-41d4-a716-446655440000/issues",
            "connection ID must be the last segment",
        ),
    ],
)
def test_application_selector_rejects_invalid_values(
    value: str, message: str
) -> None:
    with pytest.raises(ValueError) as error:
        ApplicationSelector.from_string(value)

    assert repr(value) in str(error.value)
    assert message in str(error.value)


@pytest.mark.parametrize(
    ("factory_value", "verify"),
    [
        (None, True),
        ("false", True),
        ("FALSE", True),
        ("true", False),
        ("TRUE", False),
    ],
)
@patch.dict("os.environ", {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token"})
@patch(
    "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.get"
)
def test_legacy_client_preserves_discovery_ssl_behavior(
    mock_get: Mock,
    factory_value: str | None,
    verify: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if factory_value is None:
        monkeypatch.delenv("CREWAI_FACTORY", raising=False)
    else:
        monkeypatch.setenv("CREWAI_FACTORY", factory_value)
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"actions": {}}
    mock_get.return_value = response

    LegacyClient().get_actions([ApplicationSelector.from_string("github")])

    assert mock_get.call_args.kwargs["verify"] is verify


@patch.dict("os.environ", {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token"})
@patch(
    "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.post"
)
@pytest.mark.parametrize(
    ("arguments", "integration"),
    [({"title": "Contract test"}, {"title": "Contract test"}), ({}, {"_noop": True})],
)
def test_legacy_client_preserves_execution_request(
    mock_post: Mock,
    arguments: dict[str, Any],
    integration: dict[str, Any],
) -> None:
    response = Mock(status_code=200)
    response.json.return_value = {"issue": 42}
    mock_post.return_value = response
    tool_info = ToolInfo(
        app="github",
        action="create_issue",
        connection_id=UUID("550e8400-e29b-41d4-a716-446655440000"),
        description="Create an issue",
        parameters={},
    )

    client: IntegrationsClient = LegacyClient()
    result = client.execute_action(tool_info, arguments)

    assert result == ToolExecutionSuccess(output={"issue": 42})
    mock_post.assert_called_once()
    assert mock_post.call_args.kwargs["url"].endswith(
        "/actions/create_issue/execute"
    )
    assert mock_post.call_args.kwargs["headers"] == {
        "Authorization": "Bearer test_token",
        "Content-Type": "application/json",
    }
    assert mock_post.call_args.kwargs["json"] == {"integration": integration}
    assert mock_post.call_args.kwargs["timeout"] == 60
    assert mock_post.call_args.kwargs["allow_redirects"] is False


@patch.dict("os.environ", {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token"})
@patch(
    "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.post"
)
@pytest.mark.parametrize(
    ("response_data", "status_code", "message", "retryable"),
    [
        ({"error": {"message": "Invalid issue"}}, 400, "Invalid issue", False),
        ({"error": "Rate limited"}, 429, "Rate limited", False),
        (["Service unavailable"], 503, "['Service unavailable']", True),
        ({"reason": "Unknown"}, 500, '{"reason": "Unknown"}', True),
    ],
)
def test_legacy_client_normalizes_execution_failures(
    mock_post: Mock,
    response_data: Any,
    status_code: int,
    message: str,
    retryable: bool,
) -> None:
    response = Mock(status_code=status_code)
    response.json.return_value = response_data
    mock_post.return_value = response
    tool_info = ToolInfo(
        app="github",
        action="create_issue",
        connection_id=None,
        description="Create an issue",
        parameters={},
    )

    result = LegacyClient().execute_action(tool_info, {"title": "Contract test"})

    assert result == ToolExecutionFailure(
        message=message,
        code=str(status_code),
        retryable=retryable,
    )


@patch.dict("os.environ", {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token"})
@patch(
    "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.post"
)
def test_legacy_client_treats_redirect_as_execution_failure(
    mock_post: Mock,
) -> None:
    response = Mock(status_code=302)
    response.json.return_value = {"error": {"message": "Redirected"}}
    mock_post.return_value = response
    tool_info = ToolInfo(
        app="github",
        action="create_issue",
        connection_id=None,
        description="Create an issue",
        parameters={},
    )

    result = LegacyClient().execute_action(tool_info, {})

    assert result == ToolExecutionFailure(
        message="Redirected",
        code="302",
        retryable=False,
    )


# Apps CrewAI AMP cannot resolve


def amp_answer(status: int, body: Any) -> "requests.Response":
    import json

    import requests

    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(body).encode()
    response.url = "https://platform.example.test/"
    return response


@patch.dict("os.environ", {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token"})
@patch("crewai_tools.tools.crewai_platform_tools.integrations_client.requests.get")
def test_legacy_client_names_the_apps_amp_reports_missing(mock_get: Mock) -> None:
    from crewai_core.platform_apps import PlatformAppsUnavailableError

    mock_get.return_value = amp_answer(
        422,
        {"error": "No actions found for apps: gmail, slack", "missing": ["gmail", "slack"]},
    )

    with pytest.raises(
        PlatformAppsUnavailableError,
        match=r"^CrewAI AMP could not resolve these apps: gmail, slack$",
    ) as raised:
        LegacyClient().get_actions(
            [ApplicationSelector.from_string("gmail"), ApplicationSelector.from_string("slack")]
        )

    assert raised.value.missing_apps == ["gmail", "slack"]


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (422, {"error": "no list"}),
        (422, ["not", "a", "dict"]),
        (401, {"error": "Invalid API key"}),
        (500, {"error": "Failed to list actions"}),
    ],
)
@patch.dict("os.environ", {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token"})
@patch("crewai_tools.tools.crewai_platform_tools.integrations_client.requests.get")
def test_legacy_client_raises_http_errors_that_name_no_app(
    mock_get: Mock, status: int, body: Any
) -> None:
    import requests

    mock_get.return_value = amp_answer(status, body)

    with pytest.raises(requests.HTTPError, match=str(status)):
        LegacyClient().get_actions([ApplicationSelector.from_string("gmail")])


@pytest.mark.parametrize(("status", "code"), [(409, "conflict"), (404, "clipper_not_found")])
@patch.dict("os.environ", {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token"})
@patch("crewai_tools.tools.crewai_platform_tools.integrations_client.requests.get")
def test_clipper_client_names_an_app_without_a_connection_or_unknown(
    mock_get: Mock, status: int, code: str
) -> None:
    """Clipper answers 409 `conflict` for an app with no active connection, and
    404 `clipper_not_found` for one it does not know."""
    from crewai_core.platform_apps import PlatformAppsUnavailableError

    mock_get.return_value = amp_answer(status, {"errors": [{"code": code}]})

    with pytest.raises(PlatformAppsUnavailableError) as raised:
        ClipperClient().get_actions([ApplicationSelector.from_string("slack@private")])

    assert raised.value.missing_apps == ["slack"]


@patch.dict("os.environ", {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token"})
@patch("crewai_tools.tools.crewai_platform_tools.integrations_client.requests.get")
def test_clipper_client_raises_a_refusal_that_names_no_app(mock_get: Mock) -> None:
    import requests

    mock_get.return_value = amp_answer(403, {"errors": [{"code": "clipper_disallowed"}]})

    with pytest.raises(requests.HTTPError, match="403"):
        ClipperClient().get_actions([ApplicationSelector.from_string("slack@private")])


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (404, {"error": "Not Found"}),
        (404, "<html>404 Not Found</html>"),
        (404, {"errors": [{"code": "not_found"}]}),
        (409, {"errors": [{"code": "clipper_not_found"}]}),
        (409, {"errors": []}),
    ],
    ids=["proxy-json", "proxy-html", "other-code", "code-for-another-status", "no-errors"],
)
@patch.dict("os.environ", {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token"})
@patch("crewai_tools.tools.crewai_platform_tools.integrations_client.requests.get")
def test_clipper_client_keeps_another_servers_404_or_409(
    mock_get: Mock, status: int, body: Any
) -> None:
    """A 404 or 409 without Clipper's own code, from a proxy or a wrong base URL,
    is not reported as an app that is not connected."""
    import requests

    mock_get.return_value = amp_answer(status, body)

    with pytest.raises(requests.HTTPError, match=str(status)):
        ClipperClient().get_actions([ApplicationSelector.from_string("slack@private")])
