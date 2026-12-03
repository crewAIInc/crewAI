import unittest
from unittest.mock import Mock, patch

from crewai_tools.tools.crewai_platform_tools import CrewaiPlatformTools


class TestCrewaiPlatformTools(unittest.TestCase):
    @patch.dict("os.environ", {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token"})
    @patch(
        "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.get"
    )
    def test_crewai_platform_tools_basic(self, mock_get):
        mock_response = Mock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {"actions": {"github": []}}
        mock_get.return_value = mock_response

        tools = CrewaiPlatformTools(apps=["github"])
        assert tools is not None
        assert type(tools) is list

    @patch.dict("os.environ", {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token"})
    @patch(
        "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.get"
    )
    def test_crewai_platform_tools_multiple_apps(self, mock_get):
        mock_response = Mock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {
            "actions": {
                "github": [
                    {
                        "name": "create_issue",
                        "description": "Create a GitHub issue",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "title": {
                                    "type": "string",
                                    "description": "Issue title",
                                },
                                "body": {"type": "string", "description": "Issue body"},
                            },
                            "required": ["title"],
                        },
                    }
                ],
                "slack": [
                    {
                        "name": "send_message",
                        "description": "Send a Slack message",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "channel": {
                                    "type": "string",
                                    "description": "Channel to send to",
                                },
                                "text": {
                                    "type": "string",
                                    "description": "Message text",
                                },
                            },
                            "required": ["channel", "text"],
                        },
                    }
                ],
            }
        }
        mock_get.return_value = mock_response

        tools = CrewaiPlatformTools(apps=["github", "slack"])
        assert tools is not None
        assert isinstance(tools, list)
        assert len(tools) == 2
        assert [tool.name for tool in tools] == [
            "github_create_issue",
            "slack_send_message",
        ]
        assert [tool.app for tool in tools] == ["github", "slack"]
        assert tools[0].description == "Create a GitHub issue"
        assert tools[1].description == "Send a Slack message"

        assert [request.kwargs["params"] for request in mock_get.call_args_list] == [
            {"apps": "github,slack"},
        ]

    @patch.dict("os.environ", {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token"})
    @patch(
        "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.get"
    )
    def test_invalid_parameter_schemas_do_not_abort_discovery(self, mock_get):
        mock_response = Mock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {
            "actions": {
                "github": [
                    {
                        "name": "create_issue",
                        "description": "Create a GitHub issue",
                        "parameters": "invalid",
                    },
                    {
                        "name": "close_issue",
                        "description": "Close a GitHub issue",
                        "parameters": [{"type": "string"}],
                    },
                    {
                        "name": "list_issues",
                        "description": "List GitHub issues",
                        "parameters": {},
                    },
                ]
            }
        }
        mock_get.return_value = mock_response

        tools = CrewaiPlatformTools(apps=["github"])

        assert [tool.name for tool in tools] == [
            "github_create_issue",
            "github_close_issue",
            "github_list_issues",
        ]
        assert all(tool.args_schema.model_fields == {} for tool in tools)

    @patch.dict("os.environ", {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token"})
    def test_crewai_platform_tools_empty_apps(self):
        with patch(
            "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.get"
        ) as mock_get:
            mock_response = Mock()
            mock_response.raise_for_status.return_value = None
            mock_response.json.return_value = {"actions": {}}
            mock_get.return_value = mock_response

            tools = CrewaiPlatformTools(apps=[])
            assert tools is not None
            assert isinstance(tools, list)
            assert len(tools) == 0

    @patch.dict("os.environ", {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token"})
    @patch(
        "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.get"
    )
    def test_crewai_platform_tools_api_error_handling(self, mock_get):
        mock_get.side_effect = Exception("API Error")

        with self.assertRaisesRegex(Exception, "API Error"):
            CrewaiPlatformTools(apps=["github"])

    def test_crewai_platform_tools_no_token(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(ValueError) as context:
                CrewaiPlatformTools(apps=["github"])
            assert "CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN" in str(context.exception)

    @patch.dict("os.environ", {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token"})
    @patch(
        "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.post"
    )
    @patch(
        "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.get"
    )
    def test_discovered_tool_executes_through_legacy_api(self, mock_get, mock_post):
        discovery_response = Mock()
        discovery_response.raise_for_status.return_value = None
        discovery_response.json.return_value = {
            "actions": {
                "github": [
                    {
                        "name": "create_issue",
                        "description": "Create a GitHub issue",
                        "parameters": {
                            "type": "object",
                            "properties": {"title": {"type": "string"}},
                            "required": ["title"],
                        },
                    }
                ]
            }
        }
        mock_get.return_value = discovery_response
        execution_response = Mock(ok=True, status_code=200)
        execution_response.json.return_value = {"issue": 42}
        mock_post.return_value = execution_response

        tools = CrewaiPlatformTools(apps=["github"])
        result = tools[0].run(title="Contract test")

        assert mock_get.call_args.kwargs["params"] == {"apps": "github"}
        assert mock_post.call_args.kwargs["url"].endswith(
            "/actions/create_issue/execute"
        )
        assert mock_post.call_args.kwargs["json"] == {
            "integration": {"title": "Contract test"}
        }
        assert result == '{\n  "issue": 42\n}'

    @patch.dict(
        "os.environ",
        {
            "CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token",
            "CREWAI_PLUS_URL": "https://platform.example.test/",
        },
        clear=True,
    )
    @patch(
        "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.post"
    )
    @patch(
        "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.get"
    )
    def test_connection_selects_clipper_api(self, mock_get, mock_post):
        discovery_response = Mock()
        discovery_response.raise_for_status.return_value = None
        discovery_response.json.return_value = {
            "data": {
                "slug": "create_issue",
                "description": "Create a GitHub issue",
                "input_schema": {
                    "type": "object",
                    "properties": {"title": {"type": "string"}},
                    "required": ["title"],
                },
            }
        }
        mock_get.return_value = discovery_response
        execution_response = Mock(status_code=200)
        execution_response.json.return_value = {"data": {"output": {"issue": 42}}}
        mock_post.return_value = execution_response
        connection_id = "550e8400-e29b-41d4-a716-446655440000"

        tools = CrewaiPlatformTools(
            apps=[f"github/create_issue@{connection_id}"]
        )
        result = tools[0].run(title="Contract test")

        assert mock_get.call_args.args[0].endswith(
            "/clipper/v1/applications/github/tools/create_issue"
        )
        assert mock_get.call_args.kwargs["params"] == {
            "connection_id": connection_id
        }
        assert mock_post.call_args.args[0].endswith(
            "/clipper/v1/applications/github/tools/create_issue/execute"
        )
        assert mock_post.call_args.kwargs["json"] == {
            "arguments": {"title": "Contract test"},
            "connection_id": connection_id,
        }
        assert result == '{\n  "issue": 42\n}'

    @patch.dict(
        "os.environ",
        {
            "CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token",
            "CREWAI_PLUS_URL": "https://platform.example.test/",
        },
        clear=True,
    )
    @patch(
        "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.get"
    )
    def test_private_connection_selects_clipper_api(self, mock_get):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"data": []}
        mock_get.return_value = response

        tools = CrewaiPlatformTools(apps=["github@private"])

        assert tools == []
        assert mock_get.call_args.args[0].endswith(
            "/clipper/v1/applications/github/tools"
        )
        assert mock_get.call_args.kwargs["params"] == {"connection_id": "private"}

    @patch.dict(
        "os.environ",
        {
            "CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token",
            "CREWAI_PLUS_URL": "https://platform.example.test/",
        },
        clear=True,
    )
    @patch(
        "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.get"
    )
    def test_mixed_selectors_use_both_apis(self, mock_get):
        legacy_response = Mock()
        legacy_response.raise_for_status.return_value = None
        legacy_response.json.return_value = {
            "actions": {"slack": [{"name": "send_message", "parameters": {}}]}
        }
        clipper_response = Mock()
        clipper_response.raise_for_status.return_value = None
        clipper_response.json.return_value = {"data": []}
        # The two requests run concurrently, so answer by endpoint, not call order.
        mock_get.side_effect = lambda url, **_kwargs: (
            clipper_response if "/clipper/" in url else legacy_response
        )
        connection_id = "550e8400-e29b-41d4-a716-446655440000"

        tools = CrewaiPlatformTools(apps=["slack", f"github@{connection_id}"])

        assert [tool.name for tool in tools] == ["slack_send_message"]
        requests_by_kind = {
            "clipper" if "/clipper/" in request.args[0] else "legacy": request
            for request in mock_get.call_args_list
        }
        assert mock_get.call_count == 2
        assert requests_by_kind["legacy"].kwargs["params"] == {"apps": "slack"}
        assert requests_by_kind["clipper"].args[0].endswith(
            "/clipper/v1/applications/github/tools"
        )
        assert requests_by_kind["clipper"].kwargs["params"] == {
            "connection_id": connection_id
        }

    @patch.dict("os.environ", {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token"})
    @patch(
        "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.get"
    )
    def test_same_action_from_different_apps_has_unique_tool_names(self, mock_get):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "actions": {
                "github": [
                    {
                        "name": "search",
                        "description": "Search GitHub",
                        "parameters": {},
                    }
                ],
                "slack": [
                    {
                        "name": "search",
                        "description": "Search Slack",
                        "parameters": {},
                    }
                ],
            }
        }
        mock_get.return_value = response

        tools = CrewaiPlatformTools(apps=["github", "slack"])

        assert len(tools) == 2
        assert [tool.name for tool in tools] == ["github_search", "slack_search"]
        assert [tool.app for tool in tools] == ["github", "slack"]
        assert [tool.description for tool in tools] == ["Search GitHub", "Search Slack"]

    @patch.dict("os.environ", {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token"})
    @patch(
        "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.get"
    )
    def test_tool_name_uses_its_sanitized_identity(self, mock_get):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "data": {
                "slug": "CreateFile!",
                "description": "Create a file",
                "input_schema": {},
            }
        }
        mock_get.return_value = response

        tools = CrewaiPlatformTools(
            apps=[
                "Google Drive/CreateFile!@550e8400-e29b-41d4-a716-446655440000"
            ]
        )

        assert tools[0].name == (
            "google_drive_create_file_550e8400_e29b_41d4_a716_446655440000"
        )


def _amp_answer(status, body):
    import json

    import requests

    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(body).encode()
    response.url = "https://platform.example.test/"
    return response


@patch.dict("os.environ", {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token"})
@patch("crewai_tools.tools.crewai_platform_tools.integrations_client.requests.get")
def test_every_app_amp_cannot_resolve_is_named_once(mock_get):
    import pytest
    from crewai_core.platform_apps import PlatformAppsUnavailableError

    # AMP lists every requested app it cannot resolve, as requested.
    answers = {
        "github,gmail,gmail/send_email": _amp_answer(
            422, {"missing": ["gmail", "gmail/send_email"]}
        ),
        "slack": _amp_answer(409, {"errors": [{"code": "conflict"}]}),
    }

    def get(url, **kwargs):
        if "apps" in kwargs.get("params", {}):
            return answers[kwargs["params"]["apps"]]
        return answers["slack"]

    mock_get.side_effect = get

    with pytest.raises(PlatformAppsUnavailableError) as raised:
        CrewaiPlatformTools(apps=["github", "gmail", "gmail/send_email", "slack@private"])

    assert raised.value.missing_apps == ["gmail", "gmail/send_email", "slack"]
    assert mock_get.call_count == 2


_CONNECTION = "550e8400-e29b-41d4-a716-446655440000"


def _info(app, action, connection_id=None):
    from crewai_tools.tools.crewai_platform_tools.integrations_client import ToolInfo

    return ToolInfo(
        app=app,
        action=action,
        connection_id=connection_id,
        description=f"{app} {action}",
        parameters={},
    )


class _RecordingClient:
    """Answers get_actions from a function and records every call it gets."""

    def __init__(self, answer, calls, on_call=None):
        self._answer = answer
        self._calls = calls
        self._on_call = on_call

    def get_actions(self, selectors):
        self._calls.append(list(selectors))
        if self._on_call is not None:
            self._on_call()
        return self._answer(selectors)

    def execute_action(self, tool, arguments):
        raise AssertionError("discovery must not execute actions")


def _patch_clients(legacy, clipper):
    """Route selectors to the fake for their client, as client_for_selector does."""
    return patch(
        "crewai_tools.tools.crewai_platform_tools.crewai_platform_tools.client_for_selector",
        lambda selector: clipper if selector.connection_id is not None else legacy,
    )


def _no_actions(_selectors):
    return []


def test_builtin_selectors_are_listed_in_one_request():
    from crewai_tools.tools.crewai_platform_tools.integrations_client import (
        ApplicationSelector,
    )

    apps = ["github", "slack", "gmail/send_email", "notion", "linear/create_issue"]
    legacy_calls: list = []
    # AMP answers a listing only when every requested app has actions.
    legacy = _RecordingClient(
        lambda selectors: [_info(s.app, s.action or "search") for s in selectors],
        legacy_calls,
    )

    with _patch_clients(legacy, _RecordingClient(_no_actions, [])):
        CrewaiPlatformTools(apps=apps)

    assert legacy_calls == [[ApplicationSelector.from_string(app) for app in apps]]


def test_concurrent_requests_send_the_callers_token_in_their_headers(monkeypatch):
    import threading

    from crewai import context

    # The deployed runtime keeps each run's token in crewai.context and has the
    # clients read it from there; install that reader on the real HTTP path.
    monkeypatch.setattr(
        "crewai_tools.tools.crewai_platform_tools.integrations_client"
        ".get_platform_integration_token",
        context.get_platform_integration_token,
    )
    monkeypatch.delenv("CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN", raising=False)
    apps = ["github", "slack@private", "notion@private", f"gmail@{_CONNECTION}"]
    # Every request waits here until all of them are in flight, so the call
    # completes only if they run at the same time.
    in_flight = threading.Barrier(len(apps), timeout=5)
    authorizations: list = []

    def get(url, **kwargs):
        authorizations.append(kwargs["headers"]["Authorization"])
        in_flight.wait()
        if "/clipper/" in url:
            return _amp_answer(200, {"data": []})
        return _amp_answer(
            200, {"actions": {"github": [{"name": "search", "parameters": {}}]}}
        )

    with patch(
        "crewai_tools.tools.crewai_platform_tools.integrations_client.requests.get",
        get,
    ):
        with context.platform_context("caller-token"):
            tools = CrewaiPlatformTools(apps=apps)

    assert [tool.name for tool in tools] == ["github_search"]
    assert authorizations == ["Bearer caller-token"] * len(apps)


def test_tools_follow_the_order_of_the_selectors():
    # AMP groups one request's actions by app in its own order, not the request's.
    legacy = _RecordingClient(
        lambda _selectors: [
            _info("slack", "send_message"),
            _info("gmail", "send_email"),
            _info("gmail", "list_messages"),
            _info("github", "create_issue"),
        ],
        [],
    )
    clipper = _RecordingClient(
        lambda selectors: [
            _info(selectors[0].app, "search", selectors[0].connection_id)
        ],
        [],
    )

    with _patch_clients(legacy, clipper):
        tools = CrewaiPlatformTools(
            apps=["notion@private", "github", "linear@private", "gmail", "slack"]
        )

    assert [tool.name for tool in tools] == [
        "notion_search_private",
        "github_create_issue",
        "linear_search_private",
        "gmail_send_email",
        "gmail_list_messages",
        "slack_send_message",
    ]


def test_an_app_amp_lists_under_another_name_is_asked_about_alone():
    legacy_calls: list = []

    def legacy_answer(selectors):
        if [s.app for s in selectors] == ["gmail"]:
            return [_info("google_gmail", "send_email")]
        return [_info("google_gmail", "send_email"), _info("slack", "post")]

    legacy = _RecordingClient(legacy_answer, legacy_calls)

    with _patch_clients(legacy, _RecordingClient(_no_actions, [])):
        tools = CrewaiPlatformTools(apps=["gmail", "slack"])

    assert [tool.name for tool in tools] == ["google_gmail_send_email", "slack_post"]
    assert [[s.app for s in call] for call in legacy_calls] == [
        ["gmail", "slack"],
        ["gmail"],
    ]


def test_an_action_the_batch_did_not_return_is_reported_missing():
    from crewai_core.platform_apps import PlatformAppsUnavailableError
    import pytest

    legacy_calls: list = []

    def legacy_answer(selectors):
        # AMP checks app names only, so the batch succeeds without the typo.
        if [str(s.action) for s in selectors] == ["typo"]:
            raise PlatformAppsUnavailableError(["gmail/typo"])
        return [_info("gmail", "send_email")]

    legacy = _RecordingClient(legacy_answer, legacy_calls)

    with _patch_clients(legacy, _RecordingClient(_no_actions, [])):
        with pytest.raises(
            PlatformAppsUnavailableError,
            match=r"^CrewAI AMP could not resolve these apps: gmail/typo$",
        ) as raised:
            CrewaiPlatformTools(apps=["gmail/send_email", "gmail/typo"])

    assert raised.value.selectors == ["gmail/typo"]
    assert [[s.action for s in call] for call in legacy_calls] == [
        ["send_email", "typo"],
        ["typo"],
    ]


def test_actions_of_one_app_stay_at_their_own_selectors():
    legacy_calls: list = []
    legacy = _RecordingClient(
        lambda _selectors: [
            _info("gmail", "send_email"),
            _info("gmail", "list_messages"),
            _info("slack", "send_message"),
        ],
        legacy_calls,
    )

    with _patch_clients(legacy, _RecordingClient(_no_actions, [])):
        tools = CrewaiPlatformTools(
            apps=["gmail/send_email", "slack", "gmail/list_messages"]
        )

    assert [tool.name for tool in tools] == [
        "gmail_send_email",
        "slack_send_message",
        "gmail_list_messages",
    ]
    assert len(legacy_calls) == 1


def test_an_action_selector_takes_every_action_amp_matches_by_substring():
    # AMP lists an action for `app/x` when its name contains `x`, so asked alone
    # `gmail/send` gets both send actions and `gmail/send_email` gets one.
    legacy_calls: list = []
    legacy = _RecordingClient(
        lambda _selectors: [
            _info("gmail", "send_email"),
            _info("gmail", "send_draft"),
        ],
        legacy_calls,
    )

    with _patch_clients(legacy, _RecordingClient(_no_actions, [])):
        tools = CrewaiPlatformTools(apps=["gmail/send", "gmail/send_email"])

    assert [tool.name for tool in tools] == [
        "gmail_send_email",
        "gmail_send_draft",
        "gmail_send_email",
    ]
    assert len(legacy_calls) == 1


def test_the_error_names_the_connection_that_failed_not_its_app():
    from crewai_core.platform_apps import PlatformAppsUnavailableError
    import pytest

    def clipper_answer(selectors):
        if selectors[0].connection_id == "private":
            raise PlatformAppsUnavailableError(["gmail"])
        return [_info("gmail", "send_email", selectors[0].connection_id)]

    with _patch_clients(
        _RecordingClient(_no_actions, []), _RecordingClient(clipper_answer, [])
    ):
        with pytest.raises(PlatformAppsUnavailableError) as raised:
            CrewaiPlatformTools(apps=[f"gmail@{_CONNECTION}", "gmail@private"])

    assert raised.value.missing_apps == ["gmail"]
    assert raised.value.selectors == ["gmail@private"]


def test_missing_apps_from_every_request_raise_one_error_naming_each_once():
    import pytest
    from crewai_core.platform_apps import PlatformAppsUnavailableError

    def legacy_answer(_selectors):
        raise PlatformAppsUnavailableError(["gmail", "gmail/send_email"])

    def clipper_answer(selectors):
        if selectors[0].app == "github":
            return [_info("github", "search", selectors[0].connection_id)]
        raise PlatformAppsUnavailableError([selectors[0].app])

    legacy_calls: list = []
    legacy = _RecordingClient(legacy_answer, legacy_calls)
    clipper = _RecordingClient(clipper_answer, [])

    with _patch_clients(legacy, clipper):
        with pytest.raises(
            PlatformAppsUnavailableError,
            match=r"^CrewAI AMP could not resolve these apps: "
            r"gmail, gmail/send_email, slack$",
        ) as raised:
            CrewaiPlatformTools(
                apps=[
                    "gmail",
                    "slack@private",
                    "gmail/send_email",
                    f"github@{_CONNECTION}",
                    f"slack@{_CONNECTION}",
                ]
            )

    assert raised.value.missing_apps == ["gmail", "gmail/send_email", "slack"]
    assert raised.value.selectors == [
        "gmail",
        "gmail/send_email",
        "slack@private",
        f"slack@{_CONNECTION}",
    ]
    assert [[selector.app for selector in call] for call in legacy_calls] == [
        ["gmail", "gmail"]
    ]


def test_an_error_other_than_missing_apps_is_raised_as_is():
    import pytest
    from crewai_core.platform_apps import PlatformAppsUnavailableError

    def legacy_answer(_selectors):
        raise PlatformAppsUnavailableError(["gmail"])

    def clipper_answer(_selectors):
        raise RuntimeError("clipper is down")

    with _patch_clients(
        _RecordingClient(legacy_answer, []), _RecordingClient(clipper_answer, [])
    ):
        with pytest.raises(RuntimeError, match="^clipper is down$"):
            CrewaiPlatformTools(apps=["gmail", "slack@private"])


def test_no_selectors_send_no_request():
    calls: list = []

    with _patch_clients(
        _RecordingClient(_no_actions, calls), _RecordingClient(_no_actions, calls)
    ):
        assert CrewaiPlatformTools(apps=[]) == []

    assert calls == []
