import json
import os
from typing import cast
from unittest.mock import Mock, patch

from crewai.tools.tool_failure import ToolFailure

from crewai_tools.tools.crewai_platform_tools.crewai_platform_action_tool import (
    CrewAIPlatformActionTool,
)
from crewai_tools.tools.crewai_platform_tools.integrations_client import (
    IntegrationsClient,
    ToolExecutionFailure,
    ToolExecutionSuccess,
    ToolInfo,
)


class TestCrewAIPlatformActionToolVerify:
    """Test suite for SSL verification behavior based on CREWAI_FACTORY environment variable"""

    def setup_method(self):
        self.tool_info = ToolInfo(
            app="test_app",
            action="test_action",
            connection_id=None,
            description="Test action tool",
            parameters={
                "properties": {
                    "test_param": {
                        "type": "string",
                        "description": "Test parameter",
                    }
                },
                "required": [],
            },
        )

    def create_test_tool(
        self, client: IntegrationsClient | None = None
    ) -> CrewAIPlatformActionTool:
        return CrewAIPlatformActionTool(self.tool_info, client=client)

    def test_run_serializes_success_output(self):
        client = Mock(spec=IntegrationsClient)
        client.execute_action.return_value = ToolExecutionSuccess(
            output={"result": {"id": 42}}
        )

        result = self.create_test_tool(cast(IntegrationsClient, client))._run(
            test_param="test_value", optional_param=None
        )

        assert result == '{\n  "result": {\n    "id": 42\n  }\n}'
        assert client.execute_action.call_args.args[1] == {"test_param": "test_value"}

    def test_run_converts_expected_failure(self):
        client = Mock(spec=IntegrationsClient)
        client.execute_action.return_value = ToolExecutionFailure(
            message="Channel not found",
            code="404",
            retryable=False,
        )

        result = self.create_test_tool(cast(IntegrationsClient, client))._run(
            test_param="test_value"
        )

        assert result == ToolFailure(
            message="API request failed: Channel not found",
            code="404",
            retryable=False,
            details={"action": "test_action"},
        )

    def test_run_preserves_unexpected_exception_fallback(self):
        client = Mock(spec=IntegrationsClient)
        client.execute_action.side_effect = ValueError("Invalid response JSON")

        result = self.create_test_tool(cast(IntegrationsClient, client))._run(
            test_param="test_value"
        )

        assert result == ToolFailure(
            message="Error executing action test_action: Invalid response JSON",
            code="ValueError",
            details={"action": "test_action"},
        )

    @patch.dict("os.environ", {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token"}, clear=True)
    @patch("crewai_tools.tools.crewai_platform_tools.integrations_client.requests.post")
    def test_run_with_ssl_verification_default(self, mock_post):
        """Test that _run uses SSL verification by default when CREWAI_FACTORY is not set"""
        mock_response = Mock(status_code=200)
        mock_response.ok = True
        mock_response.json.return_value = {"result": "success"}
        mock_post.return_value = mock_response

        tool = self.create_test_tool()
        tool._run(test_param="test_value")

        mock_post.assert_called_once()
        call_args = mock_post.call_args
        assert call_args.kwargs["verify"] is True

    @patch.dict("os.environ", {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token", "CREWAI_FACTORY": "false"}, clear=True)
    @patch("crewai_tools.tools.crewai_platform_tools.integrations_client.requests.post")
    def test_run_with_ssl_verification_factory_false(self, mock_post):
        """Test that _run uses SSL verification when CREWAI_FACTORY is 'false'"""
        mock_response = Mock(status_code=200)
        mock_response.ok = True
        mock_response.json.return_value = {"result": "success"}
        mock_post.return_value = mock_response

        tool = self.create_test_tool()
        tool._run(test_param="test_value")

        mock_post.assert_called_once()
        call_args = mock_post.call_args
        assert call_args.kwargs["verify"] is True

    @patch.dict("os.environ", {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token", "CREWAI_FACTORY": "FALSE"}, clear=True)
    @patch("crewai_tools.tools.crewai_platform_tools.integrations_client.requests.post")
    def test_run_with_ssl_verification_factory_false_uppercase(self, mock_post):
        """Test that _run uses SSL verification when CREWAI_FACTORY is 'FALSE' (case-insensitive)"""
        mock_response = Mock(status_code=200)
        mock_response.ok = True
        mock_response.json.return_value = {"result": "success"}
        mock_post.return_value = mock_response

        tool = self.create_test_tool()
        tool._run(test_param="test_value")

        mock_post.assert_called_once()
        call_args = mock_post.call_args
        assert call_args.kwargs["verify"] is True

    @patch.dict("os.environ", {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token", "CREWAI_FACTORY": "true"}, clear=True)
    @patch("crewai_tools.tools.crewai_platform_tools.integrations_client.requests.post")
    def test_run_without_ssl_verification_factory_true(self, mock_post):
        """Test that _run disables SSL verification when CREWAI_FACTORY is 'true'"""
        mock_response = Mock(status_code=200)
        mock_response.ok = True
        mock_response.json.return_value = {"result": "success"}
        mock_post.return_value = mock_response

        tool = self.create_test_tool()
        tool._run(test_param="test_value")

        mock_post.assert_called_once()
        call_args = mock_post.call_args
        assert call_args.kwargs["verify"] is False

    @patch.dict("os.environ", {"CREWAI_ENTERPRISE_ACTION_AUTH_TOKEN": "test_token", "CREWAI_FACTORY": "TRUE"}, clear=True)
    @patch("crewai_tools.tools.crewai_platform_tools.integrations_client.requests.post")
    def test_run_without_ssl_verification_factory_true_uppercase(self, mock_post):
        """Test that _run disables SSL verification when CREWAI_FACTORY is 'TRUE' (case-insensitive)"""
        mock_response = Mock(status_code=200)
        mock_response.ok = True
        mock_response.json.return_value = {"result": "success"}
        mock_post.return_value = mock_response

        tool = self.create_test_tool()
        tool._run(test_param="test_value")

        mock_post.assert_called_once()
        call_args = mock_post.call_args
        assert call_args.kwargs["verify"] is False


class TestCrewAIPlatformActionToolBaseModelAttributeNames:
    tool_info = ToolInfo(
        app="slack",
        action="create_list",
        connection_id=None,
        description="Create a Slack list",
        parameters={
            "properties": {
                "name": {"type": "string"},
                "schema": {"type": "object", "description": "Column definitions"},
            },
            "required": ["name", "schema"],
        },
    )

    def test_run_sends_the_argument_under_its_original_name(self):
        client = Mock(spec=IntegrationsClient)
        client.execute_action.return_value = ToolExecutionSuccess(output={"ok": True})
        tool = CrewAIPlatformActionTool(
            self.tool_info, client=cast(IntegrationsClient, client)
        )

        tool.run(name="Launch plan", schema={"columns": ["owner", "due"]})

        assert client.execute_action.call_args.args[1] == {
            "name": "Launch plan",
            "schema": {"columns": ["owner", "due"]},
        }



def test_run_sends_date_and_date_time_arguments_as_json_text():
    """Validation turns a `date-time` string into a datetime; it must reach the API as the text it was."""
    tool_info = ToolInfo(
        app="zoom",
        action="create_a_meeting",
        connection_id=None,
        description="Create a Zoom meeting",
        parameters={
            "properties": {
                "topic": {"type": "string"},
                "start_time": {"type": "string", "format": "date-time"},
                "day": {"type": "string", "format": "date"},
            },
            "required": ["topic"],
        },
    )
    client = Mock(spec=IntegrationsClient)
    client.execute_action.return_value = ToolExecutionSuccess(output={"id": 1})
    tool = CrewAIPlatformActionTool(tool_info, client=cast(IntegrationsClient, client))

    result = tool.run(topic="Intro", start_time="2026-12-15T18:00:00Z", day="2026-12-15")

    assert result == '{\n  "id": 1\n}'
    sent = client.execute_action.call_args.args[1]
    assert sent == {"topic": "Intro", "start_time": "2026-12-15T18:00:00Z", "day": "2026-12-15"}
    json.dumps(sent)


def test_refused_schema_warns_and_falls_back_to_unvalidated_arguments(caplog):
    tool_info = ToolInfo(
        app="slack",
        action="send_message",
        connection_id=None,
        description="Send a message",
        parameters={
            "properties": {"channel": {"$ref": "file:///etc/passwd"}},
        },
    )

    with caplog.at_level(
        "WARNING",
        logger="crewai_tools.tools.crewai_platform_tools.crewai_platform_action_tool",
    ):
        tool = CrewAIPlatformActionTool(tool_info, client=Mock(spec=IntegrationsClient))

    assert tool.args_schema.model_fields == {}
    assert (
        f"Tool {tool_info.qualified_name}: could not build its argument schema "
        "(JSON Schema $ref 'file:///etc/passwd' points outside the schema; only "
        "local refs starting with '#' are allowed). The tool runs without one; "
        "its arguments are not described to the model or validated."
    ) in caplog.text
