import logging
import os
import threading
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from crewai.llm import LLM
from crewai.llms.context_window import CONTEXT_WINDOW_USAGE_RATIO
from crewai.crew import Crew
from crewai.agent import Agent
from crewai.task import Task
from crewai.llms.providers.bedrock import completion as bedrock_completion


def _create_bedrock_mocks():
    """Helper to create Bedrock mocks."""
    mock_session_class = MagicMock()
    mock_session_instance = MagicMock()
    mock_client = MagicMock()

    # Set up default mock responses to prevent hanging
    default_response = {
        'output': {
            'message': {
                'role': 'assistant',
                'content': [
                    {'text': 'Test response'}
                ]
            }
        },
        'usage': {
            'inputTokens': 10,
            'outputTokens': 5,
            'totalTokens': 15
        }
    }
    mock_client.converse.return_value = default_response
    mock_client.converse_stream.return_value = {'stream': []}

    mock_session_instance.client.return_value = mock_client

    mock_session_class.return_value = mock_session_instance

    return mock_session_class, mock_client


@pytest.fixture(autouse=True)
def mock_aws_credentials():
    """Mock AWS credentials and boto3 Session for tests only if real credentials are not set."""
    if "AWS_ACCESS_KEY_ID" in os.environ and "AWS_SECRET_ACCESS_KEY" in os.environ:
        yield None, None
        return

    with patch.dict(os.environ, {
        "AWS_ACCESS_KEY_ID": "test-access-key",
        "AWS_SECRET_ACCESS_KEY": "test-secret-key",
        "AWS_DEFAULT_REGION": "us-east-1"
    }):
        # Mock boto3 Session to prevent actual AWS connections
        with patch('crewai.llms.providers.bedrock.completion.Session') as mock_session_class:
            mock_session_instance = MagicMock()
            mock_client = MagicMock()

            # Set up default mock responses to prevent hanging
            default_response = {
                'output': {
                    'message': {
                        'role': 'assistant',
                        'content': [
                            {'text': 'Test response'}
                        ]
                    }
                },
                'usage': {
                    'inputTokens': 10,
                    'outputTokens': 5,
                    'totalTokens': 15
                }
            }
            mock_client.converse.return_value = default_response
            mock_client.converse_stream.return_value = {'stream': []}

            mock_session_instance.client.return_value = mock_client

            mock_session_class.return_value = mock_session_instance

            yield mock_session_class, mock_client


@pytest.fixture
def bedrock_mocks():
    """Fixture that always provides Bedrock mocks, regardless of real credentials.

    Use this fixture for tests that explicitly need to test mock behavior.
    """
    with patch.dict(os.environ, {
        "AWS_ACCESS_KEY_ID": "test-access-key",
        "AWS_SECRET_ACCESS_KEY": "test-secret-key",
        "AWS_DEFAULT_REGION": "us-east-1"
    }):
        with patch('crewai.llms.providers.bedrock.completion.Session') as mock_session_class:
            mock_session_instance = MagicMock()
            mock_client = MagicMock()

            default_response = {
                'output': {
                    'message': {
                        'role': 'assistant',
                        'content': [
                            {'text': 'Test response'}
                        ]
                    }
                },
                'usage': {
                    'inputTokens': 10,
                    'outputTokens': 5,
                    'totalTokens': 15
                }
            }
            mock_client.converse.return_value = default_response
            mock_client.converse_stream.return_value = {'stream': []}
            mock_session_instance.client.return_value = mock_client
            mock_session_class.return_value = mock_session_instance

            yield mock_session_class, mock_client


def test_bedrock_completion_is_used_when_bedrock_provider():
    """
    Test that BedrockCompletion from completion.py is used when LLM uses provider 'bedrock'
    """
    llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")

    assert llm.__class__.__name__ == "BedrockCompletion"
    assert llm.provider == "bedrock"
    assert llm.model == "anthropic.claude-3-5-sonnet-20241022-v2:0"


def test_native_bedrock_raises_error_when_initialization_fails():
    """
    Test that LLM raises ImportError when native Bedrock completion fails.

    With the new behavior, when a native provider is in SUPPORTED_NATIVE_PROVIDERS
    but fails to instantiate, we raise an ImportError instead of silently falling back.
    This provides clearer error messages to users about missing dependencies.
    """
    with patch('crewai.llm.LLM._get_native_provider') as mock_get_provider:

        class FailingCompletion:
            def __init__(self, *args, **kwargs):
                raise Exception("Native AWS Bedrock SDK failed")

        mock_get_provider.return_value = FailingCompletion

        with pytest.raises(ImportError) as excinfo:
            LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")

        assert "Error importing native provider" in str(excinfo.value)
        assert "Native AWS Bedrock SDK failed" in str(excinfo.value)


def test_bedrock_completion_initialization_parameters():
    """
    Test that BedrockCompletion is initialized with correct parameters
    """
    llm = LLM(
        model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0",
        temperature=0.7,
        max_tokens=2000,
        top_p=0.9,
        top_k=40,
        region_name="us-west-2"
    )

    from crewai.llms.providers.bedrock.completion import BedrockCompletion
    assert isinstance(llm, BedrockCompletion)
    assert llm.model == "anthropic.claude-3-5-sonnet-20241022-v2:0"
    assert llm.temperature == 0.7
    assert llm.max_tokens == 2000
    assert llm.top_p == 0.9
    assert llm.top_k == 40
    assert llm.region_name == "us-west-2"


def test_bedrock_specific_parameters():
    """
    Test Bedrock-specific parameters like stop_sequences and streaming
    """
    llm = LLM(
        model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0",
        stop_sequences=["Human:", "Assistant:"],
        stream=True,
        region_name="us-east-1"
    )

    from crewai.llms.providers.bedrock.completion import BedrockCompletion
    assert isinstance(llm, BedrockCompletion)
    assert llm.stop_sequences == ["Human:", "Assistant:"]
    assert llm.stream == True
    assert llm.region_name == "us-east-1"


def test_bedrock_completion_call():
    """
    Test that BedrockCompletion call method works
    """
    llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")

    with patch.object(llm, 'call', return_value="Hello! I'm Claude on Bedrock, ready to help.") as mock_call:
        result = llm.call("Hello, how are you?")

        assert result == "Hello! I'm Claude on Bedrock, ready to help."
        mock_call.assert_called_once_with("Hello, how are you?")


@pytest.mark.asyncio
async def test_bedrock_acall_falls_back_to_sync_call_without_aiobotocore(caplog):
    """Async Bedrock calls remain usable when only the sync SDK is installed."""
    llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")
    callbacks = [MagicMock()]
    available_functions = {"lookup": MagicMock()}
    call_thread_id: int | None = None

    def sync_call(*args, **kwargs):
        nonlocal call_thread_id
        call_thread_id = threading.get_ident()
        return "fallback response"

    with caplog.at_level(logging.WARNING):
        with (
            patch.object(bedrock_completion, "AIOBOTOCORE_AVAILABLE", False),
            patch.object(llm, "call", side_effect=sync_call) as mock_call,
        ):
            event_loop_thread_id = threading.get_ident()
            result = await llm.acall(
                "Hello, how are you?",
                callbacks=callbacks,
                available_functions=available_functions,
            )

    assert result == "fallback response"
    assert call_thread_id != event_loop_thread_id
    assert "falling back to synchronous AWS Bedrock calls" in caplog.text
    mock_call.assert_called_once_with(
        "Hello, how are you?",
        tools=None,
        callbacks=callbacks,
        available_functions=available_functions,
        from_task=None,
        from_agent=None,
        response_model=None,
    )


def test_bedrock_completion_called_during_crew_execution():
    """
    Test that BedrockCompletion.call is actually invoked when running a crew
    """
    bedrock_llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")

    with patch.object(bedrock_llm, 'call', return_value="Tokyo has 14 million people.") as mock_call:

        agent = Agent(
            role="Research Assistant",
            goal="Find population info",
            backstory="You research populations.",
            llm=bedrock_llm,
        )

        task = Task(
            description="Find Tokyo population",
            expected_output="Population number",
            agent=agent,
        )

        crew = Crew(agents=[agent], tasks=[task])
        result = crew.kickoff()

        assert mock_call.called
        assert "14 million" in str(result)


@pytest.mark.skip(reason="Crew execution test - may hang, needs investigation")
def test_bedrock_completion_call_arguments():
    """
    Test that BedrockCompletion.call is invoked with correct arguments
    """
    bedrock_llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")

    with patch.object(bedrock_llm, 'call') as mock_call:
        mock_call.return_value = "Task completed successfully."

        agent = Agent(
            role="Test Agent",
            goal="Complete a simple task",
            backstory="You are a test agent.",
            llm=bedrock_llm
        )

        task = Task(
            description="Say hello world",
            expected_output="Hello world",
            agent=agent,
        )

        crew = Crew(agents=[agent], tasks=[task])
        crew.kickoff()

        assert mock_call.called

        call_args = mock_call.call_args
        assert call_args is not None

        messages = call_args[0][0]
        assert isinstance(messages, (str, list))

        if isinstance(messages, str):
            assert "hello world" in messages.lower()
        elif isinstance(messages, list):
            message_content = str(messages).lower()
            assert "hello world" in message_content


def test_multiple_bedrock_calls_in_crew():
    """
    Test that BedrockCompletion.call is invoked multiple times for multiple tasks
    """
    bedrock_llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")

    with patch.object(bedrock_llm, 'call') as mock_call:
        mock_call.return_value = "Task completed."

        agent = Agent(
            role="Multi-task Agent",
            goal="Complete multiple tasks",
            backstory="You can handle multiple tasks.",
            llm=bedrock_llm
        )

        task1 = Task(
            description="First task",
            expected_output="First result",
            agent=agent,
        )

        task2 = Task(
            description="Second task",
            expected_output="Second result",
            agent=agent,
        )

        crew = Crew(
            agents=[agent],
            tasks=[task1, task2]
        )
        crew.kickoff()

        assert mock_call.call_count >= 2  # At least one call per task

        for call in mock_call.call_args_list:
            assert len(call[0]) > 0
            messages = call[0][0]
            assert messages is not None

def test_bedrock_completion_with_tools():
    """
    Test that BedrockCompletion.call is invoked with tools when agent has tools
    """
    from crewai.tools import tool

    @tool
    def sample_tool(query: str) -> str:
        """A sample tool for testing"""
        return f"Tool result for: {query}"

    bedrock_llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")

    with patch.object(bedrock_llm, 'call') as mock_call:
        mock_call.return_value = "Task completed with tools."

        agent = Agent(
            role="Tool User",
            goal="Use tools to complete tasks",
            backstory="You can use tools.",
            llm=bedrock_llm,
            tools=[sample_tool]
        )

        task = Task(
            description="Use the sample tool",
            expected_output="Tool usage result",
            agent=agent,
        )

        crew = Crew(agents=[agent], tasks=[task])

        crew.kickoff()

        assert mock_call.called

        call_args = mock_call.call_args
        call_kwargs = call_args[1] if len(call_args) > 1 else {}

        if 'tools' in call_kwargs:
            assert call_kwargs['tools'] is not None
            assert len(call_kwargs['tools']) > 0


@pytest.mark.timeout(180)
def test_bedrock_raises_error_when_model_not_found(bedrock_mocks):
    """Test that BedrockCompletion raises appropriate error when model not found"""
    from botocore.exceptions import ClientError

    _, mock_client = bedrock_mocks

    error_response = {
        'Error': {
            'Code': 'ResourceNotFoundException',
            'Message': 'Could not resolve the foundation model from the model identifier'
        }
    }
    mock_client.converse.side_effect = ClientError(error_response, 'converse')

    llm = LLM(model="bedrock/model-doesnt-exist")

    with pytest.raises(Exception):  # Should raise some error for unsupported model
        llm.call("Hello")


def test_bedrock_aws_credentials_configuration():
    """
    Test that AWS credentials configuration works properly
    """
    aws_access_key_id = "test-access-key"
    aws_secret_access_key = "test-secret-key"
    aws_region_name = "us-east-1"


    with patch.dict(os.environ, {
        "AWS_ACCESS_KEY_ID": aws_access_key_id,
        "AWS_SECRET_ACCESS_KEY": aws_secret_access_key,
        "AWS_DEFAULT_REGION": aws_region_name
    }):
        llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")

        from crewai.llms.providers.bedrock.completion import BedrockCompletion
        assert isinstance(llm, BedrockCompletion)
        assert llm.region_name == aws_region_name
        assert llm.aws_access_key_id == aws_access_key_id
        assert llm.aws_secret_access_key == aws_secret_access_key

      # Test with litellm environment variables
    with patch.dict(os.environ, {
        "AWS_ACCESS_KEY_ID": aws_access_key_id,
        "AWS_SECRET_ACCESS_KEY": aws_secret_access_key,
        "AWS_REGION_NAME": aws_region_name
    }):
        llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")

        from crewai.llms.providers.bedrock.completion import BedrockCompletion
        assert isinstance(llm, BedrockCompletion)
        assert llm.region_name == aws_region_name

    llm_explicit = LLM(
        model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0",
        aws_access_key_id="explicit-key",
        aws_secret_access_key="explicit-secret",
        region_name="us-west-2"
    )
    assert isinstance(llm_explicit, BedrockCompletion)
    assert llm_explicit.region_name == "us-west-2"


def test_bedrock_accepts_litellm_compatible_region_kwarg(bedrock_mocks):
    """The LiteLLM region kwarg must configure the native SDK session."""
    mock_session_class, _ = bedrock_mocks

    llm = LLM(
        model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0",
        aws_region_name="eu-west-1",
    )

    assert mock_session_class.call_args.kwargs["region_name"] == "eu-west-1"
    assert "aws_region_name" not in llm.additional_params


def test_bedrock_accepts_litellm_compatible_guardrail_kwarg(bedrock_mocks):
    """The LiteLLM guardrail kwarg must reach the native Converse request."""
    _, mock_client = bedrock_mocks
    guardrail_config = {
        "guardrailIdentifier": "gr-test",
        "guardrailVersion": "1",
    }

    llm = LLM(
        model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0",
        guardrailConfig=guardrail_config,
    )

    llm.call("Hello")

    assert mock_client.converse.call_args.kwargs["guardrailConfig"] == guardrail_config
    assert "guardrailConfig" not in llm.additional_params


def test_bedrock_accepts_litellm_kwargs_from_additional_params(bedrock_mocks):
    """LiteLLM aliases moved to additional params still configure Bedrock."""
    mock_session_class, mock_client = bedrock_mocks
    guardrail_config = {
        "guardrailIdentifier": "gr-from-additional-params",
        "guardrailVersion": "DRAFT",
    }

    llm = LLM(
        model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0",
        additional_params={
            "aws_region_name": "ap-south-1",
            "guardrailConfig": guardrail_config,
        },
    )

    llm.call("Hello")

    assert mock_session_class.call_args.kwargs["region_name"] == "ap-south-1"
    assert mock_client.converse.call_args.kwargs["guardrailConfig"] == guardrail_config
    assert "aws_region_name" not in llm.additional_params
    assert "guardrailConfig" not in llm.additional_params


def test_bedrock_prefers_native_kwargs_over_litellm_aliases(bedrock_mocks):
    """Explicit native configuration wins when both forms are provided."""
    mock_session_class, mock_client = bedrock_mocks
    native_guardrail_config = {
        "guardrailIdentifier": "gr-native",
        "guardrailVersion": "1",
    }

    llm = LLM(
        model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0",
        region_name="us-west-2",
        guardrail_config=native_guardrail_config,
        additional_params={
            "aws_region_name": "ap-south-1",
            "guardrailConfig": {
                "guardrailIdentifier": "gr-legacy",
                "guardrailVersion": "DRAFT",
            },
        },
    )

    llm.call("Hello")

    assert mock_session_class.call_args.kwargs["region_name"] == "us-west-2"
    assert (
        mock_client.converse.call_args.kwargs["guardrailConfig"]
        == native_guardrail_config
    )
    assert "aws_region_name" not in llm.additional_params
    assert "guardrailConfig" not in llm.additional_params


def test_bedrock_does_not_send_litellm_role_kwarg_to_converse(bedrock_mocks):
    """AWS role configuration is not a Bedrock Converse request parameter."""
    _, mock_client = bedrock_mocks
    role_arn = "arn:aws:iam::123456789012:role/Bedrock"

    llm = LLM(
        model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0",
        aws_role_name=role_arn,
    )

    llm.call("Hello")

    assert "aws_role_name" not in mock_client.converse.call_args.kwargs


def test_bedrock_model_capabilities():
    """
    Test that model capabilities are correctly identified
    """
    llm_claude = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")
    from crewai.llms.providers.bedrock.completion import BedrockCompletion
    assert isinstance(llm_claude, BedrockCompletion)
    assert llm_claude.is_claude_model == True
    assert llm_claude.supports_tools == True

    # Test other Bedrock model
    llm_titan = LLM(model="bedrock/amazon.titan-text-express-v1")
    assert isinstance(llm_titan, BedrockCompletion)
    assert llm_titan.supports_tools == True


def test_bedrock_inference_config():
    """
    Test that inference config is properly prepared
    """
    llm = LLM(
        model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0",
        temperature=0.7,
        top_p=0.9,
        top_k=40,
        max_tokens=1000
    )

    from crewai.llms.providers.bedrock.completion import BedrockCompletion
    assert isinstance(llm, BedrockCompletion)

    config = llm._get_inference_config()

    assert 'temperature' in config
    assert config['temperature'] == 0.7
    assert 'topP' in config
    assert config['topP'] == 0.9
    assert 'maxTokens' in config
    assert config['maxTokens'] == 1000
    assert 'topK' in config
    assert config['topK'] == 40


def test_bedrock_model_detection():
    """
    Test that various Bedrock model formats are properly detected
    """
    # Test Bedrock model naming patterns
    bedrock_test_cases = [
        "bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0",
        "bedrock/anthropic.claude-3-haiku-20240307-v1:0",
        "bedrock/amazon.titan-text-express-v1",
        "bedrock/meta.llama3-70b-instruct-v1:0"
    ]

    for model_name in bedrock_test_cases:
        llm = LLM(model=model_name)
        from crewai.llms.providers.bedrock.completion import BedrockCompletion
        assert isinstance(llm, BedrockCompletion), f"Failed for model: {model_name}"


def test_bedrock_supports_stop_words():
    """
    Test that Bedrock models support stop sequences
    """
    llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")
    assert llm.supports_stop_words() == True


def test_bedrock_context_window_size():
    """
    Test that Bedrock models return correct context window sizes
    """
    llm_nova = LLM(model="bedrock/amazon.nova-2-lite-v1:0")
    context_size_nova = llm_nova.get_context_window_size()
    assert context_size_nova == int(1_000_000 * CONTEXT_WINDOW_USAGE_RATIO)

    llm_titan = LLM(model="bedrock/amazon.titan-text-express-v1")
    context_size_titan = llm_titan.get_context_window_size()
    assert context_size_titan > 5000


def test_bedrock_claude_sonnet_46_uses_its_specific_context_window():
    llm = LLM(model="bedrock/anthropic.claude-sonnet-4-6")

    assert llm.get_context_window_size() == int(
        1_000_000 * CONTEXT_WINDOW_USAGE_RATIO
    )


def test_bedrock_message_formatting():
    """
    Test that messages are properly formatted for Bedrock Converse API
    """
    llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")

    test_messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
        {"role": "user", "content": "How are you?"}
    ]

    formatted_messages, system_blocks = llm._format_messages_for_converse(test_messages)

    # System message should be extracted
    assert system_blocks == [{"text": "You are a helpful assistant."}]

    # Remaining messages should be in Converse format
    assert len(formatted_messages) >= 3

    assert formatted_messages[0]["role"] == "user"
    assert formatted_messages[1]["role"] == "assistant"

    # Messages should have content array with text
    assert isinstance(formatted_messages[0]["content"], list)
    assert "text" in formatted_messages[0]["content"][0]


def test_bedrock_streaming_parameter():
    """
    Test that streaming parameter is properly handled
    """
    llm_no_stream = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0", stream=False)
    assert llm_no_stream.stream == False

    llm_stream = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0", stream=True)
    assert llm_stream.stream == True


def test_bedrock_tool_conversion():
    """
    Test that tools are properly converted to Bedrock Converse format
    """
    llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")

    crewai_tools = [{
        "type": "function",
        "function": {
            "name": "test_tool",
            "description": "A test tool",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"}
                },
                "required": ["query"]
            }
        }
    }]

    bedrock_tools = llm._format_tools_for_converse(crewai_tools)

    assert len(bedrock_tools) == 1
    # Bedrock tools should have toolSpec structure
    assert "toolSpec" in bedrock_tools[0]
    assert bedrock_tools[0]["toolSpec"]["name"] == "test_tool"
    assert bedrock_tools[0]["toolSpec"]["description"] == "A test tool"
    assert "inputSchema" in bedrock_tools[0]["toolSpec"]


@pytest.mark.parametrize(
    "model",
    [
        "bedrock/us.anthropic.claude-sonnet-4-6",
        "bedrock/global.anthropic.claude-sonnet-5-6",
        "bedrock/us.anthropic.claude-opus-5-6",
        "bedrock/amazon.nova-lite-v1:0",
    ],
)
def test_bedrock_adds_system_cache_point_for_supported_models(
    bedrock_mocks, model
):
    """A marked system prompt becomes a system-level Converse cachePoint."""
    from crewai.events.event_bus import crewai_event_bus
    from crewai.llms.cache import mark_cache_breakpoint

    _, mock_client = bedrock_mocks
    llm = LLM(model=model)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "test_tool",
                "description": "A test tool",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    messages = [
        mark_cache_breakpoint({"role": "system", "content": "stable system"}),
        {"role": "user", "content": "hello"},
    ]

    with patch.object(crewai_event_bus, "emit"):
        llm.call(messages, tools=tools)

    request = mock_client.converse.call_args.kwargs
    assert request["system"] == [
        {"text": "stable system"},
        {"cachePoint": {"type": "default"}},
    ]
    assert all("cachePoint" not in tool for tool in request["toolConfig"]["tools"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operation", ["call", "acall", "stream", "astream", "count_tokens"]
)
@pytest.mark.parametrize("final_system_marked", [False, True])
async def test_bedrock_cache_point_preserves_stable_system_prefix(
    bedrock_mocks, operation, final_system_marked
):
    from crewai.events.event_bus import crewai_event_bus
    from crewai.llms.cache import mark_cache_breakpoint

    _, mock_client = bedrock_mocks
    llm = LLM(
        model="bedrock/us.anthropic.claude-sonnet-4-6",
        stream=operation in ("stream", "astream"),
    )
    first_system = {"role": "system", "content": "stable system"}
    if final_system_marked:
        final_system = mark_cache_breakpoint(
            {"role": "system", "content": "stable instructions"}
        )
        expected_system = [
            {"text": "stable system\n\nstable instructions"},
            {"cachePoint": {"type": "default"}},
        ]
    else:
        first_system = mark_cache_breakpoint(first_system)
        final_system = {"role": "system", "content": "**Step 1 result:** volatile"}
        expected_system = [
            {"text": "stable system"},
            {"cachePoint": {"type": "default"}},
            {"text": "**Step 1 result:** volatile"},
        ]
    messages = [first_system, {"role": "user", "content": "hello"}, final_system]

    with patch.object(crewai_event_bus, "emit"):
        if operation == "count_tokens":
            mock_client.count_tokens.return_value = {"inputTokens": 42}
            llm.get_input_tokens_count(messages)
            request = mock_client.count_tokens.call_args.kwargs["input"]["converse"]
        elif operation in ("acall", "astream"):
            client = AsyncMock()
            client.converse.return_value = mock_client.converse.return_value
            client.converse_stream.return_value = {"stream": []}
            with patch.object(llm, "_ensure_async_client", return_value=client):
                await llm.acall(messages)
            method = client.converse_stream if operation == "astream" else client.converse
            request = method.await_args.kwargs
        else:
            llm.call(messages)
            method = (
                mock_client.converse_stream
                if operation == "stream"
                else mock_client.converse
            )
            request = method.call_args.kwargs

    assert request["system"] == expected_system
    assert all("cache_breakpoint" not in msg for msg in request["messages"])
    assert (final_system if final_system_marked else first_system)["cache_breakpoint"]


def test_bedrock_cache_point_uses_last_marked_system_message(bedrock_mocks):
    from crewai.llms.cache import mark_cache_breakpoint

    llm = LLM(model="bedrock/us.anthropic.claude-sonnet-4-6")
    messages = [
        mark_cache_breakpoint({"role": "system", "content": "stable"}),
        {"role": "user", "content": "query"},
        mark_cache_breakpoint({"role": "system", "content": "instructions"}),
        {"role": "system", "content": "step 1"},
        {"role": "system", "content": "step 2"},
    ]
    _, system_blocks = llm._format_messages_for_converse(messages)
    assert system_blocks == [
        {"text": "stable\n\ninstructions"},
        {"cachePoint": {"type": "default"}},
        {"text": "step 1\n\nstep 2"},
    ]


def test_bedrock_empty_system_marker_does_not_cache_later_content(bedrock_mocks):
    from crewai.llms.cache import mark_cache_breakpoint

    llm = LLM(model="bedrock/us.anthropic.claude-sonnet-4-6")
    messages = [
        mark_cache_breakpoint({"role": "system", "content": ""}),
        mark_cache_breakpoint({"role": "user", "content": "query"}),
        {"role": "system", "content": "volatile"},
    ]
    _, system_blocks = llm._format_messages_for_converse(messages)
    assert system_blocks == [{"text": "volatile"}]


@pytest.mark.parametrize(
    ("model", "marked"),
    [
        ("bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0", True),
        ("bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0", True),
        ("bedrock/us.anthropic.claude-sonnet-4-20250514-v1:0", True),
        ("bedrock/us.anthropic.claude-opus-4-1-20250805-v1:0", True),
        ("bedrock/us.anthropic.claude-3-7-sonnet-20250219-v1:0", True),
        ("bedrock/openai.gpt-oss-20b-1:0", True),
        ("bedrock/us.anthropic.claude-sonnet-4-6", False),
    ],
)
def test_bedrock_omits_system_cache_point_when_not_applicable(
    bedrock_mocks, model, marked
):
    """Unsupported models and unmarked prompts retain the existing payload."""
    from crewai.events.event_bus import crewai_event_bus
    from crewai.llms.cache import mark_cache_breakpoint

    _, mock_client = bedrock_mocks
    llm = LLM(model=model)
    system = {"role": "system", "content": "stable system"}
    messages = [mark_cache_breakpoint(system) if marked else system]

    with patch.object(crewai_event_bus, "emit"):
        llm.call(messages)

    request = mock_client.converse.call_args.kwargs
    assert request["system"] == [{"text": "stable system"}]


def test_bedrock_environment_variable_credentials(monkeypatch):
    """Pass AWS credentials and region from the environment to boto3."""
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)

    with (
        patch.dict(
            os.environ,
            {
                "AWS_ACCESS_KEY_ID": "test-access-key-123",
                "AWS_SECRET_ACCESS_KEY": "test-secret-key-456",
                "AWS_DEFAULT_REGION": "eu-west-1",
            },
            clear=False,
        ),
        patch.object(bedrock_completion, "Session") as mock_session_class,
    ):
        mock_session_class.return_value.client.return_value = MagicMock()
        llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")

    assert type(llm) is bedrock_completion.BedrockCompletion
    mock_session_class.assert_called_once_with(
        aws_access_key_id="test-access-key-123",
        aws_secret_access_key="test-secret-key-456",
        aws_session_token=None,
        region_name="eu-west-1",
    )


def test_bedrock_token_usage_tracking():
    """
    Test that token usage is properly tracked for Bedrock responses
    """
    llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")

    # Mock the Bedrock response with usage information
    with patch.object(llm._client, 'converse') as mock_converse:
        mock_response = {
            'output': {
                'message': {
                    'role': 'assistant',
                    'content': [
                        {'text': 'test response'}
                    ]
                }
            },
            'usage': {
                'inputTokens': 50,
                'outputTokens': 25,
                'totalTokens': 75
            }
        }
        mock_converse.return_value = mock_response

        result = llm.call("Hello")

        assert result == "test response"

        assert llm._token_usage['prompt_tokens'] == 50
        assert llm._token_usage['completion_tokens'] == 25
        assert llm._token_usage['total_tokens'] == 75


def test_bedrock_input_token_count_forwards_converse_payload(bedrock_mocks):
    """Counting preserves the Converse system, message, and tool payload."""
    _, client = bedrock_mocks
    llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")
    client.count_tokens.return_value = {"inputTokens": 42}
    messages = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "What is the weather?"},
    ]
    tools = [
        {
            "name": "get_weather",
            "description": "Get weather for a location.",
            "parameters": {"type": "object", "properties": {}},
        }
    ]

    assert llm.get_input_tokens_count(messages, tools=tools) == 42

    client.count_tokens.assert_called_once_with(
        modelId="anthropic.claude-3-5-sonnet-20241022-v2:0",
        input={
            "converse": {
                "system": [{"text": "Be concise."}],
                "messages": [
                    {
                        "role": "user",
                        "content": [{"text": "What is the weather?"}],
                    }
                ],
                "toolConfig": {
                    "tools": [
                        {
                            "toolSpec": {
                                "name": "get_weather",
                                "description": "Get weather for a location.",
                                "inputSchema": {
                                    "json": {"type": "object", "properties": {}}
                                },
                            }
                        }
                    ]
                },
            }
        },
    )


def test_bedrock_input_token_count_includes_system_cache_point(bedrock_mocks):
    """CountTokens receives the same marked system prefix as Converse."""
    from crewai.llms.cache import mark_cache_breakpoint

    _, client = bedrock_mocks
    llm = LLM(model="bedrock/us.anthropic.claude-sonnet-4-6")
    client.count_tokens.return_value = {"inputTokens": 42}
    messages = [
        mark_cache_breakpoint({"role": "system", "content": "stable system"}),
        {"role": "user", "content": "hello"},
    ]

    assert llm.get_input_tokens_count(messages) == 42

    converse = client.count_tokens.call_args.kwargs["input"]["converse"]
    assert converse["system"] == [
        {"text": "stable system"},
        {"cachePoint": {"type": "default"}},
    ]


def test_bedrock_input_token_count_uses_character_fallback_for_unsupported_models(
    bedrock_mocks,
):
    """Runtime models without CountTokens report the Mantle requirement."""
    from botocore.exceptions import ClientError

    _, client = bedrock_mocks
    llm = LLM(model="bedrock/us.anthropic.claude-opus-4-7-v1:0")
    client.count_tokens.side_effect = ClientError(
        {
            "Error": {
                "Code": "ValidationException",
                "Message": "This model does not support CountTokens.",
            }
        },
        "CountTokens",
    )

    assert llm.get_input_tokens_count("12345") == 2


def test_bedrock_input_token_count_uses_character_fallback_for_transport_errors(
    bedrock_mocks,
):
    """VCR transport failures do not prevent proactive context preflight."""
    from botocore.exceptions import HTTPClientError

    _, client = bedrock_mocks
    llm = LLM(model="bedrock/us.anthropic.claude-sonnet-4-6")
    client.count_tokens.side_effect = HTTPClientError(error=RuntimeError("VCR miss"))

    assert llm.get_input_tokens_count("12345") == 2


def test_bedrock_tool_use_conversation_flow():
    """
    Test that the Bedrock completion properly handles tool use conversation flow
    """
    from unittest.mock import Mock

    llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")

    def mock_weather_tool(location: str) -> str:
        return f"The weather in {location} is sunny and 75°F"

    available_functions = {"get_weather": mock_weather_tool}

    # Mock the Bedrock client responses
    with patch.object(llm._client, 'converse') as mock_converse:
        tool_use_response = {
            'output': {
                'message': {
                    'role': 'assistant',
                    'content': [
                        {
                            'toolUse': {
                                'toolUseId': 'tool-123',
                                'name': 'get_weather',
                                'input': {'location': 'San Francisco'}
                            }
                        }
                    ]
                }
            },
            'usage': {
                'inputTokens': 100,
                'outputTokens': 50,
                'totalTokens': 150
            }
        }

        final_response = {
            'output': {
                'message': {
                    'role': 'assistant',
                    'content': [
                        {'text': 'Based on the weather data, it is sunny and 75°F in San Francisco.'}
                    ]
                }
            },
            'usage': {
                'inputTokens': 120,
                'outputTokens': 30,
                'totalTokens': 150
            }
        }

        mock_converse.side_effect = [tool_use_response, final_response]

        messages = [{"role": "user", "content": "What's the weather like in San Francisco?"}]
        result = llm.call(
            messages=messages,
            available_functions=available_functions
        )

        assert "sunny" in result.lower() or "75" in result

        # Verify that the API was called twice (once for tool use, once for final answer)
        assert mock_converse.call_count == 2


def test_bedrock_handles_cohere_conversation_requirements():
    """
    Test that Bedrock properly handles Cohere model's requirement for user message at end
    """
    llm = LLM(model="bedrock/cohere.command-r-plus-v1:0")

    test_messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"}
    ]

    formatted_messages, system_message = llm._format_messages_for_converse(test_messages)

    # For Cohere models, should add a user message at the end
    assert formatted_messages[-1]["role"] == "user"
    assert "continue" in formatted_messages[-1]["content"][0]["text"].lower()


def test_bedrock_client_error_handling(monkeypatch):
    """
    Test that Bedrock properly handles various AWS client errors
    """
    from botocore.exceptions import ClientError

    monkeypatch.setattr('crewai.llms.retry.time.sleep', lambda _: None)
    llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")

    with patch.object(llm._client, 'converse') as mock_converse:
        error_response = {
            'Error': {
                'Code': 'ValidationException',
                'Message': 'Invalid request format'
            }
        }
        mock_converse.side_effect = ClientError(error_response, 'converse')

        with pytest.raises(ValueError) as exc_info:
            llm.call("Hello")
        assert "validation" in str(exc_info.value).lower()

    with patch.object(llm._client, 'converse') as mock_converse:
        error_response = {
            'Error': {
                'Code': 'ThrottlingException',
                'Message': 'Rate limit exceeded'
            }
        }
        mock_converse.side_effect = ClientError(error_response, 'converse')

        with pytest.raises(RuntimeError) as exc_info:
            llm.call("Hello")
        assert "throttled" in str(exc_info.value).lower()

    with patch.object(llm._client, 'converse') as mock_converse:
        error_response = {
            'Error': {
                'Code': 'ServiceQuotaExceededException',
                'Message': 'Quota increase required',
            }
        }
        mock_converse.side_effect = ClientError(error_response, 'converse')

        with pytest.raises(RuntimeError) as exc_info:
            llm.call("Hello")

        assert "quota" in str(exc_info.value).lower()
        assert mock_converse.call_count == 1


def test_bedrock_throttling_retries_without_context_recovery(monkeypatch):
    """Bedrock token throttles retry instead of being treated as context overflow."""
    from botocore.exceptions import ClientError

    monkeypatch.setattr('crewai.llms.retry.time.sleep', lambda _: None)
    llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")
    throttle_response = {
        'Error': {
            'Code': 'ThrottlingException',
            'Message': 'Too many tokens, please wait before trying again',
        }
    }
    successful_response = {
        'output': {
            'message': {'role': 'assistant', 'content': [{'text': 'Recovered'}]}
        },
        'usage': {'inputTokens': 1, 'outputTokens': 1, 'totalTokens': 2},
    }

    with patch.object(llm._client, 'converse') as mock_converse:
        mock_converse.side_effect = [
            ClientError(throttle_response, 'converse'),
            successful_response,
        ]

        assert llm.call("Hello") == "Recovered"

    assert mock_converse.call_count == 2


@pytest.mark.asyncio
async def test_bedrock_async_throttling_retries_without_context_recovery(monkeypatch):
    """Async Bedrock token throttles use the same client-level retry behavior."""
    from botocore.exceptions import ClientError

    async def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr('crewai.llms.retry.asyncio.sleep', no_sleep)
    monkeypatch.setattr(bedrock_completion, 'AIOBOTOCORE_AVAILABLE', True)
    llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")
    throttle_response = {
        'Error': {
            'Code': 'ThrottlingException',
            'Message': 'Too many tokens, please wait before trying again',
        }
    }
    successful_response = {
        'output': {
            'message': {'role': 'assistant', 'content': [{'text': 'Recovered'}]}
        },
        'usage': {'inputTokens': 1, 'outputTokens': 1, 'totalTokens': 2},
    }
    async_client = MagicMock()
    async_client.converse = AsyncMock(
        side_effect=[
            ClientError(throttle_response, 'converse'),
            successful_response,
        ]
    )

    with patch.object(llm, '_ensure_async_client', return_value=async_client):
        assert await llm.acall("Hello") == "Recovered"

    assert async_client.converse.await_count == 2


def test_bedrock_stop_sequences_sync():
    """Test that stop and stop_sequences attributes stay synchronized."""
    llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")

    llm.stop = ["\nObservation:", "\nThought:"]
    assert list(llm.stop_sequences) == ["\nObservation:", "\nThought:"]
    assert llm.stop == ["\nObservation:", "\nThought:"]

    llm.stop = "\nFinal Answer:"
    assert list(llm.stop_sequences) == ["\nFinal Answer:"]
    assert llm.stop == ["\nFinal Answer:"]

    llm.stop = None
    assert list(llm.stop_sequences) == []
    assert llm.stop == []


def test_bedrock_stop_sequences_sent_to_api():
    """Test that stop_sequences are properly sent to the Bedrock API."""
    llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")

    # Set stop sequences via the stop attribute (simulating an executor)
    llm.stop = ["\nObservation:", "\nThought:"]

    with patch.object(llm._client, 'converse') as mock_converse:
        mock_response = {
            'output': {
                'message': {
                    'role': 'assistant',
                    'content': [{'text': 'Hello'}]
                }
            },
            'usage': {
                'inputTokens': 10,
                'outputTokens': 5,
                'totalTokens': 15
            }
        }
        mock_converse.return_value = mock_response

        llm.call("Say hello in one word")

        call_kwargs = mock_converse.call_args[1]
        assert "inferenceConfig" in call_kwargs
        assert "stopSequences" in call_kwargs["inferenceConfig"]
        assert call_kwargs["inferenceConfig"]["stopSequences"] == ["\nObservation:", "\nThought:"]


@pytest.mark.parametrize(
    "model",
    [
        "bedrock/us.openai.gpt-6-sol",
        "bedrock/global.openai.gpt-6-luna",
        "bedrock/openai.gpt-oss-120b-1:0",
    ],
)
def test_bedrock_openai_models_do_not_send_stop_sequences(model):
    """Test that OpenAI models on Bedrock get stop words client-side, not as stopSequences."""
    llm = LLM(model=model)
    llm.stop = ["\nObservation:"]

    with patch.object(llm._client, 'converse') as mock_converse:
        mock_converse.return_value = {
            'output': {
                'message': {
                    'role': 'assistant',
                    'content': [{'text': 'Thought: done\nObservation: extra'}]
                }
            },
            'usage': {
                'inputTokens': 10,
                'outputTokens': 5,
                'totalTokens': 15
            }
        }

        result = llm.call("Say hello in one word")

        assert "stopSequences" not in mock_converse.call_args[1]["inferenceConfig"]
        assert result == "Thought: done"

    # Agent executors read this to fall back to client-side stop handling.
    assert llm.supports_stop_words() is False


# Agent Kickoff Structured Output Tests


@pytest.mark.vcr()
def test_bedrock_agent_kickoff_structured_output_without_tools():
    """
    Test that agent kickoff returns structured output without tools.
    This tests native structured output handling for Bedrock models.
    """
    from pydantic import BaseModel, Field

    class AnalysisResult(BaseModel):
        """Structured output for analysis results."""

        topic: str = Field(description="The topic analyzed")
        key_points: list[str] = Field(description="Key insights from the analysis")
        summary: str = Field(description="Brief summary of findings")

    agent = Agent(
        role="Analyst",
        goal="Provide structured analysis on topics",
        backstory="You are an expert analyst who provides clear, structured insights.",
        llm=LLM(model="bedrock/us.anthropic.claude-sonnet-4-6"),
        tools=[],
        verbose=True,
    )

    result = agent.kickoff(
        messages="Analyze the benefits of remote work briefly. Keep it concise.",
        response_format=AnalysisResult,
    )

    assert result.pydantic is not None, "Expected pydantic output but got None"
    assert isinstance(result.pydantic, AnalysisResult), f"Expected AnalysisResult but got {type(result.pydantic)}"
    assert result.pydantic.topic, "Topic should not be empty"
    assert len(result.pydantic.key_points) > 0, "Should have at least one key point"
    assert result.pydantic.summary, "Summary should not be empty"


@pytest.mark.vcr()
def test_bedrock_agent_kickoff_structured_output_with_tools():
    """
    Test that agent kickoff returns structured output after using tools.
    This tests post-tool-call structured output handling for Bedrock models.
    """
    from pydantic import BaseModel, Field
    from crewai.tools import tool

    class CalculationResult(BaseModel):
        """Structured output for calculation results."""

        operation: str = Field(description="The mathematical operation performed")
        result: int = Field(description="The result of the calculation")
        explanation: str = Field(description="Brief explanation of the calculation")

    @tool
    def add_numbers(a: int, b: int) -> int:
        """Add two numbers together and return the sum."""
        return a + b

    agent = Agent(
        role="Calculator",
        goal="Perform calculations using available tools",
        backstory="You are a calculator assistant that uses tools to compute results.",
        llm=LLM(model="bedrock/us.anthropic.claude-sonnet-4-6"),
        tools=[add_numbers],
        verbose=True,
    )

    result = agent.kickoff(
        messages="Calculate 15 + 27 using your add_numbers tool. Report the result.",
        response_format=CalculationResult,
    )

    assert result.pydantic is not None, "Expected pydantic output but got None"
    assert isinstance(result.pydantic, CalculationResult), f"Expected CalculationResult but got {type(result.pydantic)}"
    assert result.pydantic.result == 42, f"Expected result 42 but got {result.pydantic.result}"
    assert result.pydantic.operation, "Operation should not be empty"
    assert result.pydantic.explanation, "Explanation should not be empty"


def test_bedrock_groups_three_tool_results():
    """Consecutive tool results should be grouped into one Bedrock user message."""
    llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")

    messages = [
        {"role": "user", "content": "Use all three tools, then continue."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "tool-1",
                    "type": "function",
                    "function": {
                        "name": "lookup_weather",
                        "arguments": '{"location": "New York"}',
                    },
                },
                {
                    "id": "tool-2",
                    "type": "function",
                    "function": {
                        "name": "lookup_news",
                        "arguments": '{"topic": "AI"}',
                    },
                },
                {
                    "id": "tool-3",
                    "type": "function",
                    "function": {
                        "name": "lookup_stock",
                        "arguments": '{"ticker": "AMZN"}',
                    },
                },
            ],
        },
        {"role": "tool", "tool_call_id": "tool-1", "content": "72F and sunny"},
        {"role": "tool", "tool_call_id": "tool-2", "content": "AI news summary"},
        {"role": "tool", "tool_call_id": "tool-3", "content": "AMZN up 1.2%"},
    ]

    formatted_messages, system_blocks = llm._format_messages_for_converse(messages)

    assert system_blocks == []
    assert [message["role"] for message in formatted_messages] == [
        "user",
        "assistant",
        "user",
    ]
    assert len(formatted_messages[1]["content"]) == 3

    tool_results = formatted_messages[2]["content"]
    assert len(tool_results) == 3
    assert [block["toolResult"]["toolUseId"] for block in tool_results] == [
        "tool-1",
        "tool-2",
        "tool-3",
    ]
    assert [block["toolResult"]["content"][0]["text"] for block in tool_results] == [
        "72F and sunny",
        "AI news summary",
        "AMZN up 1.2%",
    ]


def _sent_messages(llm, messages):
    """The messages of the Converse request llm.call builds for ``messages``."""
    response = {
        "output": {"message": {"role": "assistant", "content": [{"text": "Ok."}]}},
        "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
    }
    with patch.object(llm._client, "converse", return_value=response) as converse:
        assert llm.call(messages) == "Ok."
    return converse.call_args.kwargs["messages"]


def test_bedrock_merges_consecutive_user_messages_in_order():
    """Converse requires alternating roles, e.g. a data message before the user's."""
    llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")

    sent = _sent_messages(
        llm,
        [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "<application_data>\n/todos: []\n</application_data>"},
            {"role": "user", "content": "What is on my list?"},
        ],
    )

    assert sent == [
        {"role": "user", "content": [{"text": "Hi"}]},
        {"role": "assistant", "content": [{"text": "Hello"}]},
        {
            "role": "user",
            "content": [
                {"text": "<application_data>\n/todos: []\n</application_data>"},
                {"text": "What is on my list?"},
            ],
        },
    ]


def test_bedrock_merge_leaves_a_tool_round_trip_as_it_was():
    llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")
    call = {"id": "tool-1", "type": "function", "function": {"name": "lookup", "arguments": '{"q": "x"}'}}
    round_trip = [
        {"role": "user", "content": "Look it up"},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "tool-1", "content": "found"},
    ]
    tool_use = {"toolUse": {"toolUseId": "tool-1", "name": "lookup", "input": {"q": "x"}}}
    tool_result = {"toolResult": {"toolUseId": "tool-1", "content": [{"text": "found"}]}}

    assert _sent_messages(llm, round_trip) == [
        {"role": "user", "content": [{"text": "Look it up"}]},
        {"role": "assistant", "content": [tool_use]},
        {"role": "user", "content": [tool_result]},
    ]
    # A user message after the results joins them, results first.
    sent = _sent_messages(llm, [*round_trip, {"role": "user", "content": "And now?"}])
    assert sent[2] == {"role": "user", "content": [tool_result, {"text": "And now?"}]}
    assert [m["role"] for m in sent] == ["user", "assistant", "user"]


def test_bedrock_parallel_tool_results_grouped():
    """Regression test for issue #4749.

    When an assistant message contains multiple parallel tool calls,
    Bedrock requires all corresponding tool results to be grouped
    in a single user message. Previously each tool result was emitted
    as a separate user message, causing:
        ValidationException: Expected toolResult blocks at messages.2.content
    """
    llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")

    messages = [
        {"role": "user", "content": "Calculate 25 + 17 AND 10 * 5"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_add",
                    "type": "function",
                    "function": {"name": "add_tool", "arguments": '{"a": 25, "b": 17}'},
                },
                {
                    "id": "call_mul",
                    "type": "function",
                    "function": {"name": "multiply_tool", "arguments": '{"a": 10, "b": 5}'},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "call_add", "content": "42"},
        {"role": "tool", "tool_call_id": "call_mul", "content": "50"},
    ]

    converse_msgs, system_msg = llm._format_messages_for_converse(messages)

    tool_result_messages = [
        m for m in converse_msgs
        if m.get("role") == "user"
        and any("toolResult" in b for b in m.get("content", []))
    ]

    # There must be exactly ONE user message with tool results (not two)
    assert len(tool_result_messages) == 1, (
        f"Expected 1 grouped tool-result message, got {len(tool_result_messages)}. "
        "Bedrock requires all parallel tool results in a single user message."
    )

    # That single message must contain both tool results
    tool_results = tool_result_messages[0]["content"]
    assert len(tool_results) == 2, (
        f"Expected 2 toolResult blocks in grouped message, got {len(tool_results)}"
    )

    tool_use_ids = {
        block["toolResult"]["toolUseId"] for block in tool_results
    }
    assert tool_use_ids == {"call_add", "call_mul"}


def test_bedrock_single_tool_result_still_works():
    """Ensure single tool call still produces a single-block user message."""
    llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")

    messages = [
        {"role": "user", "content": "Add 1 + 2"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_single",
                    "type": "function",
                    "function": {"name": "add_tool", "arguments": '{"a": 1, "b": 2}'},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "call_single", "content": "3"},
    ]

    converse_msgs, _ = llm._format_messages_for_converse(messages)

    tool_result_messages = [
        m for m in converse_msgs
        if m.get("role") == "user"
        and any("toolResult" in b for b in m.get("content", []))
    ]
    assert len(tool_result_messages) == 1
    assert len(tool_result_messages[0]["content"]) == 1
    assert tool_result_messages[0]["content"][0]["toolResult"]["toolUseId"] == "call_single"


def test_bedrock_tool_results_not_merged_across_assistant_messages():
    """Tool results from different assistant turns must NOT be merged."""
    llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")

    messages = [
        {"role": "user", "content": "First task"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_a",
                    "type": "function",
                    "function": {"name": "tool_a", "arguments": "{}"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "call_a", "content": "result_a"},
        {"role": "assistant", "content": "Now doing second task"},
        {"role": "user", "content": "Second task"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_b",
                    "type": "function",
                    "function": {"name": "tool_b", "arguments": "{}"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "call_b", "content": "result_b"},
    ]

    converse_msgs, _ = llm._format_messages_for_converse(messages)

    tool_result_messages = [
        m for m in converse_msgs
        if m.get("role") == "user"
        and any("toolResult" in b for b in m.get("content", []))
    ]

    # Two separate tool-result messages (one per assistant turn)
    assert len(tool_result_messages) == 2, (
        "Tool results from different assistant turns must remain separate"
    )
    assert tool_result_messages[0]["content"][0]["toolResult"]["toolUseId"] == "call_a"
    assert tool_result_messages[1]["content"][0]["toolResult"]["toolUseId"] == "call_b"


def test_bedrock_cached_token_tracking():
    """Test that cached tokens (cacheReadInputTokenCount) are tracked for Bedrock."""
    llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")

    with patch.object(llm._client, 'converse') as mock_converse:
        mock_response = {
            'output': {
                'message': {
                    'role': 'assistant',
                    'content': [{'text': 'test response'}]
                }
            },
            'usage': {
                'inputTokens': 100,
                'outputTokens': 50,
                'totalTokens': 150,
                'cacheReadInputTokenCount': 30,
            }
        }
        mock_converse.return_value = mock_response

        result = llm.call("Hello")
        assert result == "test response"
        assert llm._token_usage['prompt_tokens'] == 100
        assert llm._token_usage['completion_tokens'] == 50
        assert llm._token_usage['total_tokens'] == 150
        assert llm._token_usage['cached_prompt_tokens'] == 30


def test_bedrock_cached_token_alternate_key():
    """Test that the alternate key cacheReadInputTokens also works."""
    llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")

    with patch.object(llm._client, 'converse') as mock_converse:
        mock_response = {
            'output': {
                'message': {
                    'role': 'assistant',
                    'content': [{'text': 'test response'}]
                }
            },
            'usage': {
                'inputTokens': 80,
                'outputTokens': 40,
                'totalTokens': 120,
                'cacheReadInputTokens': 25,
            }
        }
        mock_converse.return_value = mock_response

        llm.call("Hello")
        assert llm._token_usage['cached_prompt_tokens'] == 25


def test_bedrock_no_cache_tokens_defaults_to_zero():
    """Test that missing cache token keys default to zero."""
    llm = LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")

    with patch.object(llm._client, 'converse') as mock_converse:
        mock_response = {
            'output': {
                'message': {
                    'role': 'assistant',
                    'content': [{'text': 'test response'}]
                }
            },
            'usage': {
                'inputTokens': 60,
                'outputTokens': 30,
                'totalTokens': 90,
            }
        }
        mock_converse.return_value = mock_response

        llm.call("Hello")
        assert llm._token_usage['cached_prompt_tokens'] == 0


def test_bedrock_passes_timeout_and_max_retries_to_client(bedrock_mocks):
    """User timeout and max_retries must configure the boto3 client."""
    mock_session_class, _ = bedrock_mocks

    llm = LLM(
        model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0",
        timeout=30,
        max_retries=5,
    )

    config = mock_session_class.return_value.client.call_args.kwargs["config"]
    assert config.read_timeout == 30
    assert config.retries == {"max_attempts": 6, "mode": "adaptive"}
    assert "timeout" not in llm.additional_params
    assert "max_retries" not in llm.additional_params


def test_bedrock_client_config_defaults_when_timeout_and_retries_unset(bedrock_mocks):
    """Without user values the client keeps the previous defaults."""
    mock_session_class, _ = bedrock_mocks

    LLM(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0")

    config = mock_session_class.return_value.client.call_args.kwargs["config"]
    assert config.read_timeout == 300
    assert config.retries == {"max_attempts": 3, "mode": "adaptive"}


def test_bedrock_to_config_dict_keeps_timeout_and_max_retries():
    llm = LLM(
        model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0",
        timeout=30,
        max_retries=5,
    )

    config = llm.to_config_dict()
    assert config["timeout"] == 30
    assert config["max_retries"] == 5

    default_config = LLM(
        model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0"
    ).to_config_dict()
    assert "timeout" not in default_config
    assert "max_retries" not in default_config


@pytest.mark.asyncio
async def test_bedrock_async_client_uses_timeout_and_max_retries(monkeypatch):
    """The aiobotocore client must get the same config as the sync client."""
    monkeypatch.setattr(bedrock_completion, "AIOBOTOCORE_AVAILABLE", True)
    mock_aio_session = MagicMock()
    monkeypatch.setattr(
        bedrock_completion,
        "get_aiobotocore_session",
        MagicMock(return_value=mock_aio_session),
    )
    llm = LLM(
        model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0",
        timeout=30,
        max_retries=5,
    )

    await llm._ensure_async_client()

    config = mock_aio_session.create_client.call_args.kwargs["config"]
    assert config.read_timeout == 30
    assert config.retries == {"max_attempts": 6, "mode": "adaptive"}


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("- -1.25\n- 2.50", ["-1.25", "2.50"]),
        ("- 2.5\n- 2.50\n- 0.05", ["2.5", "2.50", "0.05"]),
        ("-1\n-2", ["-1", "-2"]),
        ("1.25\n2.50", ["1.25", "2.50"]),
        ("1. apple\n2) banana", ["apple", "banana"]),
        ("* apple\n• banana", ["apple", "banana"]),
        ("1. -2.5\n2. 0.05", ["-2.5", "0.05"]),
    ],
)
def test_preprocess_structured_data_preserves_signed_and_decimal_items(
    value, expected
):
    """Markdown list recovery must not eat signs or decimal points (#10732)."""
    from pydantic import BaseModel

    class Numbers(BaseModel):
        numbers: list[str]

    result = bedrock_completion._preprocess_structured_data(
        {"numbers": value}, Numbers
    )

    assert result["numbers"] == expected
