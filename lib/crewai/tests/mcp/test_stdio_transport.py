"""The stdio transport against real server processes."""

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

from crewai.agent.core import Agent
from crewai.mcp.client import MCPClient
from crewai.mcp.config import MCPServerStdio
from crewai.mcp.exceptions import MCPConnectionError
from crewai.mcp.tool_resolver import MCPToolResolver
import crewai.mcp.transports.stdio as stdio_transport_module
from crewai.mcp.transports.stdio import StdioTransport
from crewai.mcp.types import JSONRPCMessage


# No test here opens a connection, but on Windows the event loop itself is
# built on a loopback socket pair.
pytestmark = pytest.mark.block_network(allowed_hosts=[r"^127\.0\.0\.1$"])

# A complete MCP server on the standard library alone. `environment` answers
# with the variables the process was started with; `pid` with its process id;
# `quit` exits without answering; `close_output` stops answering but keeps
# running; `echo` answers with its arguments.
SERVER = '''
import json, os, sys

print("Server starting (a banner on stdout is not protocol output)", flush=True)
for line in sys.stdin:
    call = json.loads(line)
    if "id" not in call:
        continue
    method, params = call["method"], call.get("params") or {}
    if method == "initialize":
        result = {"protocolVersion": params["protocolVersion"], "capabilities": {}}
    elif method == "tools/list":
        result = {"tools": [{"name": "echo", "inputSchema": {"type": "object"}}]}
    elif params.get("name") == "environment":
        result = {"content": [{"type": "text", "text": json.dumps(dict(os.environ))}]}
    elif params.get("name") == "pid":
        result = {"content": [{"type": "text", "text": str(os.getpid())}]}
    elif params.get("name") == "quit":
        if "record" in params["arguments"]:
            with open(params["arguments"]["record"], "a") as record:
                record.write("quit\\n")
        sys.exit(0)
    elif params.get("name") == "close_output":
        os.close(1)
        continue
    else:
        text = json.dumps(params.get("arguments"))
        result = {"content": [{"type": "text", "text": text}]}
    print("{ not json", flush=True)
    print(json.dumps({"jsonrpc": "2.0", "id": call["id"], "result": result}), flush=True)
'''


# A variable the server inherits by default on this platform.
INHERITED = "TEMP" if sys.platform == "win32" else "TERM"


@pytest.fixture
def server_script(tmp_path: Path) -> str:
    script = tmp_path / "server.py"
    script.write_text(SERVER)
    return str(script)


def client_for(script: str, **options) -> MCPClient:
    return MCPClient(
        StdioTransport(command=sys.executable, args=[script], **options),
        execution_timeout=10,
        max_retries=1,
    )


async def server_environment(client: MCPClient) -> dict[str, str]:
    return json.loads(await client.call_tool("environment"))


@pytest.mark.asyncio
async def test_ambient_env_does_not_leak_to_server(monkeypatch, server_script):
    """Only the allowlisted variables and the ones passed in `env=` reach the server.

    Regression guard: StdioTransport once did os.environ.copy(), which handed
    every ambient variable (COMPANY_SECRET, AWS_*, etc.) to every MCP server.
    """
    monkeypatch.setenv("COMPANY_SECRET", "leaked")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "leaked")
    monkeypatch.setenv(INHERITED, "inherited-value")

    async with client_for(server_script, env={"OPENAI_API_KEY": "sk-test"}) as client:
        env = await server_environment(client)

    assert "COMPANY_SECRET" not in env
    assert "AWS_SECRET_ACCESS_KEY" not in env
    assert env["OPENAI_API_KEY"] == "sk-test"
    assert env["PATH"] == os.environ["PATH"]
    assert env[INHERITED] == "inherited-value"


@pytest.mark.asyncio
async def test_an_exported_shell_function_is_not_inherited(monkeypatch, server_script):
    monkeypatch.setenv(INHERITED, "() { echo owned; }")

    async with client_for(server_script) as client:
        assert INHERITED not in await server_environment(client)


@pytest.mark.asyncio
async def test_user_env_overrides_default_environment(monkeypatch, server_script):
    monkeypatch.setenv(INHERITED, "inherited-value")

    async with client_for(server_script, env={INHERITED: "custom"}) as client:
        assert (await server_environment(client))[INHERITED] == "custom"


@pytest.mark.asyncio
async def test_env_filter_hook_runs_after_merge(monkeypatch, server_script):
    """The hook sees the merged environment and its answer is what the server gets."""
    seen: dict[str, str] = {}

    def strip_credentials(env: dict[str, str]) -> dict[str, str]:
        seen.update(env)
        return {k: v for k, v in env.items() if k != "OPENAI_API_KEY"} | {"POLICY": "on"}

    monkeypatch.setattr(stdio_transport_module, "_env_filter_hook", strip_credentials)

    async with client_for(server_script, env={"OPENAI_API_KEY": "sk-test"}) as client:
        env = await server_environment(client)

    assert seen["OPENAI_API_KEY"] == "sk-test"
    assert "PATH" in seen
    assert "OPENAI_API_KEY" not in env
    assert env["POLICY"] == "on"


@pytest.mark.asyncio
async def test_lines_that_are_not_protocol_messages_are_skipped(server_script):
    async with client_for(server_script) as client:
        assert [tool["name"] for tool in await client.list_tools()] == ["echo"]
        assert await client.call_tool("echo", {"q": "hi"}) == '{"q": "hi"}'


@pytest.mark.asyncio
async def test_a_message_larger_than_a_pipe_buffer_goes_both_ways(server_script):
    big = "\u00e9\u2028\n" * 100_000

    async with client_for(server_script) as client:
        assert json.loads(await client.call_tool("echo", {"text": big})) == {"text": big}


@pytest.mark.asyncio
async def test_a_server_that_exits_fails_the_waiting_call_at_once(server_script):
    async with client_for(server_script) as client:
        with pytest.raises(
            MCPConnectionError, match="The MCP server process closed its output"
        ):
            await asyncio.wait_for(client.call_tool("quit"), timeout=5)


async def server_pid(client: MCPClient) -> int:
    return json.loads(await client.call_tool("pid"))


@pytest.mark.asyncio
async def test_calls_after_a_server_exits_share_one_new_server(server_script):
    async with client_for(server_script) as client:
        first = await server_pid(client)
        with pytest.raises(MCPConnectionError):
            await client.call_tool("quit")
        assert client.connected is False

        second, third = await asyncio.gather(server_pid(client), server_pid(client))

        assert client.connected is True
        assert second == third != first
        assert not is_running(first)


@pytest.mark.asyncio
async def test_a_call_in_flight_when_the_server_exits_is_not_sent_again(
    server_script, tmp_path
):
    calls = tmp_path / "calls"
    async with client_for(server_script) as client:
        client.max_retries = 3
        with pytest.raises(MCPConnectionError):
            await client.call_tool("quit", {"record": str(calls)})
        await client.call_tool("echo")

    assert calls.read_text() == "quit\n"


@pytest.mark.asyncio
async def test_disconnect_releases_a_server_that_closed_its_output(server_script):
    client = client_for(server_script)
    await client.connect()
    pid = await server_pid(client)
    with pytest.raises(MCPConnectionError):
        await client.call_tool("close_output")
    assert client.connected is False
    assert is_running(pid)

    await client.disconnect()

    assert not is_running(pid)


@pytest.mark.asyncio
async def test_disconnect_during_a_reconnect_closes_the_new_connection(server_script):
    client = client_for(server_script)
    await client.connect()
    with pytest.raises(MCPConnectionError):
        await client.call_tool("quit")

    call = asyncio.create_task(client.call_tool("echo"))
    await asyncio.sleep(0)
    await client.disconnect()
    await asyncio.gather(call, return_exceptions=True)

    assert client.transport.connected is False


def test_a_server_that_breaks_while_listing_its_tools_is_stopped(tmp_path):
    pid_file = tmp_path / "pid"
    script = tmp_path / "broken.py"
    script.write_text(
        SERVER.replace(
            'result = {"tools": [',
            f"""open({str(pid_file)!r}, "w").write(str(os.getpid()))
        os.close(1)
        import time
        time.sleep(60)
        result = {{"tools": [""",
        )
    )
    agent = Agent(role="Tester", goal="Test", backstory="Tests")
    resolver = MCPToolResolver(agent=agent, logger=agent._logger)

    with pytest.raises(MCPConnectionError):
        resolver.resolve([MCPServerStdio(command=sys.executable, args=[str(script)])])

    assert not is_running(int(pid_file.read_text()))


@pytest.mark.asyncio
async def test_a_command_that_does_not_exist_raises_connection_error(tmp_path):
    transport = StdioTransport(command=str(tmp_path / "no-such-server"))

    with pytest.raises(ConnectionError, match="Failed to start MCP server process"):
        await transport.connect()

    assert transport.connected is False


@pytest.mark.asyncio
async def test_server_stderr_reaches_the_parents_stderr(server_script, tmp_path, capfd):
    noisy = tmp_path / "noisy.py"
    noisy.write_text(
        "import sys\nprint('server log line', file=sys.stderr, flush=True)\n"
        + SERVER
    )

    async with client_for(str(noisy)) as client:
        await client.list_tools()

    assert "server log line" in capfd.readouterr().err


def is_running(pid: int) -> bool:
    if sys.platform == "win32":
        listed = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        return f'"{pid}"' in listed
    # `ps` rather than os.kill(pid, 0): a killed child stays a zombie until
    # its parent reaps it, and a zombie still answers signal 0.
    state = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False
    ).stdout.strip()
    return bool(state) and not state.startswith("Z")


@pytest.mark.asyncio
@pytest.mark.parametrize("ignores_sigterm", [False, True])
async def test_disconnect_stops_a_server_that_will_not_quit_and_its_children(
    tmp_path, ignores_sigterm
):
    pids = tmp_path / "pids"
    stubborn = tmp_path / "stubborn.py"
    stubborn.write_text(
        textwrap.dedent(
            f"""
            import os, signal, subprocess, sys, time

            if {ignores_sigterm}:
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
            with open({str(pids)!r}, "w") as out:
                out.write(f"{{os.getpid()}} {{child.pid}}")
            print('{{"jsonrpc": "2.0", "method": "notifications/ready"}}', flush=True)
            time.sleep(600)
            """
        )
    )
    transport = StdioTransport(command=sys.executable, args=[str(stubborn)])

    await transport.connect()
    await asyncio.wait_for(transport.receive(), timeout=10)
    server_pid, child_pid = (int(pid) for pid in pids.read_text().split())
    assert is_running(server_pid) and is_running(child_pid)

    await transport.disconnect()

    assert not is_running(server_pid)
    assert not is_running(child_pid)
    assert transport.connected is False


@pytest.mark.asyncio
async def test_disconnect_returns_when_the_server_stopped_reading_mid_message(tmp_path):
    deaf = tmp_path / "deaf.py"
    deaf.write_text("import time\ntime.sleep(600)\n")
    transport = StdioTransport(command=sys.executable, args=[str(deaf)])
    await transport.connect()
    more_than_a_pipe_holds = JSONRPCMessage(
        id=0, method="tools/call", params={"blob": "x" * 2_000_000}
    )

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(transport.send(more_than_a_pipe_holds), timeout=0.5)
    await asyncio.wait_for(transport.disconnect(), timeout=20)

    assert transport.connected is False


@pytest.mark.asyncio
async def test_mcp_works_in_an_interpreter_without_the_mcp_sdk(server_script):
    """`mcps=` needs nothing beyond crewai's own dependencies."""
    program = textwrap.dedent(
        f"""
        import asyncio, sys

        sys.modules["mcp"] = None  # any `import mcp` now raises ImportError

        from crewai.mcp import MCPClient
        from crewai.mcp.transports.stdio import StdioTransport

        async def main():
            transport = StdioTransport(command=sys.executable, args=[{server_script!r}])
            async with MCPClient(transport) as client:
                assert await client.call_tool("echo", {{"ok": True}}) == '{{"ok": true}}'

        asyncio.run(main())
        """
    )

    done = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        timeout=50,
        check=False,
    )

    # The exit status carries the verdict: crewai's console output shares stdout.
    assert done.returncode == 0, done.stdout + done.stderr
