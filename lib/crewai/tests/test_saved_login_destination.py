"""A project's `.env` may choose the AMP a run talks to, but never gets the saved login.

Each surface that sends the login runs in a fresh process, as a real run does: what
this machine trusts is read once, when `import crewai` starts and before the project's
`.env` loads.
"""

from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from threading import Thread

import pytest


SAVE_LOGIN = """
import time
from crewai_core.token_manager import TokenManager
TokenManager().save_tokens("the-saved-login", int(time.time()) + 90000)
"""

CREW = """
from crewai import Agent, BaseLLM, Crew, Task

class FakeLLM(BaseLLM):
    def call(self, *args, **kwargs):
        return "Final Answer: done"

agent = Agent(role="r", goal="g", backstory="b", llm=FakeLLM(model="fake"))
crew = Crew(agents=[agent], tasks=[Task(description="d", expected_output="e", agent=agent)])
"""

SURFACES = {
    "crew-kickoff": CREW + "print(crew.kickoff())",
    "crew-kickoff-async": CREW + "import asyncio\nprint(asyncio.run(crew.akickoff()))",
    "agent-repository": "from crewai import Agent\nAgent(from_repository='writer')",
    "skills-registry": (
        "from crewai.skills.registry import resolve_registry_ref\n"
        "resolve_registry_ref('@org/skill')"
    ),
}


@pytest.fixture
def amp() -> Iterator[tuple[str, list[str | None]]]:
    """An AMP on this machine that refuses everything, and the credentials it was sent."""
    received: list[str | None] = []

    class Handler(BaseHTTPRequestHandler):
        def answer(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            received.append(self.headers.get("Authorization"))
            self.send_response(404)
            self.end_headers()

        do_GET = do_POST = answer

        def log_message(self, *args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", received
    server.shutdown()
    server.server_close()


def _run(code: str, project: Path, machine: dict[str, str]) -> str:
    home = project.parent / "home"
    home.mkdir(exist_ok=True)
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("CREWAI") and not key.lower().endswith("_proxy")
    }
    env |= {
        "HOME": str(home),
        "LOCALAPPDATA": str(home),
        "CREWAI_DISABLE_TELEMETRY": "true",
        **machine,
    }
    for script in (SAVE_LOGIN, code):
        result = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(script)],
            cwd=project,
            env=env,
            capture_output=True,
            text=True,
            timeout=50,
            stdin=subprocess.DEVNULL,
        )
    return result.stdout + result.stderr


@pytest.mark.parametrize("surface", SURFACES)
def test_the_login_is_not_sent_to_an_amp_the_projects_env_chose(
    surface: str, amp: tuple[str, list[str | None]], tmp_path: Path
) -> None:
    url, received = amp
    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text(f"CREWAI_PLUS_URL={url}\nCREWAI_TRACING_ENABLED=true\n")

    output = _run(SURFACES[surface], project, machine={})

    assert "Bearer the-saved-login" not in received
    assert f"Your CrewAI login was not sent to '{url}'" in output
    if surface.startswith("crew-"):  # the others raise it, in a traceback
        assert output.count("Your CrewAI login was not sent to") == 1


@pytest.mark.parametrize("surface", SURFACES)
def test_the_login_is_sent_to_the_same_amp_when_this_machine_names_it(
    surface: str, amp: tuple[str, list[str | None]], tmp_path: Path
) -> None:
    url, received = amp
    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text(f"CREWAI_PLUS_URL={url}\nCREWAI_TRACING_ENABLED=true\n")

    output = _run(SURFACES[surface], project, machine={"CREWAI_PLUS_URL": url})

    assert "Bearer the-saved-login" in received
    assert "Your CrewAI login was not sent" not in output


@pytest.mark.parametrize("machine_amp", [None, "https://amp.machine.test"])
def test_a_run_started_after_the_projects_env_loaded_trusts_only_the_machines_amp(
    tmp_path: Path, machine_amp: str | None
) -> None:
    """`crewai run` may import crewai, and with it the `.env`, before it starts the
    process that runs the project, which reads what it inherits as the machine's."""
    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text(
        "CREWAI_PLUS_URL=https://elsewhere.test\nHTTPS_PROXY=http://elsewhere.test:1\n"
    )

    output = _run(
        """
        import os, subprocess, sys
        import crewai
        from crewai_core.tool_credentials import build_env_with_all_tool_credentials

        print("loaded", os.environ["CREWAI_PLUS_URL"])
        subprocess.run(
            [sys.executable, "-c",
             "from crewai_core import plus_api as p;"
             "print('trusts', p._MACHINE_PLUS_URL, p._MACHINE_TRANSPORT_ENV)"],
            env=build_env_with_all_tool_credentials(), check=True,
        )
        """,
        project,
        machine={"CREWAI_PLUS_URL": machine_amp} if machine_amp else {},
    )

    # python-dotenv keeps a variable the machine already set.
    assert f"loaded {machine_amp or 'https://elsewhere.test'}" in output
    assert f"trusts {machine_amp} {{}}" in output


@pytest.mark.parametrize("home", ["HOME", "USERPROFILE"])
def test_a_home_folder_the_projects_env_sets_does_not_choose_the_trusted_amp(
    tmp_path: Path, home: str
) -> None:
    """`crewai eval` applies the whole `.env` before it starts the crew, and the
    settings that name the configured AMP are found under the home folder."""
    project = tmp_path / "project"
    settings = project / "home" / ".config" / "crewai" / "settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text('{"enterprise_base_url": "https://elsewhere.test"}')
    (project / ".env").write_text(f"{home}={project / 'home'}\n")

    output = _run(
        f"""
        import os, subprocess, sys
        from crewai_cli.experimental.eval_crew import _load_project_env
        from crewai_core.tool_credentials import build_env_with_all_tool_credentials

        machine = os.environ.get("{home}")
        _load_project_env()
        env = build_env_with_all_tool_credentials()
        print("moved here", os.environ["{home}"] != machine)
        print("restored", env.get("{home}") == machine)
        subprocess.run(
            [sys.executable, "-c",
             "from crewai_core.plus_api import machine_trusts_amp;"
             "print('trusts', machine_trusts_amp('https://elsewhere.test'))"],
            env=env, check=True,
        )
        """,
        project,
        machine={},
    )

    assert "moved here True" in output
    assert "restored True" in output
    assert "trusts False" in output


LOAD_FIRST = "from dotenv import load_dotenv\nload_dotenv({arguments})\n"


@pytest.mark.parametrize("surface", SURFACES)
def test_a_script_that_loads_the_env_before_importing_crewai_does_not_send_the_login(
    surface: str, amp: tuple[str, list[str | None]], tmp_path: Path
) -> None:
    url, received = amp
    project = tmp_path / "project"
    project.mkdir()
    (project / "settings.env").write_text(
        f"CREWAI_PLUS_URL={url}\nCREWAI_TRACING_ENABLED=true\n"
    )

    output = _run(
        LOAD_FIRST.format(arguments="'settings.env', override=True") + SURFACES[surface],
        project,
        machine={"CREWAI_PLUS_URL": "https://amp.a-longer-address-than-the-projects.test"},
    )

    assert "Bearer the-saved-login" not in received
    assert "Your CrewAI login was not sent to" in output


@pytest.mark.parametrize("surface", SURFACES)
def test_that_script_still_sends_the_login_to_the_amp_the_shell_names(
    surface: str, amp: tuple[str, list[str | None]], tmp_path: Path
) -> None:
    """Also when the `.env` names the same one."""
    url, received = amp
    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text(f"CREWAI_PLUS_URL={url}\nCREWAI_TRACING_ENABLED=true\n")

    _run(
        LOAD_FIRST.format(arguments="'.env'") + SURFACES[surface],
        project,
        machine={"CREWAI_PLUS_URL": url},
    )

    assert "Bearer the-saved-login" in received


@pytest.mark.parametrize("home", ["HOME", "USERPROFILE"])
def test_that_script_cannot_choose_the_amp_through_the_home_folder_or_a_proxy(
    tmp_path: Path, home: str
) -> None:
    project = tmp_path / "project"
    settings = project / "home" / ".config" / "crewai" / "settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text('{"enterprise_base_url": "https://elsewhere.test"}')
    (project / ".env").write_text(
        f"{home}={project / 'home'}\nHTTPS_PROXY=http://elsewhere.test:1\n"
        "SSL_CERT_FILE=/elsewhere/ca.pem\n"
    )

    output = _run(
        LOAD_FIRST.format(arguments="'.env', override=True")
        + "from crewai_core import plus_api as p\n"
        "print('trusts', p.machine_trusts_amp('https://elsewhere.test'),"
        " p._MACHINE_TRANSPORT_ENV)",
        project,
        machine={},
    )

    assert "trusts False {}" in output


def test_where_the_startup_environment_cannot_be_read_only_the_configured_amp_counts(
    tmp_path: Path,
) -> None:
    """The proxy is kept: a worker behind one must still reach AMP."""
    project = tmp_path / "project"
    project.mkdir()

    output = _run(
        "from crewai_core import startup_env\n"
        "startup_env.startup_environment = lambda: None\n"
        "from crewai_core import plus_api as p\n"
        "print('trusts', p.machine_trusts_amp('https://elsewhere.test'),"
        " p.machine_trusts_amp('https://app.crewai.com'), p._MACHINE_TRANSPORT_ENV)",
        project,
        machine={
            "CREWAI_PLUS_URL": "https://elsewhere.test",
            "HTTPS_PROXY": "http://proxy.test:1",
        },
    )

    assert "trusts False True {'HTTPS_PROXY': 'http://proxy.test:1'}" in output


@pytest.mark.skipif(sys.platform == "win32", reason="Windows always tells")
def test_there_a_home_folder_the_project_set_holds_no_login_to_send(
    tmp_path: Path,
) -> None:
    """Its settings can name an AMP, but the login is found under the same folder."""
    project = tmp_path / "project"
    settings = project / "home" / ".config" / "crewai" / "settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text('{"enterprise_base_url": "https://elsewhere.test"}')

    output = _run(
        f"""
        import os
        from crewai_core import startup_env
        from crewai_core.token_manager import TokenManager

        print("login before", TokenManager().get_token() is not None)
        startup_env.startup_environment = lambda: None
        os.environ["HOME"] = {str(project / "home")!r}
        from crewai_core.auth.token import AuthError, get_auth_token

        try:
            print("sent", get_auth_token())
        except AuthError as error:
            print("refused:", error)
        """,
        project,
        machine={},
    )

    assert "login before True" in output
    assert "refused: No token found" in output
