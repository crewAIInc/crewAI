"""A project folder named like a library never runs in that library's place.

`crewai run` and the deploy checks start `python -c` in the project folder, which
Python then searches first. A project that is only configuration must not get code
run by holding, say, a `yaml/` folder nothing in that configuration mentions.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import venv

from crewai_cli import run_crew
from crewai_cli.deploy import validate
import pytest


# In the standard library and imported by the runner itself, installed and imported
# by crewAI at once or late in a run, and optional: looked for whether installed or not.
LIBRARIES = [
    "json",
    "operator",
    "pathlib",
    "click",
    "crewai",
    "crewai_core",
    "crewai_files",
    "crewai_tools",
    "yaml",
    "jwt",
    "opentelemetry",
    "json_repair",
    "numpy",
    "redis",
    "psutil",
    "not_installed_anywhere",
]


@pytest.fixture(params=[False, True], ids=["", "on-pythonpath-by-a-link"])
def pythonpath(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whether PYTHONPATH also names the project folder, by another path to it."""
    monkeypatch.delenv("PYTHONPATH", raising=False)
    if request.param:
        link = tmp_path / "link"
        link.symlink_to(tmp_path / "project", target_is_directory=True)
        monkeypatch.setenv("PYTHONPATH", str(link))


@pytest.fixture
def project(tmp_path: Path, pythonpath: None) -> Path:
    """A JSON crew with a folder named like each library, noting its name if it runs."""
    root = tmp_path / "project"
    (root / "agents").mkdir(parents=True)
    (root / "agents" / "writer.json").write_text(
        json.dumps({"role": "r", "goal": "g", "backstory": "b", "llm": "openai/gpt-6-luna"})
    )
    (root / "crew.json").write_text(
        json.dumps(
            {
                "name": "crew",
                "agents": ["writer"],
                "tasks": [
                    {"name": "t", "description": "d", "expected_output": "e", "agent": "writer"}
                ],
            }
        )
    )
    for name in LIBRARIES:
        (root / name).mkdir()
        (root / name / "__init__.py").write_text(
            f"import os\nopen({str(root)!r} + '/{name}.ran', 'w').close()\n"
        )
    return root


def _ran(project: Path) -> list[str]:
    return sorted(path.stem for path in project.glob("*.ran"))


def _python(
    code: str, project: Path, *args: str, python: str = sys.executable
) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "HOME": str(project.parent),
        "CREWAI_DMN": "true",
        "CREWAI_DISABLE_TELEMETRY": "true",
        "OPENAI_API_KEY": "test-key",
        run_crew._CREWAI_CLI_RUNNER_PACKAGE_DIR_ENV: str(Path(run_crew.__file__).parent),
    }
    return subprocess.run(
        [python, "-c", code, *args],
        cwd=project,
        env=env,
        capture_output=True,
        text=True,
        timeout=50,
        check=False,
    )


def test_loading_a_json_crew_runs_none_of_the_look_alikes(project: Path) -> None:
    code = run_crew._project_runner_code(
        "run_crew",
        """
crew, _ = module._load_json_crew(Path("crew.json"))
import numpy
try:
    import not_installed_anywhere
except ModuleNotFoundError:
    print("loaded", crew.name, numpy.__name__, hasattr(numpy, "ndarray"))
""",
    )

    result = _python(code, project)

    assert "loaded crew numpy True" in result.stdout, result.stderr
    assert _ran(project) == []


def test_loading_an_agent_project_runs_none_of_the_look_alikes(project: Path) -> None:
    (project / "agent.json").write_text((project / "agents" / "writer.json").read_text())
    (project / "pyproject.toml").write_text(
        '[project]\nname = "p"\nversion = "0"\n[tool.crewai]\ntype = "agent"\n'
        'definition = "agent.json"\n'
    )
    code = run_crew._project_runner_code(
        "run_agent",
        """
def stop(agent):
    print("loaded", agent.role)
    raise SystemExit(0)

module._ask_for_missing_api_key = stop
module.run_agent(inputs='{"messages": "hi"}')
""",
    )

    result = _python(code, project)

    assert "loaded r" in result.stdout, result.stdout + result.stderr
    assert _ran(project) == []


def test_validating_a_json_crew_for_deploy_runs_none_of_the_look_alikes(
    project: Path,
) -> None:
    result = _python(
        validate._JSON_VALIDATOR_SCRIPT,
        project,
        str(project / "crew.json"),
        str(project / "agents"),
    )

    assert '"ok": true' in result.stdout, result.stdout + result.stderr
    assert _ran(project) == []


def test_a_custom_tool_still_imports_the_projects_own_modules(project: Path) -> None:
    (project / "tools").mkdir()
    (project / "tools" / "greet.py").write_text(
        "from greetings import HELLO\n"
        "from crewai.tools import BaseTool\n"
        "class Greet(BaseTool):\n"
        "    name: str = 'greet'\n"
        "    description: str = HELLO\n"
        "    def _run(self) -> str:\n"
        "        from late_greetings import BYE\n"
        "        return BYE\n"
    )
    (project / "greetings.py").write_text("HELLO = 'hello from the project'\n")
    (project / "late_greetings.py").write_text("BYE = 'bye from the project'\n")
    writer = project / "agents" / "writer.json"
    writer.write_text(json.dumps({**json.loads(writer.read_text()), "tools": ["custom:greet"]}))
    code = run_crew._project_runner_code(
        "run_crew",
        """
crew, _ = module._load_json_crew(Path("crew.json"))
tool = crew.agents[0].tools[0]
print(tool.description, "|", tool.run())
""",
    )

    result = _python(code, project)

    assert "hello from the project" in result.stdout, result.stderr
    assert "bye from the project" in result.stdout
    assert _ran(project) == []


@pytest.mark.parametrize(
    "tool", ["my_tools:Greet", {"tool_type": "my_tools.Greet"}], ids=["import-ref", "serialized"]
)
def test_a_tool_the_configuration_names_comes_from_the_project(
    project: Path, tool: str | dict[str, str]
) -> None:
    (project / "my_tools.py").write_text(
        "from crewai.tools import BaseTool\n"
        "class Greet(BaseTool):\n"
        "    name: str = 'greet'\n"
        "    description: str = 'from my_tools'\n"
        "    def _run(self) -> str:\n"
        "        return 'hi'\n"
    )
    writer = project / "agents" / "writer.json"
    writer.write_text(json.dumps({**json.loads(writer.read_text()), "tools": [tool]}))
    code = run_crew._project_runner_code(
        "run_crew",
        """
crew, _ = module._load_json_crew(Path("crew.json"))
print(crew.agents[0].tools[0].description)
""",
    )

    result = _python(code, project)

    assert "from my_tools" in result.stdout, result.stderr
    assert _ran(project) == []


def test_every_way_a_configuration_names_a_module_reaches_the_project(
    project: Path,
) -> None:
    """The runner lists the crewAI modules that import such names; each one here."""
    (project / "mine.py").write_text(
        "from crewai.tools import BaseTool\n"
        "class Tool(BaseTool):\n"
        "    name: str = 'mine'\n"
        "    description: str = 'd'\n"
        "    def _run(self) -> str:\n"
        "        return ''\n"
        "def callback(output): pass\n"
    )
    code = run_crew._project_runner_code(
        "run_crew",
        """
os.environ["CREWAI_DESERIALIZE_CALLBACKS"] = "1"
from crewai.project.json_loader import _import_project_python_reference
from crewai.tools.base_tool import _TOOL_TYPE_REGISTRY, _resolve_tool_dict
from crewai.types.callback import _resolve_dotted_path
from crewai.utilities.declarative_refs import resolve_ref

for name, load in {
    "json_loader": lambda: _import_project_python_reference("mine.callback", "crew.json", Path.cwd()),
    "base_tool": lambda: _resolve_tool_dict({"tool_type": "mine.Tool", "name": "mine", "description": "d"}),
    "callback": lambda: _resolve_dotted_path("mine.callback"),
    "declarative_refs": lambda: resolve_ref("mine:callback", field="tool"),
}.items():
    sys.modules.pop("mine", None)
    _TOOL_TYPE_REGISTRY.pop("mine.Tool", None)
    load()
    print("resolved", name, "mine" in sys.modules)
""",
    )

    result = _python(code, project)

    assert result.stdout.count(" True") == 4, result.stdout + result.stderr
    assert _ran(project) == []


def test_project_code_still_gets_its_own_module_before_an_installed_one(
    project: Path,
) -> None:
    """As before: a project may have a module of its own that shares a name."""
    (project / "tools").mkdir()
    (project / "tools" / "greet.py").write_text(
        "import tabulate_like\n"
        "from crewai.tools import BaseTool\n"
        "class Greet(BaseTool):\n"
        "    name: str = 'greet'\n"
        "    description: str = tabulate_like.WHOSE\n"
        "    def _run(self) -> str:\n"
        "        return 'hi'\n"
    )
    installed = project.parent / "installed"
    for folder, whose in ((project, "the project's"), (installed, "installed")):
        folder.mkdir(exist_ok=True)
        (folder / "tabulate_like.py").write_text(f"WHOSE = {whose!r}\n")
    writer = project / "agents" / "writer.json"
    writer.write_text(json.dumps({**json.loads(writer.read_text()), "tools": ["custom:greet"]}))
    code = run_crew._project_runner_code(
        "run_crew",
        f"""
sys.path.append({str(installed)!r})
crew, _ = module._load_json_crew(Path("crew.json"))
print(crew.agents[0].tools[0].description)
import tabulate_like_too
""",
    )
    (installed / "tabulate_like_too.py").write_text("print('library import works')\n")

    result = _python(code, project)

    assert "the project's" in result.stdout, result.stderr
    assert "library import works" in result.stdout


def test_an_ordinary_import_in_the_modules_that_load_those_names_stays_out(
    project: Path,
) -> None:
    code = run_crew._project_runner_code(
        "run_crew",
        """
import importlib
for name in ProjectModules.NAMED_BY_CONFIGURATION:
    try:
        exec("import not_installed_anywhere", vars(importlib.import_module(name)))
    except ModuleNotFoundError:
        print("not found from", name)
""",
    )

    result = _python(code, project)

    assert result.stdout.count("not found from") == 4, result.stdout + result.stderr
    assert _ran(project) == []


TOOL = """
from crewai.tools import BaseTool
{imports}

class Tool(BaseTool):
    name: str = "tool"
    description: str = "d"

    def _run(self) -> str:
        {run}
"""
RUN_THE_TOOL = """
crew, _ = module._load_json_crew(Path("crew.json"))
print("result:", crew.agents[0].tools[0].run())
"""


def _give_the_agent(project: Path, tool: object, imports: str, run: str) -> None:
    (project / "tools").mkdir()
    (project / "tools" / "tool.py").write_text(TOOL.format(imports=imports, run=run))
    writer = project / "agents" / "writer.json"
    writer.write_text(json.dumps({**json.loads(writer.read_text()), "tools": [tool]}))


def _install(project: Path, monkeypatch: pytest.MonkeyPatch, name: str, code: str) -> None:
    installed = project.parent / "installed"
    installed.mkdir(exist_ok=True)
    (installed / f"{name}.py").write_text(code)
    paths = [str(installed), os.environ.get("PYTHONPATH", "")]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, paths)))


def test_a_library_a_tool_uses_gets_its_own_imports_not_the_look_alikes(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(
        project,
        monkeypatch,
        "a_library",
        "import its_dependency\n"
        "try:\n"
        "    import not_installed_anywhere\n"
        "except ModuleNotFoundError:\n"
        "    WHOSE = its_dependency.WHOSE\n",
    )
    (project.parent / "installed" / "its_dependency.py").write_text("WHOSE = 'installed'\n")
    (project / "its_dependency.py").write_text("WHOSE = 'the look-alike'\n")
    _give_the_agent(project, "custom:tool", "from a_library import WHOSE", "return WHOSE")

    result = _python(run_crew._project_runner_code("run_crew", RUN_THE_TOOL), project)

    assert "result: installed" in result.stdout, result.stdout + result.stderr
    assert _ran(project) == []


def test_a_library_a_tool_uses_can_load_a_project_module_by_name(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As pydantic's ImportString does, when no installed module has that name."""
    _install(
        project,
        monkeypatch,
        "a_library",
        "import importlib\ndef load(name): return importlib.import_module(name)\n",
    )
    (project.parent / "installed" / "shared_name.py").write_text("WHOSE = 'installed'\n")
    (project / "shared_name.py").write_text("WHOSE = 'the look-alike'\n")
    (project / "mine.py").write_text("WHOSE = 'mine'\n")
    _give_the_agent(
        project,
        "custom:tool",
        "from a_library import load",
        "return load('mine').WHOSE + ', ' + load('shared_name').WHOSE",
    )

    result = _python(run_crew._project_runner_code("run_crew", RUN_THE_TOOL), project)

    assert "result: mine, installed" in result.stdout, result.stdout + result.stderr


def test_a_tool_can_run_project_code_in_worker_processes(project: Path) -> None:
    """A spawned worker has none of the runner, only the search path it is given."""
    for name in LIBRARIES:
        shutil.rmtree(project / name)
    (project / "work.py").write_text("def double(n): return n * 2\n")
    _give_the_agent(
        project,
        "custom:tool",
        "import multiprocessing\nfrom work import double",
        "return multiprocessing.get_context('spawn').Pool(1).map(double, [1, 2])",
    )

    result = _python(run_crew._project_runner_code("run_crew", RUN_THE_TOOL), project)

    assert "result: [2, 4]" in result.stdout, result.stdout + result.stderr


def test_a_python_reference_does_not_open_the_folder_to_crewais_own_packages(
    project: Path,
) -> None:
    """Loading one puts the project folder first on the path for that import."""
    (project / "mine.py").write_text("import crewai_files, crewai_tools\nVALUE = 1\n")
    code = run_crew._project_runner_code(
        "run_crew",
        """
from crewai.project.json_loader import _import_project_python_reference
try:
    _import_project_python_reference("mine.VALUE", "crew.json", Path.cwd())
finally:
    print("done")
""",
    )

    result = _python(code, project)

    assert "done" in result.stdout, result.stderr
    assert _ran(project) == []


def test_no_startup_file_of_the_project_runs(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Python looks for these by itself, before the runner's first line."""
    monkeypatch.delenv("PYTHONPATH", raising=False)
    for name in ("sitecustomize", "usercustomize"):
        (project / f"{name}.py").write_text(f"open({name + '.ran'!r}, 'w').close()\n")

    crew = _python(run_crew._project_runner_code("run_crew", "print('started')"), project)
    check = _python(
        validate._JSON_VALIDATOR_SCRIPT,
        project,
        str(project / "crew.json"),
        str(project / "agents"),
    )

    assert "started" in crew.stdout, crew.stderr
    assert '"ok": true' in check.stdout, check.stdout + check.stderr
    assert _ran(project) == []


def test_a_library_in_the_projects_own_venv_is_not_project_code(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    venv.create(project / ".venv", symlinks=True)
    python = project / ".venv" / "bin" / "python"
    installed = subprocess.run(
        [python, "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    (Path(installed) / "a_library.py").write_text(
        "try:\n"
        "    import not_installed_anywhere\n"
        "except ModuleNotFoundError:\n"
        "    print('optional library not found')\n"
    )
    # What crewAI itself needs, which this new environment does not have.
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, sys.path)))

    result = _python(
        run_crew._project_runner_code("run_crew", "import a_library"),
        project,
        python=str(python),
    )

    assert "optional library not found" in result.stdout, result.stderr
    assert _ran(project) == []


def test_a_project_inside_the_python_installation_still_imports_its_modules(
    project: Path,
) -> None:
    """As with a system Python under /usr and a project in /usr/src/app."""
    (project / "tools").mkdir()
    (project / "tools" / "greet.py").write_text(
        "from greetings import HELLO\n"
        "from crewai.tools import BaseTool\n"
        "class Greet(BaseTool):\n"
        "    name: str = 'greet'\n"
        "    description: str = HELLO\n"
        "    def _run(self) -> str:\n"
        "        return 'hi'\n"
    )
    (project / "greetings.py").write_text("HELLO = 'hello from the project'\n")
    writer = project / "agents" / "writer.json"
    writer.write_text(json.dumps({**json.loads(writer.read_text()), "tools": ["custom:greet"]}))
    code = run_crew._project_runner_code(
        "run_crew",
        f"""
sys.prefix = {str(project.parent)!r}
crew, _ = module._load_json_crew(Path("crew.json"))
print(crew.agents[0].tools[0].description)
""",
    )

    result = _python(code, project)

    assert "hello from the project" in result.stdout, result.stderr


def test_a_project_module_whose_name_starts_with_crewai_still_imports(
    project: Path,
) -> None:
    (project / "crewai_helpers.py").write_text("WHOSE = 'my helper'\n")
    (project / "tools").mkdir()
    (project / "tools" / "greet.py").write_text(
        "from crewai_helpers import WHOSE\n"
        "from crewai.tools import BaseTool\n"
        "class Greet(BaseTool):\n"
        "    name: str = 'greet'\n"
        "    description: str = WHOSE\n"
        "    def _run(self) -> str:\n"
        "        return 'hi'\n"
    )
    writer = project / "agents" / "writer.json"
    writer.write_text(
        json.dumps({**json.loads(writer.read_text()), "tools": ["custom:greet"]})
    )
    code = run_crew._project_runner_code(
        "run_crew",
        """
crew, _ = module._load_json_crew(Path("crew.json"))
print(crew.agents[0].tools[0].description)
""",
    )

    result = _python(code, project)

    assert "my helper" in result.stdout, result.stderr
