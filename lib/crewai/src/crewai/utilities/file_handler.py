from __future__ import annotations

from datetime import datetime
import json
import os
import stat
import tempfile
from typing import TYPE_CHECKING, Any, TypedDict

from crewai_core.constants import PICKLE_UNSUPPORTED_MESSAGE
from crewai_core.lock_store import lock as store_lock
from typing_extensions import Unpack


if TYPE_CHECKING:
    from crewai.hooks.tool_hooks import ToolCallHookContext
    from crewai.tools.tool_failure import ToolFailure


def log_tool_call(
    context: ToolCallHookContext,
    *,
    failure: ToolFailure | None = None,
    blocked: bool = False,
) -> None:
    """Write one outcome per logical call, without arguments, results or error text."""
    crew = context.crew
    if (
        crew is None
        or not isinstance(crew.output_log_file, str)
        or not crew.output_log_file.endswith(".json")
    ):
        return

    from crewai.tools.tool_failure import ToolFailureReason

    if blocked or (
        failure is not None
        and failure.reason is ToolFailureReason.EXCEPTION
        and failure.code == "PermissionError"
    ):
        status = "refused"
    elif failure is not None:
        status = "error"
    else:
        status = "success"

    entry: LogEntry = {"tool": context.tool_name, "status": status}
    if context.task and context.task.name:
        entry["task_name"] = context.task.name
    if context.agent:
        entry["agent"] = context.agent.role
    crew._file_handler.log(**entry)


class LogEntry(TypedDict, total=False):
    """TypedDict for log entry kwargs with optional fields for flexibility."""

    task_name: str
    task: str
    agent: str
    status: str
    output: str
    input: str
    message: str
    level: str
    crew: str
    flow: str
    tool: str
    error: str
    duration: float
    metadata: dict[str, Any]


class FileHandler:
    """Handler for file operations supporting both JSON and text-based logging.

    Attributes:
        _path: The path to the log file.
    """

    def __init__(self, file_path: bool | str) -> None:
        """Initialize the FileHandler with the specified file path.
        Args:
            file_path: Path to the log file or boolean flag.
        """
        self._initialize_path(file_path)

    def _initialize_path(self, file_path: bool | str) -> None:
        """Initialize the file path based on the input type.

        Args:
            file_path: Path to the log file or boolean flag.

        Raises:
            ValueError: If file_path is neither a string nor a boolean.
        """
        if file_path is True:
            self._path = os.path.join(os.curdir, "logs.txt")

        elif isinstance(file_path, str):
            if file_path.endswith((".json", ".txt")):
                self._path = file_path
            else:
                self._path = file_path + ".txt"

        else:
            raise ValueError("file_path must be a string or boolean.")

    def log(self, **kwargs: Unpack[LogEntry]) -> None:
        """Log data with structured fields.

        Keyword Args:
            task_name: Name of the task.
            task: Description of the task.
            agent: Name of the agent.
            status: Status of the operation.
            output: Output data.
            input: Input data.
            message: Log message.
            level: Log level (e.g., INFO, ERROR).
            crew: Name of the crew.
            flow: Name of the flow.
            tool: Name of the tool used.
            error: Error message if any.
            duration: Duration of the operation in seconds.
            metadata: Additional metadata as a dictionary.

        Raises:
            ValueError: If logging fails.
        """
        try:
            with store_lock(f"file:{os.path.realpath(self._path)}"):
                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                log_entry = {"timestamp": now, **kwargs}

                if self._path.endswith(".json"):
                    try:
                        with open(self._path, encoding="utf-8") as read_file:
                            existing_data = json.load(read_file)
                            existing_data.append(log_entry)
                    except (json.JSONDecodeError, FileNotFoundError):
                        existing_data = [log_entry]

                    serialized = json.dumps(existing_data, indent=4)
                    with open(self._path, "w", encoding="utf-8") as write_file:
                        write_file.write(serialized)
                        write_file.write("\n")

                else:
                    message = (
                        f"{now}: "
                        + ", ".join(
                            [f'{key}="{value}"' for key, value in kwargs.items()]
                        )
                        + "\n"
                    )
                    with open(self._path, "a", encoding="utf-8") as file:
                        file.write(message)

        except Exception as e:
            raise ValueError(f"Failed to log message: {e!s}") from e


class JSONHandler:
    """Handler for saving and loading JSON data.

    Attributes:
        file_path: The path to the JSON file.
    """

    def __init__(self, file_name: str) -> None:
        """Initialize the JSONHandler with the name of the file where data will be stored.

        The file will be saved in the current directory.

        Args:
            file_name: The name of the file for saving and loading data.
        """
        if file_name.endswith(".pkl"):
            raise ValueError(PICKLE_UNSUPPORTED_MESSAGE.format(file_name=file_name))
        if not file_name.endswith(".json"):
            raise ValueError("Training data filename must end with .json")

        self.file_path = os.path.join(os.getcwd(), file_name)

    def initialize_file(self) -> None:
        """Initialize the file with an empty dictionary and overwrite any existing data."""
        self.save({})

    def save(self, data: Any) -> None:
        """
        Save the data to the specified file as JSON.

        Args:
          data: The data to be saved to the file.
        """
        target_path = os.path.realpath(self.file_path)
        with store_lock(f"file:{target_path}"):
            file_descriptor, temporary_path = tempfile.mkstemp(
                dir=os.path.dirname(target_path),
                prefix=f".{os.path.basename(target_path)}.",
                suffix=".tmp",
            )
            try:
                with os.fdopen(file_descriptor, "w", encoding="utf-8") as file:
                    json.dump(data, file)
                    file.flush()
                    os.fsync(file.fileno())
                if os.path.exists(target_path):
                    mode = stat.S_IMODE(os.stat(target_path).st_mode)
                else:
                    umask = os.umask(0)
                    os.umask(umask)
                    mode = 0o666 & ~umask
                os.chmod(temporary_path, mode)
                os.replace(temporary_path, target_path)
            except Exception:
                if os.path.exists(temporary_path):
                    os.remove(temporary_path)
                raise

    def load(self) -> Any:
        """Load the data from the specified JSON file.

        Returns:
            The data loaded from the file.
        """
        if not os.path.exists(self.file_path):
            return {}

        with store_lock(f"file:{os.path.realpath(self.file_path)}"):
            try:
                with open(self.file_path, encoding="utf-8") as file:
                    data = json.load(file)
            except FileNotFoundError:
                return {}
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                raise ValueError(
                    f"Training data file contains invalid JSON: {self.file_path}"
                ) from error

        if not isinstance(data, dict):
            raise ValueError(
                f"Training data file must contain a JSON object: {self.file_path}"
            )
        return data
