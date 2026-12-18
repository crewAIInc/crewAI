"""Compare two task guardrail setups on recorded task outputs.

:func:`compare_guardrails` runs each recorded output through a baseline and a
candidate guardrail setup and reports which outputs changed from fail to pass
or from pass to fail. It replays recorded outputs and calls the guardrails
directly, so it does not run agents or emit guardrail events.
"""

from __future__ import annotations

from collections.abc import Sequence
import inspect
import json
from pathlib import Path
from typing import Any, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from crewai.lite_agent_output import LiteAgentOutput
from crewai.tasks.task_output import TaskOutput
from crewai.utilities.guardrail import GuardrailResult
from crewai.utilities.guardrail_types import GuardrailCallable


GuardrailSetup = GuardrailCallable | Sequence[GuardrailCallable]
"""One guardrail, or a list of guardrails run in order like ``Task.guardrails``."""

_Output: TypeAlias = TaskOutput | LiteAgentOutput


class RecordedTaskOutput(BaseModel):
    """A task output recorded earlier, optionally with the verdict it should get.

    Attributes:
        id: Identifier used in reports.
        output: The recorded task output.
        expected_passed: Whether the output should pass the guardrails, if known.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    output: TaskOutput | LiteAgentOutput
    expected_passed: bool | None = None

    @model_validator(mode="before")
    @classmethod
    def _default_task_output_fields(cls, data: Any) -> Any:
        # TaskOutput requires description and agent; recorded files often
        # only store raw, so fill them in like the file loader does.
        if isinstance(data, dict) and isinstance(data.get("output"), dict):
            output = data["output"]
            if "agent_role" not in output:
                data = {**data, "output": {"description": "", "agent": "", **output}}
        return data


class GuardrailRun(BaseModel):
    """How one guardrail setup judged one recorded output.

    Attributes:
        passed: Whether every guardrail in the setup passed.
        failed_guardrail: Index of the first guardrail that failed, if any.
        detail: The failure message from that guardrail, if any.
    """

    passed: bool
    failed_guardrail: int | None = None
    detail: str | None = None


class GuardrailChange(BaseModel):
    """A recorded output that got a different verdict from the two setups."""

    id: str
    expected_passed: bool | None = None
    baseline: GuardrailRun
    candidate: GuardrailRun


class GuardrailComparisonReport(BaseModel):
    """Verdicts of a baseline and a candidate guardrail setup on the same outputs.

    Attributes:
        total: Number of recorded outputs compared.
        unchanged: Outputs that got the same verdict from both setups.
        now_passes: Outputs the baseline failed and the candidate passed
            (the candidate is looser for these).
        now_fails: Outputs the baseline passed and the candidate failed
            (the candidate is stricter for these).
        labeled: Outputs that carry ``expected_passed``.
        baseline_matches_expected: Labeled outputs whose baseline verdict
            matches the label.
        candidate_matches_expected: Labeled outputs whose candidate verdict
            matches the label.
    """

    total: int
    unchanged: int
    now_passes: list[GuardrailChange] = Field(default_factory=list)
    now_fails: list[GuardrailChange] = Field(default_factory=list)
    labeled: int = 0
    baseline_matches_expected: int = 0
    candidate_matches_expected: int = 0

    @property
    def has_changes(self) -> bool:
        """Whether any output got a different verdict from the two setups."""
        return bool(self.now_passes or self.now_fails)


def load_recorded_task_outputs(path: str | Path) -> list[RecordedTaskOutput]:
    """Load recorded task outputs from a JSON Lines or JSON file.

    Each record is either a task output object (with at least ``raw``) or an
    object with an ``output`` field holding one. Optional ``id`` and
    ``expected_passed`` fields are read from the record. When ``id`` is
    missing, the record's position (starting at 1) is used. Missing
    ``description`` and ``agent`` fields default to empty strings.

    Args:
        path: Path to a ``.jsonl`` file with one record per line, or a
            ``.json`` file holding a list of records.

    Returns:
        The recorded outputs, in file order.

    Raises:
        ValueError: If a record is not valid JSON, is not an object, has an
            invalid output, has an empty ``id``, or repeats an ``id``.
            Records with ``agent_role`` are read as ``LiteAgentOutput``.
    """
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8")
    raw_records: list[tuple[str, Any]] = []
    if file_path.suffix.lower() == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"{file_path}: invalid JSON: {e}") from e
        if not isinstance(data, list):
            raise ValueError(f"{file_path}: expected a JSON list of records")
        raw_records = [(f"record {i}", item) for i, item in enumerate(data, start=1)]
    else:
        for line_no, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                raw_records.append((f"line {line_no}", json.loads(line)))
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"{file_path}: line {line_no}: invalid JSON: {e}"
                ) from e

    records: list[RecordedTaskOutput] = []
    seen: set[str] = set()
    for position, (where, item) in enumerate(raw_records, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"{file_path}: {where}: expected a JSON object")
        output_data = item.get("output", item)
        if not isinstance(output_data, dict):
            raise ValueError(f"{file_path}: {where}: 'output' must be an object")
        output: _Output
        try:
            if "agent_role" in output_data:
                output = LiteAgentOutput.model_validate(output_data)
            else:
                output = TaskOutput.model_validate(
                    {"description": "", "agent": "", **output_data}
                )
        except ValidationError as e:
            raise ValueError(f"{file_path}: {where}: invalid output: {e}") from e
        raw_id = item.get("id")
        record_id = str(position) if raw_id is None else str(raw_id)
        if not record_id.strip():
            raise ValueError(f"{file_path}: {where}: 'id' must not be empty")
        if record_id in seen:
            raise ValueError(f"{file_path}: {where}: duplicate id {record_id!r}")
        seen.add(record_id)
        expected = item.get("expected_passed")
        if expected is not None and not isinstance(expected, bool):
            raise ValueError(
                f"{file_path}: {where}: 'expected_passed' must be true or false"
            )
        records.append(
            RecordedTaskOutput(id=record_id, output=output, expected_passed=expected)
        )
    return records


def _as_list(setup: GuardrailSetup, name: str) -> list[GuardrailCallable]:
    if isinstance(setup, (str, bytes)):
        raise TypeError(
            f"{name} guardrail 0 must be a callable; string guardrails "
            "call an LLM and are not supported here"
        )
    guardrails = list(setup) if isinstance(setup, Sequence) else [setup]
    for index, guardrail in enumerate(guardrails):
        if isinstance(guardrail, str) or not callable(guardrail):
            raise TypeError(
                f"{name} guardrail {index} must be a callable; string guardrails "
                "call an LLM and are not supported here"
            )
    return guardrails


def _apply_result(output: _Output, result: Any) -> _Output:
    """Pass a guardrail's result on to the next guardrail, as ``Task`` does.

    Only ``raw`` is updated. ``Task`` also rebuilds ``pydantic`` and
    ``json_dict`` from the new ``raw`` using the task's output model, which is
    not part of a recorded output, so those fields keep their recorded values.
    """
    if isinstance(result, (TaskOutput, LiteAgentOutput)):
        return result
    if isinstance(result, BaseModel):
        output.raw = result.model_dump_json()
    elif isinstance(result, dict):
        output.raw = json.dumps(result, default=str)
    elif isinstance(result, str):
        output.raw = result
    return output


def _run_setup(
    record: RecordedTaskOutput, guardrails: list[GuardrailCallable], name: str
) -> GuardrailRun:
    output = record.output.model_copy(deep=True)
    for index, guardrail in enumerate(guardrails):
        try:
            returned: Any = guardrail(output)
        except Exception as e:
            raise RuntimeError(
                f"{name} guardrail {index} raised {type(e).__name__} on "
                f"recorded output {record.id!r}: {e}"
            ) from e
        if inspect.isawaitable(returned):
            if inspect.iscoroutine(returned):
                returned.close()
            raise TypeError(
                f"{name} guardrail {index} on recorded output {record.id!r} "
                "returned an awaitable; only synchronous guardrails are supported"
            )
        try:
            result = GuardrailResult.from_tuple(returned)
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"{name} guardrail {index} on recorded output {record.id!r} "
                f"must return a (bool, Any) tuple: {e}"
            ) from e
        if not result.success:
            detail = None if result.error is None else str(result.error)
            return GuardrailRun(passed=False, failed_guardrail=index, detail=detail)
        if result.result is None:
            raise ValueError(
                f"{name} guardrail {index} on recorded output {record.id!r} "
                "returned None as result, which a task does not allow"
            )
        output = _apply_result(output, result.result)
    return GuardrailRun(passed=True)


def compare_guardrails(
    recorded: Sequence[RecordedTaskOutput],
    *,
    baseline: GuardrailSetup,
    candidate: GuardrailSetup,
) -> GuardrailComparisonReport:
    """Run recorded task outputs through two guardrail setups and compare verdicts.

    Each setup is one guardrail callable or a sequence of them. A sequence is
    run in order, and a passing guardrail's result is passed to the next one,
    as ``Task`` does with ``guardrails``. An output passes a setup only if
    every guardrail in it passes. Each guardrail runs once per output; retries
    are not simulated, because a retry would ask the agent for a new output.

    Args:
        recorded: Recorded outputs, for example from
            :func:`load_recorded_task_outputs`.
        baseline: The current guardrail setup.
        candidate: The proposed guardrail setup.

    Returns:
        A report listing outputs that now pass and outputs that now fail,
        plus how often each setup agreed with ``expected_passed`` labels.

    Raises:
        TypeError: If a setup contains a string or non-callable guardrail, or
            a guardrail returns an awaitable.
        ValueError: If record ids repeat, or a guardrail returns something
            other than a valid ``(bool, Any)`` tuple.
        RuntimeError: If a guardrail raises while checking an output.
    """
    baseline_list = _as_list(baseline, "baseline")
    candidate_list = _as_list(candidate, "candidate")

    seen: set[str] = set()
    for record in recorded:
        if not record.id.strip():
            raise ValueError("recorded output ids must not be empty")
        if record.id in seen:
            raise ValueError(f"duplicate recorded output id {record.id!r}")
        seen.add(record.id)

    report = GuardrailComparisonReport(total=len(recorded), unchanged=0)
    for record in recorded:
        before = _run_setup(record, baseline_list, "baseline")
        after = _run_setup(record, candidate_list, "candidate")
        if record.expected_passed is not None:
            report.labeled += 1
            report.baseline_matches_expected += before.passed == record.expected_passed
            report.candidate_matches_expected += after.passed == record.expected_passed
        if before.passed == after.passed:
            report.unchanged += 1
            continue
        change = GuardrailChange(
            id=record.id,
            expected_passed=record.expected_passed,
            baseline=before,
            candidate=after,
        )
        if after.passed:
            report.now_passes.append(change)
        else:
            report.now_fails.append(change)
    return report
