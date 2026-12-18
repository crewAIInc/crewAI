"""Tests for comparing two guardrail setups on recorded task outputs."""

from dataclasses import dataclass
import json
from typing import Any

import pytest

from crewai.lite_agent_output import LiteAgentOutput
from crewai.tasks.decision_guardrail import DecisionGuardrail
from crewai.tasks.guardrail_comparison import (
    RecordedTaskOutput,
    compare_guardrails,
    load_recorded_task_outputs,
)
from crewai.tasks.task_output import TaskOutput


def record(
    record_id: str, raw: str, expected_passed: bool | None = None
) -> RecordedTaskOutput:
    return RecordedTaskOutput(
        id=record_id,
        output=TaskOutput(description="Write a summary", agent="writer", raw=raw),
        expected_passed=expected_passed,
    )


def max_words(limit: int) -> Any:
    def guardrail(output: TaskOutput) -> tuple[bool, Any]:
        words = len(output.raw.split())
        if words > limit:
            return False, f"{words} words, limit is {limit}"
        return True, output.raw

    return guardrail


def must_mention(word: str) -> Any:
    def guardrail(output: TaskOutput) -> tuple[bool, Any]:
        if word not in output.raw.lower():
            return False, f"missing {word!r}"
        return True, output.raw

    return guardrail


RECORDS = [
    record("short", "Revenue grew in 2025.", expected_passed=True),
    record("medium", "Revenue grew in 2025 and costs fell.", expected_passed=True),
    record("long", "Revenue grew in 2025 and costs fell sharply this year.", False),
    record("off-topic", "The weather was nice.", expected_passed=False),
]


def test_loosening_a_limit_lists_outputs_that_now_pass() -> None:
    report = compare_guardrails(RECORDS, baseline=max_words(5), candidate=max_words(8))

    assert [c.id for c in report.now_passes] == ["medium"]
    assert report.now_fails == []
    assert report.unchanged == 3
    assert report.total == 4
    assert report.has_changes
    change = report.now_passes[0]
    assert change.baseline.detail == "7 words, limit is 5"
    assert change.baseline.failed_guardrail == 0
    assert change.expected_passed is True


def test_tightening_lists_outputs_that_now_fail() -> None:
    report = compare_guardrails(RECORDS, baseline=max_words(8), candidate=max_words(5))

    assert [c.id for c in report.now_fails] == ["medium"]
    assert report.now_passes == []
    assert report.now_fails[0].candidate.detail == "7 words, limit is 5"


def test_same_setup_reports_no_changes() -> None:
    report = compare_guardrails(RECORDS, baseline=max_words(5), candidate=max_words(5))

    assert not report.has_changes
    assert report.unchanged == 4


def test_label_agreement_counts_only_labeled_outputs() -> None:
    records = [*RECORDS, record("unlabeled", "Costs fell.")]
    report = compare_guardrails(records, baseline=max_words(5), candidate=max_words(8))

    assert report.labeled == 4
    # both limits let "off-topic" through, and the baseline (limit 5) also
    # fails "medium", which is labeled as should pass
    assert report.baseline_matches_expected == 2
    assert report.candidate_matches_expected == 3


def test_guardrail_lists_run_in_order_and_report_the_first_failure() -> None:
    report = compare_guardrails(
        RECORDS,
        baseline=[max_words(8), must_mention("revenue")],
        candidate=[must_mention("revenue"), max_words(5)],
    )

    assert [c.id for c in report.now_fails] == ["medium"]
    assert report.now_fails[0].candidate.failed_guardrail == 1
    off_topic = next(r for r in RECORDS if r.id == "off-topic")
    single = compare_guardrails(
        [off_topic], baseline=max_words(8), candidate=[max_words(8), must_mention("x")]
    )
    assert single.now_fails[0].candidate.failed_guardrail == 1
    assert single.now_fails[0].candidate.detail == "missing 'x'"


def test_a_passing_guardrail_result_is_passed_to_the_next_one() -> None:
    def strip_prefix(output: TaskOutput) -> tuple[bool, Any]:
        return True, output.raw.removeprefix("DRAFT: ")

    def no_draft_marker(output: TaskOutput) -> tuple[bool, Any]:
        return (not output.raw.startswith("DRAFT:")), output.raw

    records = [record("draft", "DRAFT: Revenue grew.")]
    chained = compare_guardrails(
        records, baseline=no_draft_marker, candidate=[strip_prefix, no_draft_marker]
    )
    assert [c.id for c in chained.now_passes] == ["draft"]
    # the recorded output itself is not modified by the replay
    assert records[0].output.raw == "DRAFT: Revenue grew."


@dataclass(frozen=True)
class Answer:
    name: str
    probability: float


class RecordedDecider:
    """Returns a probability stored in the output, so no service is called."""

    def predicate(
        self, input: str, *, name: str, instructions: str
    ) -> Answer | None:
        return Answer(name=name, probability=float(input))


def decision_guardrail(threshold: float) -> DecisionGuardrail:
    return DecisionGuardrail(
        "The summary is accurate", decider=RecordedDecider(), threshold=threshold
    )


def test_decision_guardrail_thresholds_are_compared_without_llm_calls() -> None:
    records = [
        record("p60", "0.60"),
        record("p75", "0.75"),
        record("p80", "0.80"),
        record("p95", "0.95"),
    ]
    report = compare_guardrails(
        records, baseline=decision_guardrail(0.8), candidate=decision_guardrail(0.7)
    )

    assert [c.id for c in report.now_passes] == ["p75"]
    assert report.now_fails == []

    stricter = compare_guardrails(
        records, baseline=decision_guardrail(0.8), candidate=decision_guardrail(0.9)
    )
    assert [c.id for c in stricter.now_fails] == ["p80"]


def test_load_jsonl_and_json_records(tmp_path: Any) -> None:
    lines = [
        {"id": "a", "raw": "Revenue grew.", "expected_passed": True},
        {"output": {"raw": "Costs fell.", "description": "Summarize"}, "agent": "x"},
        "",
    ]
    jsonl = tmp_path / "outputs.jsonl"
    jsonl.write_text("\n".join(json.dumps(x) if x else "" for x in lines))
    loaded = load_recorded_task_outputs(jsonl)

    assert [r.id for r in loaded] == ["a", "2"]
    assert loaded[0].expected_passed is True
    assert loaded[1].output.raw == "Costs fell."
    assert loaded[1].output.description == "Summarize"
    assert loaded[1].expected_passed is None

    js = tmp_path / "outputs.json"
    js.write_text(json.dumps([{"id": 7, "raw": "Hello"}]))
    assert load_recorded_task_outputs(js)[0].id == "7"


def test_loaded_records_work_with_compare(tmp_path: Any) -> None:
    jsonl = tmp_path / "outputs.jsonl"
    jsonl.write_text(
        '{"id": "medium", "raw": "Revenue grew in 2025 and costs fell."}\n'
    )
    report = compare_guardrails(
        load_recorded_task_outputs(jsonl),
        baseline=max_words(5),
        candidate=max_words(8),
    )
    assert [c.id for c in report.now_passes] == ["medium"]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ('{"raw": "ok"}\nnot json\n', "line 2: invalid JSON"),
        ('["raw"]\n', "line 1: expected a JSON object"),
        ('{"id": "a", "raw": "x"}\n{"id": "a", "raw": "y"}\n', "duplicate id 'a'"),
        ('{"raw": "x", "expected_passed": "yes"}\n', "must be true or false"),
        ('{"output": "x"}\n', "'output' must be an object"),
        ('{"raw": 5, "description": []}\n', "invalid output"),
    ],
)
def test_load_rejects_bad_records(tmp_path: Any, content: str, message: str) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(content)
    with pytest.raises(ValueError, match=message):
        load_recorded_task_outputs(path)


def test_string_guardrails_are_rejected() -> None:
    with pytest.raises(TypeError, match="string guardrails"):
        compare_guardrails(
            RECORDS,
            baseline="The summary is short",  # type: ignore[arg-type]
            candidate=max_words(5),
        )
    with pytest.raises(TypeError, match="string guardrails"):
        compare_guardrails(
            RECORDS,
            baseline="",  # type: ignore[arg-type]
            candidate=max_words(5),
        )
    with pytest.raises(TypeError, match="candidate guardrail 1"):
        compare_guardrails(
            RECORDS,
            baseline=max_words(5),
            candidate=[max_words(5), "Be polite"],  # type: ignore[list-item]
        )


def test_duplicate_ids_passed_directly_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate recorded output id 'short'"):
        compare_guardrails(
            [RECORDS[0], RECORDS[0]], baseline=max_words(5), candidate=max_words(8)
        )


def test_guardrail_exception_names_the_record() -> None:
    def broken(output: TaskOutput) -> tuple[bool, Any]:
        raise KeyError("boom")

    with pytest.raises(RuntimeError, match="candidate guardrail 0 raised KeyError on recorded output 'short'"):
        compare_guardrails([RECORDS[0]], baseline=max_words(5), candidate=broken)


@pytest.mark.parametrize("returned", [None, (True,), "yes", (True, None)])
def test_invalid_guardrail_results_are_rejected(returned: Any) -> None:
    def bad(output: TaskOutput) -> Any:
        return returned

    with pytest.raises(ValueError, match="baseline guardrail 0"):
        compare_guardrails([RECORDS[0]], baseline=bad, candidate=max_words(5))


def test_async_guardrail_is_rejected() -> None:
    async def aguardrail(output: TaskOutput) -> tuple[bool, Any]:
        return True, output.raw

    with pytest.raises(TypeError, match="awaitable"):
        compare_guardrails([RECORDS[0]], baseline=aguardrail, candidate=max_words(5))


def test_lite_agent_outputs_are_supported(tmp_path: Any) -> None:
    jsonl = tmp_path / "agent.jsonl"
    jsonl.write_text(
        '{"id": "a", "raw": "Revenue grew in 2025 and costs fell.", "agent_role": "writer"}\n'
    )
    loaded = load_recorded_task_outputs(jsonl)
    assert isinstance(loaded[0].output, LiteAgentOutput)

    direct = RecordedTaskOutput(
        id="b", output=LiteAgentOutput(raw="Short.", agent_role="writer")
    )
    report = compare_guardrails(
        [*loaded, direct], baseline=max_words(5), candidate=max_words(8)
    )
    assert [c.id for c in report.now_passes] == ["a"]


def test_records_built_from_dicts_get_default_task_fields() -> None:
    built = RecordedTaskOutput.model_validate({"id": "x", "output": {"raw": "Hi"}})
    assert isinstance(built.output, TaskOutput)
    assert built.output.raw == "Hi"


def test_null_id_falls_back_to_position_and_empty_id_is_rejected(tmp_path: Any) -> None:
    path = tmp_path / "ids.jsonl"
    path.write_text('{"id": null, "raw": "a"}\n{"raw": "b"}\n')
    assert [r.id for r in load_recorded_task_outputs(path)] == ["1", "2"]

    path.write_text('{"id": " ", "raw": "a"}\n')
    with pytest.raises(ValueError, match="'id' must not be empty"):
        load_recorded_task_outputs(path)
    with pytest.raises(ValueError, match="ids must not be empty"):
        compare_guardrails(
            [record("", "a")], baseline=max_words(5), candidate=max_words(8)
        )


def test_uppercase_json_suffix_is_read_as_a_json_list(tmp_path: Any) -> None:
    path = tmp_path / "outputs.JSON"
    path.write_text(json.dumps([{"raw": "a"}, {"raw": "b"}]))
    assert [r.id for r in load_recorded_task_outputs(path)] == ["1", "2"]
