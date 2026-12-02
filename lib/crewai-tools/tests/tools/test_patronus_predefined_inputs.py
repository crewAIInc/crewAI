import json
from unittest.mock import Mock, patch

from crewai_tools.tools.patronus_eval_tool.patronus_predefined_criteria_eval_tool import (
    PatronusPredefinedCriteriaEvalTool,
)
import pytest


@pytest.mark.parametrize("gold_answer", [None, "print(1)"])
def test_predefined_evaluation_accepts_text_with_optional_gold_answer(gold_answer):
    evaluators = [{"evaluator": "judge", "criteria": "contains-code"}]
    tool = PatronusPredefinedCriteriaEvalTool(evaluators=evaluators)
    inputs = {
        "evaluated_model_input": "Write Python",
        "evaluated_model_output": "print(1)",
        "evaluated_model_retrieved_context": "Python",
    }
    if gold_answer is not None:
        inputs["evaluated_model_gold_answer"] = gold_answer
    response = Mock(status_code=200)
    response.json.return_value = {"ok": True}

    with patch("requests.post", return_value=response) as post:
        assert tool.run(**inputs) == {"ok": True}

    post.assert_called_once()
    payload = json.loads(post.call_args.kwargs["data"])
    assert payload == {
        **inputs,
        "evaluated_model_gold_answer": gold_answer,
        "evaluators": evaluators,
    }


def test_predefined_evaluation_keeps_legacy_description_wrappers():
    evaluators = [{"evaluator": "judge", "criteria": "contains-code"}]
    tool = PatronusPredefinedCriteriaEvalTool(evaluators=evaluators)
    values = {
        "evaluated_model_input": "Write Python",
        "evaluated_model_output": "print(1)",
        "evaluated_model_retrieved_context": "Python",
        "evaluated_model_gold_answer": "print(1)",
    }
    response = Mock(status_code=200)
    response.json.return_value = {"ok": True}

    with patch("requests.post", return_value=response) as post:
        assert tool.run(
            **{key: {"description": value} for key, value in values.items()},
            evaluators=[{"evaluator": "ignored", "criteria": "ignored"}],
        ) == {"ok": True}

    assert json.loads(post.call_args.kwargs["data"]) == {
        **values,
        "evaluators": evaluators,
    }
