from crewai.experimental.evaluation.json_parser import extract_json_from_llm_response


def test_extracts_bare_json_object_surrounded_by_prose() -> None:
    response = 'Here is the evaluation result:\n{"score": 8, "passed": true}\n\nThanks!'
    assert extract_json_from_llm_response(response) == {"score": 8, "passed": True}


def test_extracts_nested_bare_json_object_surrounded_by_prose() -> None:
    response = 'Result: {"outer": {"inner": 3}} done.'
    assert extract_json_from_llm_response(response) == {"outer": {"inner": 3}}


def test_still_extracts_json_from_markdown_code_block() -> None:
    response = 'Sure:\n```json\n{"score": 9}\n```\n'
    assert extract_json_from_llm_response(response) == {"score": 9}
