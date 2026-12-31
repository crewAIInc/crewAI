import json

from crewai.tools.saved_results import ReadSavedResult, outline_older_results


def exchange(content, name="search"):
    return [
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "c1", "type": "function", "function": {"name": name, "arguments": "{}"}}]},
        {"role": "tool", "content": content, "tool_call_id": "c1", "name": name},
    ]


def test_an_outline_lists_every_item_with_seven_columns_at_most():
    items = [{f"field{n}": f"{n}-{i}" for n in range(8)} | {"id": f"m{i}", "subject": f"Subject {i}"} for i in range(60)]
    saved = {}

    outline = outline_older_results(exchange(json.dumps({"messages": items})), saved)[1]["content"]

    lines = outline.split("\n")
    assert "this outline lists every item in it:" in outline
    assert "messages: 60 item(s)" in lines
    assert lines[lines.index("messages: 60 item(s)") + 1] == "columns: field0 | field1 | field2 | field3 | field4 | id | subject"
    assert all(f"m{i} | Subject {i}" in outline for i in range(60))
    assert json.loads(saved["c1"])["messages"] == items


def test_a_result_that_lists_nothing_is_sent_whole():
    saved = {}

    for content in ("Sent.", json.dumps({"id": "e1", "summary": "Board prep"})):
        assert outline_older_results(exchange(content), saved) == exchange(content)
    assert saved == {}


def test_a_list_that_mixes_objects_with_other_values_is_sent_whole():
    content = json.dumps({"messages": [{"id": "m1"}, "a note", {"id": "m2"}]})
    saved = {}

    assert outline_older_results(exchange(content), saved) == exchange(content)
    assert saved == {}


def test_a_result_too_deeply_nested_to_parse_is_sent_whole():
    content = '{"messages": [' + "[" * 100_000 + "]" * 100_000 + "]}"
    saved = {}

    assert outline_older_results(exchange(content), saved) == exchange(content)
    assert saved == {}


def test_an_outline_cut_at_its_limit_says_later_items_are_not_shown():
    items = [{"id": f"m{i}", "subject": f"Subject {i} " + "x" * 100} for i in range(400)]
    saved = {}

    outline = outline_older_results(exchange(json.dumps(items)), saved)[1]["content"]

    assert "this outline lists the first items in it:" in outline
    assert "items: 400 item(s)" in outline
    assert "m0 | Subject 0" in outline and "m399 | Subject 399" not in outline
    assert "outline cut here: later items are not shown, but the saved result has them" in outline
    assert ReadSavedResult(saved=saved).run(ref="c1", matching="m399").startswith("ref c1: 1 of 400 item(s)")


def test_matches_too_big_to_show_whole_come_back_one_line_each():
    items = [{"id": f"m{i}", "subject": f"Subject {i}", "body": "word " * 400} for i in range(40)]
    tool = ReadSavedResult(saved={"c1": json.dumps(items)})

    reread = tool.run(ref="c1")

    assert reread.startswith("ref c1: 40 of 40 item(s); too many to show whole, so one line each.")
    assert all(f"m{i} | Subject {i}" in reread for i in range(40))
    assert "word word" not in reread


def test_reread_items_leave_encoded_data_out_and_an_unknown_ref_names_the_saved_ones():
    blob = "QUJD" * 100
    tool = ReadSavedResult(saved={"c1": json.dumps([{"id": "m1", "attachment": blob}, {"id": "m2"}])})

    assert tool.run(ref="c1", matching="m1") == (
        "ref c1: 1 of 2 item(s) contain any of ['m1']\n"
        '{"id": "m1", "attachment": "[encoded data, 400 characters, left out]"}'
    )
    assert tool.run(ref="c9") == "No saved result has ref 'c9'. Saved refs: c1."


def test_rereading_an_item_too_deeply_nested_to_show_says_so():
    deep = "[" * 3_000 + "]" * 3_000
    tool = ReadSavedResult(saved={"c1": '[{"id": "m1", "parts": ' + deep + '}, {"id": "m2"}]'})

    assert tool.run(ref="c1", matching="m1") == (
        "The items in ref c1 are nested too deeply to show here. Call the tool that produced the result again "
        "for what you need."
    )


def test_blank_words_to_match_ask_for_real_ones():
    tool = ReadSavedResult(saved={"c1": json.dumps([{"id": "m1"}, {"id": "m2"}])})

    assert tool.run(ref="c1", matching=["", "  "]) == (
        "Give ids or words to match, or leave matching out to get every item."
    )


def test_a_result_whose_call_lacks_its_name_is_sent_whole():
    messages = exchange(json.dumps([{"id": "m1"}, {"id": "m2"}]))
    del messages[0]["tool_calls"][0]["function"]
    saved = {}

    assert outline_older_results(messages, saved) == messages
    assert saved == {}


class CountingLLM:
    def __init__(self, tokens):
        self.tokens, self.asked = tokens, 0

    def get_input_tokens_count(self, text):
        self.asked += 1
        return self.tokens


def test_an_outline_near_its_token_budget_is_cut_by_the_models_own_count():
    llm = CountingLLM(12_000)
    items = [{"id": f"m{i}", "subject": f"Subject {i} " + "x" * 90} for i in range(150)]

    outline = outline_older_results(exchange(json.dumps(items)), {}, llm)[1]["content"]
    outline_older_results(exchange(json.dumps([{"id": "a"}, {"id": "b"}])), {}, llm)

    assert llm.asked == 1  # the short outline was not counted
    assert "this outline lists the first items in it:" in outline
    assert "m0 | Subject 0" in outline and "m149 | Subject 149" not in outline
    assert "outline cut here: later items are not shown, but the saved result has them" in outline


def test_reread_matches_literal_ids_from_the_outline() -> None:
    items = [{"id": r"docs\draft"}, {"id": 'note"7'}, {"id": "other"}]
    saved: dict[str, str] = {}
    outline = outline_older_results(exchange(json.dumps(items)), saved)[1]["content"]
    assert all(item["id"] in outline for item in items)

    result = ReadSavedResult(saved=saved).run(
        ref="c1", matching=[r"DOCS\draft", 'note"7']
    )

    assert [json.loads(line) for line in result.splitlines()[1:]] == items[:2]


def test_reread_does_not_match_a_json_escape_as_literal_text() -> None:
    items = [{"id": "first\nsecond"}, {"id": r"first\nsecond"}]
    tool = ReadSavedResult(saved={"c1": json.dumps(items)})

    result = tool.run(ref="c1", matching=r"first\nsecond")

    assert [json.loads(line) for line in result.splitlines()[1:]] == items[1:]
