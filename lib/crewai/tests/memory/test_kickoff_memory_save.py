"""What an agent's kickoff gives its memory to learn from."""

import asyncio
from itertools import count
import json

from crewai import Agent, BaseLLM
from crewai.flow.conversational import _WITHHELD_RESULT
from crewai.memory.types import MemoryMatch, MemoryRecord
from crewai.tools import BaseTool


class ScriptedLLM(BaseLLM):
    """Answers with the scripted tool calls or text, one per model call."""

    def __init__(self, *responses):
        super().__init__(model="scripted")
        self.responses = list(responses)
        self.received = []

    def supports_function_calling(self):
        return True

    def get_context_window_size(self):
        # Large enough that a long tool result stays in the conversation
        # instead of being saved as an artifact.
        return 200_000

    def call(self, messages, tools=None, **kwargs):
        self.received.append(messages)
        return self.responses.pop(0)

    async def acall(self, messages, **kwargs):
        return self.call(messages, **kwargs)


class RecordingMemory:
    """Records what it is asked to learn from and recalls what it is given."""

    read_only = False
    root_scope = None

    def __init__(self, recalled=()):
        self.learned_from = []
        self.recalled = list(recalled)

    def drain_writes(self):
        pass

    def recall(self, *_args, **_kwargs):
        return self.recalled

    def extract_memories(self, content):
        self.learned_from.append(content)
        return []

    def remember_many(self, *_args, **_kwargs):
        pass


class LookupOrder(BaseTool):
    name: str = "lookup_order"
    description: str = "Look up an order."
    answer: str = '{"fee": 25}'

    def _run(self, order_id: str) -> str:
        return self.answer


_call_ids = count()


def call(name, **arguments):
    return [
        {
            "id": f"call_{next(_call_ids)}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }
    ]


def support_agent(llm, memory, tools=()):
    agent = Agent(
        role="Support", goal="Help", backstory="You help.", llm=llm, tools=list(tools)
    )
    agent.memory = memory
    return agent


def test_a_kickoff_without_tools_learns_from_its_request_and_answer():
    memory = RecordingMemory()
    support_agent(ScriptedLLM("Hello."), memory).kickoff("Hi there")

    assert memory.learned_from == ["Input: Hi there\nAgent: Support\nResult: Hello."]


def test_a_kickoff_learns_from_its_tool_calls_and_their_results():
    memory = RecordingMemory()
    llm = ScriptedLLM(call("lookup_order", order_id="A1"), "Refunded, less a $25 fee.")
    support_agent(llm, memory, [LookupOrder()]).kickoff("Refund order A1")

    assert memory.learned_from == [
        "Input: Refund order A1\n"
        "Agent: Support\n"
        "Tool calls:\n"
        'lookup_order({"order_id": "A1"}) -> {"fee": 25}\n'
        "Result: Refunded, less a $25 fee."
    ]


def test_an_async_kickoff_learns_from_its_tool_calls_too():
    memory = RecordingMemory()
    llm = ScriptedLLM(call("lookup_order", order_id="A1"), "Refunded.")
    agent = support_agent(llm, memory, [LookupOrder()])

    asyncio.run(agent.kickoff_async("Refund order A1"))

    assert 'lookup_order({"order_id": "A1"}) -> {"fee": 25}' in memory.learned_from[0]


def test_a_kickoff_learns_only_from_the_turn_it_handled():
    memory = RecordingMemory()
    earlier = call("lookup_order", order_id="OLD")
    conversation = [
        {"role": "user", "content": "I'm Ana, refund order OLD"},
        {"role": "assistant", "content": None, "tool_calls": earlier},
        {
            "role": "tool",
            "tool_call_id": earlier[0]["id"],
            "name": "lookup_order",
            "content": "OLD-RESULT",
        },
        {"role": "assistant", "content": "Done, Ana."},
        {"role": "user", "content": "Thanks, and order A1?"},
    ]
    llm = ScriptedLLM("A1 is on its way.")
    support_agent(llm, memory, [LookupOrder()]).kickoff(conversation)

    assert memory.learned_from == [
        "Input: Thanks, and order A1?\nAgent: Support\nResult: A1 is on its way."
    ]


def test_a_withheld_tool_result_is_not_learned_from():
    memory = RecordingMemory()
    secret_tool = LookupOrder(answer="SECRET-TOKEN-123", keep_across_turns=False)
    llm = ScriptedLLM(call("lookup_order", order_id="A1"), "Checked.")
    support_agent(llm, memory, [secret_tool]).kickoff("Check order A1")

    assert "SECRET-TOKEN-123" not in memory.learned_from[0]
    assert f'lookup_order({{"order_id": "A1"}}) -> {_WITHHELD_RESULT}' in (
        memory.learned_from[0]
    )


def test_a_long_tool_result_is_cut_keeping_both_ends():
    memory = RecordingMemory()
    long_answer = "START" + "a" * 3000 + "MIDDLE" + "b" * 3000 + "END"
    llm = ScriptedLLM(call("lookup_order", order_id="A1"), "Checked.")
    support_agent(llm, memory, [LookupOrder(answer=long_answer)]).kickoff("Check A1")

    learned = memory.learned_from[0]
    assert 'lookup_order({"order_id": "A1"}) -> START' in learned
    assert "END\nResult: Checked." in learned
    assert "MIDDLE" not in learned
    assert " [...] " in learned


def test_each_tool_result_is_paired_with_its_own_call():
    memory = RecordingMemory()
    both = call("lookup_order", order_id="A1") + call("lookup_order", order_id="B2")

    class ByOrder(LookupOrder):
        def _run(self, order_id: str) -> str:
            return f"status of {order_id}"

    llm = ScriptedLLM(both, "Both checked.")
    support_agent(llm, memory, [ByOrder()]).kickoff("Check A1 and B2")

    assert (
        'lookup_order({"order_id": "A1"}) -> status of A1\n'
        'lookup_order({"order_id": "B2"}) -> status of B2\n'
    ) in memory.learned_from[0]


def test_recalled_memories_are_not_learned_from_again():
    recalled = MemoryMatch(
        record=MemoryRecord(content="When a refund is late, apologize first."),
        score=0.9,
    )
    memory = RecordingMemory(recalled=[recalled])
    llm = ScriptedLLM("Sorry, refunding now.")
    support_agent(llm, memory).kickoff("My refund is late")

    prompt = "\n".join(str(m.get("content")) for m in llm.received[0])
    assert "When a refund is late, apologize first." in prompt
    assert memory.learned_from == [
        "Input: My refund is late\nAgent: Support\nResult: Sorry, refunding now."
    ]
