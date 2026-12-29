# Jev Decision Tool

## Description

`JevDecisionTool` asks TypeSafe's [Jev](https://docs.typesafe.ai/introduction) model one
question about a state and returns the answer as structured data. It uses the official
[TypeSafe Python SDK](https://docs.typesafe.ai/sdk/python/) for both synchronous
and asynchronous execution.

It asks one of two question types:

- **Choice** (pass `choices`): picks one label from a set with no order, such as which
  team should handle a ticket.
- **Score** (pass `levels`): rates the state on levels with an order, such as severity
  or quality, and returns the expected score.

## Installation

```shell
uv add 'crewai-tools[typesafe-sdk]'
```

Set `TYPESAFE_API_KEY`. The SDK also reads `TYPESAFE_BASE_URL` and `TYPESAFE_DEFAULT_MODEL`.

## Choice example

```python
from crewai.tools import ToolFailure
from crewai_tools import JevDecisionTool

tool = JevDecisionTool()  # or JevDecisionTool(model="jev-latest", client=my_client)

result = tool.run(
    state="I was charged twice and want a refund.",
    question="Which team should handle this request?",
    choices={
        "billing": "Payments, invoices and refunds",
        "technical": "Product bugs and integration problems",
        "support": None,  # no description: the label speaks for itself
    },
)

if isinstance(result, ToolFailure):
    print(result.message)
else:
    print(result["choice"], result["confidence"])
```

## Score example

Use Score when the options are graded, so "how much" matters and not only "which
one". Rate how severe an incident is, from lowest to highest:

```python
result = tool.run(
    state="Checkout fails for some customers in the EU since the last deploy.",
    question="How severe is this incident?",
    levels=[
        "Cosmetic: nobody is blocked",
        "Degraded: a workaround exists",
        "Partial outage: some customers are blocked",
        "Full outage: every customer is blocked",
    ],
)

if not isinstance(result, ToolFailure) and result["score"] >= 1.5:
    print("Escalate:", result["score"])  # your threshold, not the tool's
```

A score of `2.1` here means "partial outage, leaning towards full". Choice can only
return one of the labels, so it cannot say how close the answer sits to the next
level, and you cannot rank incidents by it or pick your own escalation threshold.

## Arguments

- `state`: text, a JSON object, or an array for Jev to evaluate.
- `question`: the non-empty question or instruction to answer about the state.
- `choices`: for a Choice question, labels mapped to a description of when each
  applies, or `None`.
- `levels`: for a Score question, non-empty descriptions of the levels, lowest first.
  Each level's position is its score, starting at 0.

Pass exactly one of `choices` and `levels` by keyword. Both `run(...)` and
`await tool.arun(...)` validate the arguments before sending a request.

For async calls, pass `async_client=` to `JevDecisionTool` to reuse an
`AsyncTypeSafeClient` that you manage. Otherwise, the tool creates and closes
a client for each async call, including when the request fails or is cancelled.

## Result

A direct call returns the fields for the question type asked. An agent receives JSON
with every field, and the other question type's fields are `null`.

| Key | Value |
| :-- | :-- |
| `choice` | Choice: the selected label, always one of the supplied `choices` |
| `score` | Score: the probability-weighted average of the levels, exactly as reported. It may fall between levels and is not a pass/fail verdict |
| `legend` | Score: the description of each level, keyed by level |
| `confidence` | TypeSafe's [confidence](https://docs.typesafe.ai/confidence) in the answer, exactly as reported |
| `probabilities` | The probabilities TypeSafe reports, keyed by label (Choice) or level (Score) |
| `model`, `usage` | The model that answered and its token counts |
| `request_id` | The TypeSafe request id, or `None` when the response has none |

A failed SDK call, a missing answer, an empty `choices` mapping or `levels` list, a
label outside `choices`, or probabilities for levels other than the supplied ones
returns a
[`ToolFailure`](https://docs.crewai.com/concepts/tools#reporting-tool-failures)
instead of a result, so a failed call is never mistaken for an answer.

## Routing a Flow on the result

`select_route` maps a Choice result's `choice` and `confidence` onto a Flow route
label. It returns `choice` when that label is one of `allowed_routes` and its
`confidence` is at least `min_confidence`, and `fallback` otherwise. A `ToolFailure` has no `choice`, so
check for it first.

```python
from typing import Any

from crewai.flow import Flow, router, start
from crewai.tools import ToolFailure
from crewai_tools import JevDecisionTool
from crewai_tools.tools.jev_decision_tool.route_selector import select_route


class TicketFlow(Flow):
    @start()
    def classify(self) -> dict[str, Any] | ToolFailure:
        return JevDecisionTool().run(
            state=self.state["ticket"],
            question="Which team should handle this request?",
            choices={"refund": "Payments and refunds", "tech_support": "Product bugs"},
        )

    @router(classify)
    def route(self, decision: dict[str, Any] | ToolFailure) -> str:
        if isinstance(decision, ToolFailure):
            return "triage"
        return select_route(
            decision.get("choice"),
            decision.get("confidence"),
            allowed_routes=("refund", "tech_support", "triage"),
            fallback="triage",
            min_confidence=0.8,
        )

    # Add a @listen("refund"), @listen("tech_support") and @listen("triage") step.
```

A missing or out-of-range confidence falls back; a `fallback` outside
`allowed_routes`, or a `min_confidence` outside `[0, 1]`, raises `ValueError`.
