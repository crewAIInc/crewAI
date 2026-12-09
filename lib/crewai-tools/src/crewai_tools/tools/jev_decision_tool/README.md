# Jev Decision Tool

## Description

`JevDecisionTool` asks TypeSafe's [Jev](https://docs.typesafe.ai/introduction) model one
Choice question about a state and returns the selected label as structured data. It is
synchronous and calls the official [TypeSafe Python SDK](https://docs.typesafe.ai/sdk/python/).

## Installation

```shell
uv add 'crewai-tools[typesafe-sdk]'
```

Set `TYPESAFE_API_KEY`. The SDK also reads `TYPESAFE_BASE_URL` and `TYPESAFE_DEFAULT_MODEL`.

## Example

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

## Arguments

- `state`: text, a JSON object, or an array for Jev to evaluate.
- `question`: the non-empty question or instruction to answer about the state.
- `choices`: labels mapped to a description of when each applies, or `None`.

Pass them by keyword: `run(...)` validates keyword arguments and raises `ValueError`
before anything is sent.

## Result

A direct call returns this dict; an agent receives the same fields as JSON.

| Key | Value |
| :-- | :-- |
| `choice` | The selected label, always one of the supplied `choices` |
| `confidence` | TypeSafe's [confidence](https://docs.typesafe.ai/confidence) in the selection, exactly as reported |
| `probabilities` | The probabilities TypeSafe reports, keyed by label |
| `model`, `usage` | The model that answered and its token counts |
| `request_id` | The TypeSafe request id, or `None` when the response has none |

A failed SDK call, a missing answer, an empty `choices` mapping, or a label outside
`choices` returns a
[`ToolFailure`](https://docs.crewai.com/concepts/tools#reporting-tool-failures)
instead of a result, so a failed call is never mistaken for a decision.

## Routing a Flow on the result

`select_route` maps a result's `choice` and `confidence` onto a Flow route label. It
returns `choice` when that label is one of `allowed_routes` and its `confidence` is at
least `min_confidence`, and `fallback` otherwise. A `ToolFailure` has no `choice`, so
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
