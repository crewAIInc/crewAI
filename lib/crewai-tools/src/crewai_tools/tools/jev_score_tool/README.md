# Jev Score Tool

## Description

`JevScoreTool` asks TypeSafe's [Jev](https://docs.typesafe.ai/introduction) model to rate
a state on one Score rubric and returns the expected score as structured data. It is
synchronous and calls the official [TypeSafe Python SDK](https://docs.typesafe.ai/sdk/python/).

## Installation

```shell
uv add 'crewai-tools[typesafe-sdk]'
```

Set `TYPESAFE_API_KEY`. The SDK also reads `TYPESAFE_BASE_URL` and `TYPESAFE_DEFAULT_MODEL`.

## Example

```python
from crewai.tools import ToolFailure
from crewai_tools import JevScoreTool

tool = JevScoreTool()  # or JevScoreTool(model="jev-latest", client=my_client)

result = tool.run(
    state="The production database is down and customers cannot log in.",
    question="How urgent is this message?",
    criteria=[
        "Can wait",
        "Needs attention this week",
        "Needs attention today",
    ],
)

if isinstance(result, ToolFailure):
    print(result.message)
else:
    print(result["score"], result["confidence"])
```

## Arguments

- `state`: text, a JSON object, or an array for Jev to evaluate.
- `question`: the non-empty question or instruction to rate the state against.
- `criteria`: non-empty descriptions of the score levels, lowest first. Each level's
  position is its score, starting at 0.

Pass them by keyword: `run(...)` validates keyword arguments and raises `ValueError`
before anything is sent.

## Result

A direct call returns this dict; an agent receives the same fields as JSON.

| Key | Value |
| :-- | :-- |
| `score` | The expected score: the probability-weighted average of the levels, exactly as reported. It may fall between levels |
| `confidence` | TypeSafe's [confidence](https://docs.typesafe.ai/confidence) in the score, exactly as reported |
| `probabilities` | The probabilities TypeSafe reports, keyed by level |
| `legend` | The description of each level, keyed by level |
| `model`, `usage` | The model that answered and its token counts |
| `request_id` | The TypeSafe request id, or `None` when the response has none |

`score` is not a pass/fail verdict: decide what score is acceptable in your own code.
A failed SDK call, a missing answer, or an empty `criteria` list returns a
[`ToolFailure`](https://docs.crewai.com/concepts/tools#reporting-tool-failures)
instead of a result, so a failed call is never mistaken for a score.
