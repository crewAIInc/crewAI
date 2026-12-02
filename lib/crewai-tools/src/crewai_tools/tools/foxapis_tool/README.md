# FoxAPIs tools

Tools over the [FoxAPIs](https://foxapis.com/docs) REST API: sourced records on people, companies, funding, layoffs and executive changes.

| Tool | What it returns |
| --- | --- |
| `FoxAPIsEnrichPersonTool` | Sourced identity and contact fields for a named person |
| `FoxAPIsFindEmailTool` | Best work email at a company website, with verification status (charged only when found) |
| `FoxAPIsFormDTool` | SEC Form D private-placement raises |
| `FoxAPIsLayoffsTool` | US WARN-notice layoff records |
| `FoxAPIsExecutiveChangesTool` | Executive appointments and departures from Form 8-K Item 5.02 |

## Setup

Set `FOXAPIS_API_KEY`, or pass `api_key=` to a tool. A key with free starting credits: https://foxapis.com/trial. Each call spends credits; prices are at https://foxapis.com/pricing.

## Example

```python
from crewai_tools import FoxAPIsFormDTool, FoxAPIsLayoffsTool

tools = [FoxAPIsFormDTool(), FoxAPIsLayoffsTool()]
```
