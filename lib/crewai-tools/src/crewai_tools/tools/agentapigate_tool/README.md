# AgentAPIGate Tools

## Description

`AgentAPIGateSearchTool` and `AgentAPIGateExtractTool` connect CrewAI agents to [AgentAPIGate](https://agentapigate.ai), providing real-time Google Web SERP search and clean URL/PDF-to-Markdown extraction across 300+ real-time web data APIs under a single prepaid USD balance (`$0.00` charged on empty results or upstream 4xx/5xx errors).

## Environment Variables

- `AGENTAPIGATE_API_KEY`: API key (`aag_live_...`) from [agentapigate.ai](https://agentapigate.ai).

## Example

```python
from crewai_tools import AgentAPIGateExtractTool, AgentAPIGateSearchTool

search_tool = AgentAPIGateSearchTool()
extract_tool = AgentAPIGateExtractTool()
```
