# Autotouch AI Tools

Read-only CrewAI tools for querying B2B leads and target companies in [Autotouch AI](https://www.autotouch.ai) via the official [Autotouch REST API](https://www.autotouch.ai/docs/api/quickstart) (`https://app.autotouch.ai/api`).

| Tool | Endpoint | Required Scope | Description |
| --- | --- | --- | --- |
| `AutotouchLeadQueryTool` | `POST /leads/query`, `GET /leads/{lead_id}` | `leads:read` | Search, paginate, or fetch leads by ID |
| `AutotouchCompanyQueryTool` | `POST /companies/query`, `GET /companies/{company_id}` | `companies:read` | Search, filter, paginate, or fetch companies by ID |

## Configuration

Set `AUTOTOUCH_API_KEY` to a scoped Developer API Key created in Autotouch (**Settings -> Developer API Keys**):

```bash
export AUTOTOUCH_API_KEY="your-autotouch-developer-api-key"
```

## Usage

```python
from crewai import Agent
from crewai_tools import AutotouchCompanyQueryTool, AutotouchLeadQueryTool

researcher = Agent(
    role="B2B Account Researcher",
    goal="Look up target accounts and contacts in Autotouch before outreach",
    backstory="You query structured CRM records to ground account briefs.",
    tools=[
        AutotouchCompanyQueryTool(),
        AutotouchLeadQueryTool(),
    ],
)
```
