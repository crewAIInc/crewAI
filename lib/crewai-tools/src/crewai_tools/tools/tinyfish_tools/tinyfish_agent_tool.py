import json
from typing import Any, Literal

from crewai.tools import BaseTool, EnvVar
from pydantic import BaseModel, Field
import requests

from crewai_tools.tools.tinyfish_tools._client import (
    MISSING_KEY,
    api_key_env_var,
    error_text,
    headers,
    resolve_api_key,
)


class TinyFishAgentInput(BaseModel):
    url: str = Field(..., description="The website the agent starts on")
    goal: str = Field(
        ...,
        description=(
            "What to do on the site, in plain language. Name the exact fields to "
            "return, e.g. 'Find the 5 cheapest flights to Lisbon on June 3 and return "
            "airline, times and price for each.'"
        ),
    )
    output_schema: dict[str, Any] | None = Field(
        default=None,
        description="Optional JSON Schema object the result must follow",
    )


class TinyFishAgentTool(BaseTool):
    name: str = "TinyFish Agent"
    description: str = (
        "Give TinyFish a goal and a URL. A web agent runs a real browser to click, "
        "fill forms and work through multi-step flows on that site, then returns a "
        "structured result. Use it for tasks plain search or page reading cannot do: "
        "forms, filters, pagination, data behind interaction. Runs can take minutes."
    )
    args_schema: type[BaseModel] = TinyFishAgentInput
    api_key: str | None = None
    run_url: str = "https://agent.tinyfish.ai/v1/automation/run"
    timeout: int = 900
    browser_profile: Literal["lite", "stealth"] | None = Field(
        default=None, description="'stealth' for sites with bot protection"
    )
    proxy_country_code: str | None = Field(
        default=None,
        description="Route the run through a proxy in this country, e.g. 'US'",
    )
    use_profile: bool = Field(
        default=False,
        description="Run with your saved Browser Context Profile (signed-in sites)",
    )
    profile_id: str | None = Field(
        default=None, description="A specific profile to use; implies use_profile"
    )
    max_steps: int | None = Field(
        default=None, ge=1, le=500, description="Stop after this many agent steps"
    )
    env_vars: list[EnvVar] = Field(default_factory=api_key_env_var)
    package_dependencies: list[str] = Field(default_factory=lambda: ["requests"])

    def _run(
        self,
        url: str,
        goal: str,
        output_schema: dict[str, Any] | None = None,
        **_: Any,
    ) -> str:
        api_key = resolve_api_key(self.api_key)
        if not api_key:
            return MISSING_KEY

        payload: dict[str, Any] = {
            "url": url,
            "goal": goal,
            "api_integration": "crewai",
        }
        if output_schema:
            payload["output_schema"] = output_schema
        if self.browser_profile:
            payload["browser_profile"] = self.browser_profile
        if self.proxy_country_code:
            payload["proxy_config"] = {
                "enabled": True,
                "country_code": self.proxy_country_code.upper(),
            }
        if self.use_profile or self.profile_id:
            payload["use_profile"] = True
            if self.profile_id:
                payload["profile_id"] = self.profile_id
        if self.max_steps:
            payload["agent_config"] = {"max_steps": self.max_steps}

        try:
            resp = requests.post(
                self.run_url,
                json=payload,
                headers=headers(api_key),
                timeout=self.timeout,
            )
        except requests.Timeout:
            return f"TinyFish Agent did not finish within {self.timeout} seconds."
        except requests.RequestException as exc:
            return f"TinyFish Agent request failed: {exc}"
        if resp.status_code >= 300:
            return error_text("Agent", resp)

        data = resp.json()
        return json.dumps(
            {
                key: data.get(key)
                for key in ("run_id", "status", "result", "error", "num_of_steps")
            },
            ensure_ascii=False,
            default=str,
        )
