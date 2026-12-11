import os
from typing import Any

from crewai.tools import EnvVar


API_KEY_ENV = "TINYFISH_API_KEY"
MISSING_KEY = (
    f"Error: {API_KEY_ENV} is not set. Create a key at "
    "https://agent.tinyfish.ai/api-keys and set it in the environment or pass api_key."
)


def api_key_env_var() -> list[EnvVar]:
    return [
        EnvVar(
            name=API_KEY_ENV,
            description="API key for TinyFish (https://agent.tinyfish.ai/api-keys)",
            required=True,
        ),
    ]


def resolve_api_key(api_key: str | None) -> str | None:
    return api_key or os.environ.get(API_KEY_ENV)


def headers(api_key: str) -> dict[str, str]:
    return {"X-API-Key": api_key, "Content-Type": "application/json"}


def error_text(service: str, response: Any) -> str:
    return f"TinyFish {service} error: {response.status_code} {response.text[:300]}"
