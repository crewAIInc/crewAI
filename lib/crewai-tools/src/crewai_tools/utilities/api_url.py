import os


def api_url(env_var: str, default: str, path: str = "") -> str:
    """Return ``path`` on the base URL named by ``env_var``, or on ``default`` when it is unset or empty.

    Lets a deployment send a tool's requests to a proxy instead of the provider's own host.
    """
    return (os.getenv(env_var) or default).rstrip("/") + path
