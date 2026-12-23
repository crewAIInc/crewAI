"""A2A authentication schemas."""

from typing import TYPE_CHECKING, Any

from crewai.a2a.auth._server_base import ServerAuthScheme
from crewai.a2a.auth.client_schemes import (
    APIKeyAuth,
    AuthScheme,
    BearerTokenAuth,
    ClientAuthScheme,
    HTTPBasicAuth,
    HTTPDigestAuth,
    OAuth2AuthorizationCode,
    OAuth2ClientCredentials,
    TLSConfig,
)


if TYPE_CHECKING:
    from crewai.a2a.auth.server_schemes import (
        AuthenticatedUser,
        EnterpriseTokenAuth,
        OIDCAuth,
        SimpleTokenAuth,
    )


__all__ = [
    "APIKeyAuth",
    "AuthScheme",
    "AuthenticatedUser",
    "BearerTokenAuth",
    "ClientAuthScheme",
    "EnterpriseTokenAuth",
    "HTTPBasicAuth",
    "HTTPDigestAuth",
    "OAuth2AuthorizationCode",
    "OAuth2ClientCredentials",
    "OIDCAuth",
    "ServerAuthScheme",
    "SimpleTokenAuth",
    "TLSConfig",
]


def __getattr__(name: str) -> Any:
    """Load the server schemes, and PyJWT with them, on first use."""
    if name not in {
        "AuthenticatedUser",
        "EnterpriseTokenAuth",
        "OIDCAuth",
        "SimpleTokenAuth",
    }:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from crewai.a2a.auth import server_schemes

    return getattr(server_schemes, name)
