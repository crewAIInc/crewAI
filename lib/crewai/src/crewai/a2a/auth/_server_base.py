"""Base class and result type of the server-side authentication schemes.

Apart from ``server_schemes`` so that ``crewai.a2a.config``, which every
``import crewai`` loads, does not load PyJWT and cryptography with it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict


@dataclass
class AuthenticatedUser:
    """Result of successful authentication.

    Attributes:
        token: The original token that was validated.
        scheme: Name of the authentication scheme used.
        claims: JWT claims from OIDC or OAuth2 authentication.
    """

    token: str
    scheme: str
    claims: dict[str, Any] | None = None


class ServerAuthScheme(ABC, BaseModel):
    """Base class for server-side authentication schemes.

    Each scheme validates incoming requests and returns an AuthenticatedUser
    on success, or raises HTTPException on failure.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    @abstractmethod
    async def authenticate(self, token: str) -> AuthenticatedUser:
        """Authenticate the provided token.

        Args:
            token: The bearer token to authenticate.

        Returns:
            AuthenticatedUser on successful authentication.

        Raises:
            HTTPException: If authentication fails.
        """
        ...
