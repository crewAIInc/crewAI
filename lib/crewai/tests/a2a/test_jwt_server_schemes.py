"""OIDC and OAuth2 server schemes check real signed tokens."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace, UnionType
from typing import Any

from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import HTTPException
import jwt
import pytest

from crewai.a2a import auth as a2a_auth
from crewai.a2a.auth import server_schemes
from crewai.a2a.auth.server_schemes import OAuth2ServerAuth, OIDCAuth
from crewai.a2a.config import A2AServerConfig


ISSUER = "https://issuer.example"
AUDIENCE = "crewai"
SERVER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture(autouse=True)
def jwks_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "jwt.PyJWKClient.get_signing_key_from_jwt",
        lambda _self, _token: SimpleNamespace(key=SERVER_KEY.public_key()),
    )


@pytest.fixture(params=["oidc", "oauth2"])
def scheme(request: pytest.FixtureRequest) -> OIDCAuth | OAuth2ServerAuth:
    if request.param == "oidc":
        return OIDCAuth(issuer=ISSUER, audience=AUDIENCE)
    return OAuth2ServerAuth(
        token_url=f"{ISSUER}/token",
        authorization_url=f"{ISSUER}/authorize",
        jwks_url=f"{ISSUER}/jwks.json",
        issuer=ISSUER,
        audience=AUDIENCE,
    )


def _token(key: rsa.RSAPrivateKey = SERVER_KEY, **overrides: Any) -> str:
    now = datetime.now(timezone.utc)
    claims = {
        "sub": "user-1",
        "iss": ISSUER,
        "aud": AUDIENCE,
        "iat": now,
        "exp": now + timedelta(minutes=5),
        **overrides,
    }
    return jwt.encode(claims, key, algorithm="RS256")


@pytest.mark.asyncio
async def test_a_valid_token_is_accepted(scheme: OIDCAuth | OAuth2ServerAuth) -> None:
    token = _token()

    user = await scheme.authenticate(token)

    assert user.token == token
    assert user.claims is not None
    assert user.claims["sub"] == "user-1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"exp": datetime(2020, 1, 1, tzinfo=timezone.utc)}, "expired"),
        ({"aud": "someone-else"}, "audience"),
        ({"iss": "https://evil.example"}, "issuer"),
    ],
)
async def test_a_token_with_a_bad_claim_is_refused(
    scheme: OIDCAuth | OAuth2ServerAuth, overrides: dict[str, Any], message: str
) -> None:
    with pytest.raises(HTTPException, match=f"(?i){message}") as error:
        await scheme.authenticate(_token(**overrides))

    assert error.value.status_code == 401


@pytest.mark.asyncio
async def test_a_token_signed_by_another_key_is_refused(
    scheme: OIDCAuth | OAuth2ServerAuth,
) -> None:
    with pytest.raises(HTTPException) as error:
        await scheme.authenticate(_token(OTHER_KEY))

    assert error.value.status_code == 401


@pytest.mark.parametrize("name", a2a_auth.__all__)
def test_the_package_still_offers_every_scheme(name: str) -> None:
    assert isinstance(getattr(a2a_auth, name), type | UnionType)


@pytest.mark.parametrize(
    "name", ["EnterpriseTokenAuth", "OIDCAuth", "ServerAuthScheme", "SimpleTokenAuth"]
)
def test_the_package_and_the_module_share_one_class(name: str) -> None:
    assert getattr(a2a_auth, name) is getattr(server_schemes, name)


def test_the_package_rejects_an_unknown_name() -> None:
    with pytest.raises(
        AttributeError, match="module 'crewai.a2a.auth' has no attribute 'Missing'"
    ):
        a2a_auth.Missing  # noqa: B018


def test_an_agent_server_config_accepts_a_scheme() -> None:
    scheme = OIDCAuth(issuer=ISSUER, audience=AUDIENCE)

    assert A2AServerConfig(auth=scheme).auth is scheme
