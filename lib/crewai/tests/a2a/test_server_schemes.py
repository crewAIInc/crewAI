"""Tests for A2A server authentication schemes."""

from __future__ import annotations

import hmac
import logging
import time
from typing import Any

from crewai.a2a.auth import server_schemes
from crewai.a2a.auth.server_schemes import (
    APIKeyServerAuth,
    HTTPException,
    OAuth2ServerAuth,
    SimpleTokenAuth,
)
from cryptography.hazmat.primitives.asymmetric import rsa
import httpx
import jwt
from pydantic import SecretStr, ValidationError
import pytest


AUDIENCE = "api://my-agent"
ISSUER = "https://auth.example.com"


@pytest.mark.parametrize("empty_token", ["", SecretStr("")])
def test_simple_token_auth_rejects_empty_explicit_token(
    empty_token: str | SecretStr,
) -> None:
    with pytest.raises(ValidationError, match="token must not be empty"):
        SimpleTokenAuth(token=empty_token)


@pytest.mark.asyncio
async def test_simple_token_auth_rejects_empty_env_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AUTH_TOKEN", "")
    auth = SimpleTokenAuth()

    with pytest.raises(HTTPException) as exc_info:
        await auth.authenticate("")

    assert exc_info.value.status_code == 401
    assert exc_info.value.detail == "Authentication not configured"


@pytest.mark.asyncio
async def test_simple_token_auth_accepts_non_empty_env_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AUTH_TOKEN", "env-secret")
    auth = SimpleTokenAuth()

    user = await auth.authenticate("env-secret")
    assert user.scheme == "simple_token"
    assert user.token == "env-secret"

    with pytest.raises(HTTPException) as exc_info:
        await auth.authenticate("")
    assert exc_info.value.status_code == 401


@pytest.mark.asyncio
async def test_simple_token_auth_rejects_unset_env_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AUTH_TOKEN", raising=False)
    auth = SimpleTokenAuth()

    with pytest.raises(HTTPException) as exc_info:
        await auth.authenticate("anything")

    assert exc_info.value.status_code == 401
    assert exc_info.value.detail == "Authentication not configured"


@pytest.mark.asyncio
async def test_simple_token_auth_uses_constant_time_comparison(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[bytes, bytes]] = []
    real_compare_digest = hmac.compare_digest

    def spy_compare_digest(a: bytes, b: bytes) -> bool:
        calls.append((a, b))
        return real_compare_digest(a, b)

    monkeypatch.setattr(hmac, "compare_digest", spy_compare_digest)
    auth = SimpleTokenAuth(token="s3cr3t-token")

    user = await auth.authenticate("s3cr3t-token")
    assert user.scheme == "simple_token"
    assert user.token == "s3cr3t-token"

    with pytest.raises(HTTPException) as exc_info:
        await auth.authenticate("wrong-token")
    assert exc_info.value.status_code == 401

    with pytest.raises(HTTPException) as non_ascii_exc:
        await auth.authenticate("s3cr3t-tökén")
    assert non_ascii_exc.value.status_code == 401

    assert len(calls) == 3


@pytest.mark.parametrize("empty_key", ["", SecretStr("")])
def test_api_key_server_auth_rejects_empty_api_key(
    empty_key: str | SecretStr,
) -> None:
    with pytest.raises(ValidationError, match="api_key must not be empty"):
        APIKeyServerAuth(api_key=empty_key)


@pytest.mark.asyncio
async def test_api_key_server_auth_rejects_empty_bypass_via_model_construct() -> None:
    auth = APIKeyServerAuth.model_construct(api_key=SecretStr(""))

    with pytest.raises(HTTPException) as exc_info:
        await auth.authenticate("")

    assert exc_info.value.status_code == 401


@pytest.mark.asyncio
async def test_api_key_server_auth_uses_constant_time_comparison(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[bytes, bytes]] = []
    real_compare_digest = hmac.compare_digest

    def spy_compare_digest(a: bytes, b: bytes) -> bool:
        calls.append((a, b))
        return real_compare_digest(a, b)

    monkeypatch.setattr(hmac, "compare_digest", spy_compare_digest)
    auth = APIKeyServerAuth(api_key="api-key-123")

    user = await auth.authenticate("api-key-123")
    assert user.scheme == "api_key"
    assert user.token == "api-key-123"

    with pytest.raises(HTTPException) as exc_info:
        await auth.authenticate("bad-key")
    assert exc_info.value.status_code == 401

    with pytest.raises(HTTPException) as non_ascii_exc:
        await auth.authenticate("api-kèy-123")
    assert non_ascii_exc.value.status_code == 401

    assert len(calls) == 3


def _introspection_auth(
    monkeypatch: pytest.MonkeyPatch, response: dict[str, Any], **settings: str
) -> OAuth2ServerAuth:
    """An OAuth2ServerAuth whose introspection endpoint answers with ``response``."""
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=response))
    client = httpx.AsyncClient
    monkeypatch.setattr(
        server_schemes.httpx, "AsyncClient", lambda: client(transport=transport)
    )
    return OAuth2ServerAuth(
        token_url=f"{ISSUER}/token",
        introspection_url=f"{ISSUER}/introspect",
        introspection_client_id="client",
        introspection_client_secret="secret",
        **settings,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("claims", "detail"),
    [
        ({"aud": "api://other", "iss": ISSUER}, "Invalid token audience"),
        ({"aud": ["api://other"], "iss": ISSUER}, "Invalid token audience"),
        ({"aud": f"{AUDIENCE}-staging", "iss": ISSUER}, "Invalid token audience"),
        ({"aud": {AUDIENCE: 1}, "iss": ISSUER}, "Invalid token audience"),
        ({"iss": ISSUER}, "Invalid token audience"),
        ({"aud": AUDIENCE, "iss": "https://other.example.com"}, "Invalid token issuer"),
        ({"aud": AUDIENCE}, "Invalid token issuer"),
        ({"active": False, "aud": AUDIENCE, "iss": ISSUER}, "Token is not active"),
    ],
)
async def test_oauth2_introspection_rejects_a_token_not_meant_for_this_server(
    monkeypatch: pytest.MonkeyPatch, claims: dict[str, Any], detail: str
) -> None:
    auth = _introspection_auth(
        monkeypatch, {"active": True, **claims}, audience=AUDIENCE, issuer=ISSUER
    )

    with pytest.raises(HTTPException) as exc_info:
        await auth.authenticate("opaque")

    assert exc_info.value.status_code == 401
    assert exc_info.value.detail == detail


@pytest.mark.asyncio
@pytest.mark.parametrize("aud", [AUDIENCE, ["api://other", AUDIENCE]])
async def test_oauth2_introspection_accepts_a_token_meant_for_this_server(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    aud: str | list[str],
) -> None:
    response = {"active": True, "aud": aud, "iss": ISSUER, "sub": "caller"}
    with caplog.at_level(logging.WARNING, logger=server_schemes.__name__):
        auth = _introspection_auth(
            monkeypatch, response, audience=AUDIENCE, issuer=ISSUER
        )

    assert not caplog.records
    user = await auth.authenticate("opaque")

    assert user.scheme == "oauth2"
    assert user.claims == response


@pytest.mark.asyncio
@pytest.mark.parametrize("claims", [{}, {"aud": "api://other", "iss": "other"}])
async def test_oauth2_introspection_with_no_audience_trusts_the_endpoint_and_warns(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    claims: dict[str, str],
) -> None:
    with caplog.at_level(logging.WARNING, logger=server_schemes.__name__):
        auth = _introspection_auth(monkeypatch, {"active": True, **claims})

    assert (await auth.authenticate("opaque")).claims == {"active": True, **claims}
    assert [r.levelname for r in caplog.records] == ["WARNING"]
    assert "every token the introspection endpoint calls active" in caplog.text


@pytest.mark.parametrize(
    ("settings", "missing"),
    [
        ({}, ["no audience set", "no issuer set"]),
        ({"issuer": ISSUER}, ["no audience set"]),
        ({"audience": AUDIENCE}, ["no issuer set"]),
        ({"audience": AUDIENCE, "issuer": ISSUER}, []),
    ],
)
def test_oauth2_jwt_warns_about_each_check_that_is_not_set(
    caplog: pytest.LogCaptureFixture, settings: dict[str, str], missing: list[str]
) -> None:
    with caplog.at_level(logging.WARNING, logger=server_schemes.__name__):
        OAuth2ServerAuth(
            token_url=f"{ISSUER}/token", jwks_url=f"{ISSUER}/jwks", **settings
        )

    assert len(caplog.records) == len(missing)
    for record, expected in zip(caplog.records, missing, strict=True):
        assert expected in record.getMessage()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("settings", "claims", "detail"),
    [
        ({"audience": AUDIENCE, "issuer": ISSUER}, {"aud": AUDIENCE, "iss": ISSUER}, None),
        ({"audience": AUDIENCE, "issuer": ISSUER}, {"iss": ISSUER}, "Missing required claim: aud"),
        ({"audience": AUDIENCE}, {"aud": "api://other"}, "Invalid token audience"),
        # What the warnings say of a check that is not set.
        ({"issuer": ISSUER}, {"iss": ISSUER}, None),
        ({"issuer": ISSUER}, {"aud": AUDIENCE, "iss": ISSUER}, "Invalid token audience"),
        ({"audience": AUDIENCE}, {"aud": AUDIENCE, "iss": "other"}, None),
    ],
)
async def test_oauth2_jwt_checks_the_audience_and_issuer_it_is_given(
    monkeypatch: pytest.MonkeyPatch,
    settings: dict[str, str],
    claims: dict[str, str],
    detail: str | None,
) -> None:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = jwt.PyJWK.from_dict(
        jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key(), as_dict=True),
        algorithm="RS256",
    )
    monkeypatch.setattr(
        jwt.PyJWKClient, "get_signing_key_from_jwt", lambda *_: jwk
    )
    auth = OAuth2ServerAuth(
        token_url=f"{ISSUER}/token", jwks_url=f"{ISSUER}/jwks", **settings
    )
    now = int(time.time())
    token = jwt.encode({"iat": now, "exp": now + 60, **claims}, key, algorithm="RS256")

    if detail is None:
        assert (await auth.authenticate(token)).scheme == "oauth2"
        return
    with pytest.raises(HTTPException) as exc_info:
        await auth.authenticate(token)
    assert exc_info.value.status_code == 401
    assert exc_info.value.detail == detail
