"""Tests for A2A client authentication schemes."""

from __future__ import annotations

from crewai.a2a.auth.client_schemes import OAuth2AuthorizationCode
import httpx
import pytest


def _mock_token_client() -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"access_token": "tok-123", "expires_in": 3600},
        )

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_oauth2_auth_code_plain_authorization_url() -> None:
    captured: list[str] = []

    async def callback(auth_url: str) -> str:
        captured.append(auth_url)
        return "auth-code-1"

    auth = OAuth2AuthorizationCode(
        authorization_url="https://auth.example.com/authorize",
        token_url="https://auth.example.com/token",
        client_id="client-123",
        client_secret="secret-456",
        redirect_uri="https://app.example.com/callback",
        scopes=["read", "write"],
    )
    auth.set_authorization_callback(callback)

    headers: dict[str, str] = {}
    async with _mock_token_client() as client:
        await auth.apply_auth(client, headers)

    assert len(captured) == 1
    parsed = httpx.URL(captured[0])
    assert parsed.scheme == "https"
    assert parsed.host == "auth.example.com"
    assert parsed.path == "/authorize"
    assert parsed.params.get("response_type") == "code"
    assert parsed.params.get("client_id") == "client-123"
    assert parsed.params.get("redirect_uri") == "https://app.example.com/callback"
    assert parsed.params.get("scope") == "read write"
    assert headers["Authorization"] == "Bearer tok-123"


@pytest.mark.asyncio
async def test_oauth2_auth_code_merges_existing_query_params() -> None:
    captured: list[str] = []

    async def callback(auth_url: str) -> str:
        captured.append(auth_url)
        return "auth-code-2"

    auth = OAuth2AuthorizationCode(
        authorization_url=(
            "https://auth.example.com/authorize"
            "?tenant=acme&resource=api-a&resource=api-b&response_type=token"
        ),
        token_url="https://auth.example.com/token",
        client_id="client-123",
        client_secret="secret-456",
        redirect_uri="https://app.example.com/callback",
        scopes=["read", "write"],
    )
    auth.set_authorization_callback(callback)

    async with _mock_token_client() as client:
        await auth.apply_auth(client, {})

    assert len(captured) == 1
    parsed = httpx.URL(captured[0])
    assert parsed.params.get_list("tenant") == ["acme"]
    assert parsed.params.get_list("resource") == ["api-a", "api-b"]
    assert parsed.params.get_list("response_type") == ["code"]
    assert parsed.params.get("client_id") == "client-123"
    assert parsed.params.get("redirect_uri") == "https://app.example.com/callback"
    assert parsed.params.get("scope") == "read write"


@pytest.mark.asyncio
async def test_oauth2_auth_code_keeps_fragment_after_query_params() -> None:
    captured: list[str] = []

    async def callback(auth_url: str) -> str:
        captured.append(auth_url)
        return "auth-code-3"

    auth = OAuth2AuthorizationCode(
        authorization_url="https://auth.example.com/authorize?tenant=acme#login",
        token_url="https://auth.example.com/token",
        client_id="client-123",
        client_secret="secret-456",
        redirect_uri="https://app.example.com/callback",
        scopes=["openid"],
    )
    auth.set_authorization_callback(callback)

    async with _mock_token_client() as client:
        await auth.apply_auth(client, {})

    assert len(captured) == 1
    parsed = httpx.URL(captured[0])
    assert parsed.fragment == "login"
    assert parsed.params.get("tenant") == "acme"
    assert parsed.params.get("response_type") == "code"
    assert parsed.params.get("client_id") == "client-123"
    assert parsed.params.get("redirect_uri") == "https://app.example.com/callback"
    assert parsed.params.get("scope") == "openid"
