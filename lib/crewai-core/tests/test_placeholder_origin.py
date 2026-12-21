"""A saved temporary account counts for the AMP that issued it, however
that AMP's address is spelled: userinfo and a spelled-out default port
are not part of an origin, and credentials never ride into the stored
origin."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json

from crewai_core.auth import placeholder
from crewai_core.auth.placeholder import origin_of, saved_placeholder
import pytest


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://amp.test", "https://amp.test"),
        ("https://AMP.Test/crewai_plus/", "https://amp.test"),
        ("https://amp.test:443/x", "https://amp.test"),
        ("https://user:pass@amp.test/x", "https://amp.test"),
        ("https://user:pass@AMP.Test:443/x", "https://amp.test"),
        ("http://localhost:80/x", "http://localhost"),
        ("https://amp.test:8443/x", "https://amp.test:8443"),
        ("http://localhost:8000/x", "http://localhost:8000"),
        ("https://[::1]:443/x", "https://[::1]"),
        ("https://[2001:db8::1]:8443/x", "https://[2001:db8::1]:8443"),
        # a port that is not a number: no configured origin, credentials still dropped
        ("https://user:pass@amp.test:notaport/x", "https://amp.test:notaport"),
    ],
)
def test_equivalent_urls_share_one_origin(url: str, expected: str) -> None:
    assert origin_of(url) == expected


def _saved(monkeypatch: pytest.MonkeyPatch, origin: object) -> None:
    stored = json.dumps(
        {
            "token": "pat_saved",
            "organization_uuid": "0f3c2a5e-7d4b-4c1e-9a8f-1b2c3d4e5f60",
            "expires_at": (datetime.now(timezone.utc) + timedelta(days=7)).isoformat(),
            "claim_url": "https://amp.test/claim/code",
            "origin": origin,
        }
    )

    class Store:
        def get_token(self) -> str:
            return stored

    monkeypatch.setattr(placeholder, "secure_storage_is_own", lambda: True)
    monkeypatch.setattr(placeholder, "_store", Store)


def test_a_saved_account_matches_its_amp_however_spelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _saved(monkeypatch, "https://user:pass@amp.test:443")

    saved = saved_placeholder("https://amp.test")

    assert saved is not None
    assert saved.origin == "https://amp.test"


def test_a_saved_account_is_not_offered_to_another_amp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _saved(monkeypatch, "https://amp.test")

    assert saved_placeholder("https://other.test") is None
    assert saved_placeholder("https://amp.test:8443") is None


def test_a_saved_account_with_no_usable_origin_is_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _saved(monkeypatch, None)

    assert saved_placeholder("https://amp.test") is None
