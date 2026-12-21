"""Unit tests for EveryInfraTool (mocked HTTP, zero network)."""

import io
import json
import unittest
from unittest.mock import patch
import urllib.error

from crewai_tools.tools.everyinfra_tool.everyinfra_tool import EveryInfraTool


class _FakeResp:
    def __init__(self, payload: dict):
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class EveryInfraToolTest(unittest.TestCase):
    def test_missing_api_key_raises(self):
        tool = EveryInfraTool(api_key=None)
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(ValueError):
                tool._run(mode="search", tool="web", params={"q": "n8n"})

    def test_social_mode_requires_platform_and_action(self):
        tool = EveryInfraTool(api_key="ei_test_key")
        with self.assertRaises(ValueError):
            tool._run(mode="social", platform="tiktok")

    def test_search_mode_sends_idempotency_and_bearer(self):
        captured = {}

        def fake_urlopen(req, timeout=60.0):
            captured["url"] = req.full_url
            captured["auth"] = req.get_header("Authorization")
            captured["idem"] = req.get_header("Idempotency-key")
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResp({"ok": True, "results": [{"title": "EveryInfra"}]})

        tool = EveryInfraTool(api_key="ei_test_key")
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            out = json.loads(tool._run(mode="search", tool="web", params={"q": "everyinfra"}))
        self.assertTrue(out["ok"])
        self.assertEqual(captured["url"], "https://api.everyinfra.com/api/v1/search")
        self.assertEqual(captured["auth"], "Bearer ei_test_key")
        self.assertTrue(captured["idem"].startswith("crewup-"))
        self.assertEqual(captured["body"], {"tool": "web", "params": {"q": "everyinfra"}})

    def test_social_async_job_polling(self):
        calls = []

        def fake_urlopen(req, timeout=60.0):
            calls.append((req.get_method(), req.full_url))
            if len(calls) == 1:
                return _FakeResp({"status": "running", "job_id": "job_123"})
            return _FakeResp({"status": "completed", "data": {"items": [1, 2]}})

        tool = EveryInfraTool(api_key="ei_test_key")
        with patch("urllib.request.urlopen", side_effect=fake_urlopen), patch("time.sleep"):
            out = json.loads(tool._run(mode="social", platform="xiaohongshu", action="search", params={"keyword": "skincare"}))
        self.assertEqual(out["status"], "completed")
        self.assertEqual(calls[0], ("POST", "https://api.everyinfra.com/api/v1/social"))
        self.assertEqual(calls[1], ("GET", "https://api.everyinfra.com/api/v1/jobs/job_123"))

    def test_retry_on_503(self):
        attempts = {"n": 0}

        def fake_urlopen(req, timeout=60.0):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable", {}, io.BytesIO(b"busy"))
            return _FakeResp({"ok": True, "status": "completed"})

        tool = EveryInfraTool(api_key="ei_test_key")
        with patch("urllib.request.urlopen", side_effect=fake_urlopen), patch("time.sleep"):
            out = json.loads(tool._run(mode="social", platform="youtube", action="transcript", params={"video_id": "abc"}))
        self.assertEqual(attempts["n"], 2)
        self.assertTrue(out["ok"])


if __name__ == "__main__":
    unittest.main()
