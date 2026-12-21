"""CrewAI upstream tool for EveryInfra unified structured data, video transcripts & web search."""

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any, Dict, Optional, Type

from pydantic import BaseModel, Field

try:
    from crewai.tools import BaseTool
except ImportError:
    class BaseTool(BaseModel):  # type: ignore[no-redef]
        name: str = ""
        description: str = ""
        args_schema: Type[BaseModel] = BaseModel

        def _run(self, *args: Any, **kwargs: Any) -> Any:
            raise NotImplementedError


RETRYABLE_STATUS_CODES = {429, 502, 503, 504}
RETRY_DELAYS = (2.0, 5.0, 12.0)
IN_PROGRESS_STATUSES = {"queued", "pending", "running", "in_progress", "processing"}


class EveryInfraToolSchema(BaseModel):
    """Input schema for EveryInfraTool."""

    mode: str = Field(
        default="social",
        description="Endpoint family: 'social' (138 platforms / 1,142 structured data & 9-platform video transcript APIs) or 'search' (17 live web search tools).",
    )
    platform: Optional[str] = Field(
        default=None,
        description="Platform ID when mode='social' (e.g. xiaohongshu, pinduoduo, tiktok, youtube, douyin, amazon, linkedin, google_maps_reviews).",
    )
    action: Optional[str] = Field(
        default=None,
        description="Capability action ID when mode='social' (e.g. search, comments_batch, pgy_content_square, shop_products, subsidy_check, transcript, subtitles).",
    )
    tool: Optional[str] = Field(
        default=None,
        description="Search tool when mode='search' (web, deep, news, forum, scholar, shopping, places, semantic, read, map, crawl, crosscheck).",
    )
    params: Dict[str, Any] = Field(
        default_factory=dict,
        description="Parameters for the selected platform action or search tool.",
    )


class EveryInfraTool(BaseTool):
    """Fetch structured public data across 138 platforms, 9-platform video transcripts, and 17 search tools via EveryInfra."""

    name: str = "EveryInfra Data & Search Tool"
    description: str = (
        "Fetch structured public data from 138 platforms (1,142 APIs incl. Xiaohongshu & Pinduoduo sync endpoints), "
        "platform-native video transcripts across 9 video platforms, and 17 live web search tools behind one EveryInfra API key. "
        "Docs: https://everyinfra.com/en/docs?ref=d1-crew-up-b1"
    )
    args_schema: Type[BaseModel] = EveryInfraToolSchema
    api_key: Optional[str] = None
    base_url: str = "https://api.everyinfra.com"

    def _send(self, method: str, path: str, body: Optional[Dict[str, Any]], idem: Optional[str]) -> Dict[str, Any]:
        key = self.api_key or os.environ.get("EVERYINFRA_API_KEY", "")
        if not key:
            raise ValueError("Missing EVERYINFRA_API_KEY. Create one at https://everyinfra.com/app?ref=d1-crew-up-b1")
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": "crewai-tools-everyinfra/0.1.0",
        }
        if idem:
            headers["Idempotency-Key"] = idem
        data = json.dumps(body).encode("utf-8") if body is not None else None
        last_err: Optional[Exception] = None
        for attempt in range(len(RETRY_DELAYS) + 1):
            req = urllib.request.Request(f"{self.base_url.rstrip('/')}{path}", data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=60.0) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                    return json.loads(raw) if raw.strip() else {}
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code in RETRYABLE_STATUS_CODES and attempt < len(RETRY_DELAYS):
                    time.sleep(RETRY_DELAYS[attempt])
                    continue
                raise RuntimeError(f"EveryInfra HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:300]}") from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = exc
                if attempt < len(RETRY_DELAYS):
                    time.sleep(RETRY_DELAYS[attempt])
                    continue
                raise RuntimeError(f"EveryInfra network error: {exc}") from exc
        raise RuntimeError(f"EveryInfra request failed: {last_err}")

    def _run(
        self,
        mode: str = "social",
        platform: Optional[str] = None,
        action: Optional[str] = None,
        tool: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> str:
        idem = f"crewup-{uuid.uuid4().hex[:16]}"
        if mode == "search":
            resp = self._send("POST", "/api/v1/search", {"tool": tool or "web", "params": params or {}}, idem)
        else:
            if not platform or not action:
                raise ValueError("Both 'platform' and 'action' are required when mode='social'.")
            resp = self._send("POST", "/api/v1/social", {"platform": platform, "action": action, "params": params or {}}, idem)
        job_id = resp.get("job_id") or (resp.get("data", {}).get("job_id") if isinstance(resp.get("data"), dict) else None)
        status = str(resp.get("status") or (resp.get("data", {}).get("status") if isinstance(resp.get("data"), dict) else "")).lower()
        if isinstance(job_id, str) and job_id and (not status or status in IN_PROGRESS_STATUSES):
            deadline = time.monotonic() + 240.0
            encoded = urllib.parse.quote(job_id, safe="")
            while time.monotonic() < deadline:
                time.sleep(3.0)
                poll = self._send("GET", f"/api/v1/jobs/{encoded}", None, None)
                pstatus = str(poll.get("status") or (poll.get("data", {}).get("status") if isinstance(poll.get("data"), dict) else "")).lower()
                if pstatus and pstatus not in IN_PROGRESS_STATUSES:
                    return json.dumps(poll, ensure_ascii=False)
            raise RuntimeError(f"EveryInfra async job '{job_id}' timed out")
        return json.dumps(resp, ensure_ascii=False)
