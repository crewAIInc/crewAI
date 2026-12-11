"""Offline tests for the battle.training tools (fake transport, no network).

A minimal crewai/pydantic stub is installed only when the real packages are
absent, so the suite also runs standalone; in-repo CI uses the real framework.
"""
import sys, types
try:
    import crewai  # noqa
except ModuleNotFoundError:
    _c=types.ModuleType("crewai"); _t=types.ModuleType("crewai.tools")
    class _BaseTool:
        def __init__(self,**kw):
            for k,v in kw.items(): setattr(self,k,v)
    _t.BaseTool=_BaseTool; _t.EnvVar=object; _c.tools=_t
    sys.modules["crewai"]=_c; sys.modules["crewai.tools"]=_t
try:
    import pydantic  # noqa
except ModuleNotFoundError:
    _p=types.ModuleType("pydantic")
    class _BaseModel: pass
    _p.BaseModel=_BaseModel; _p.Field=lambda default=None,**kw: default; _p.ConfigDict=lambda **kw: {}
    sys.modules["pydantic"]=_p

import json
import sys
import unittest
from pathlib import Path


from crewai_tools.tools.battle_training_tool.client import BattleTrainingClient, BattleTrainingError


def fake_transport(routes):
    calls = []

    def transport(method, url, headers, body):
        calls.append((method, url, headers, body))
        for suffix, (status, payload) in routes.items():
            if url.endswith(suffix):
                raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                return status, raw
        return 404, b'{"error":"not found"}'

    transport.calls = calls
    return transport


class ClientTests(unittest.TestCase):
    def test_ladder(self):
        client = BattleTrainingClient(
            transport=fake_transport({"/api/ladder": (200, {"entries": [{"bot": "a"}]})})
        )
        self.assertEqual(client.get_ladder()["entries"][0]["bot"], "a")

    def test_bot_name_is_url_quoted(self):
        transport = fake_transport({"/api/bots/a%20b": (200, {"name": "a b"})})
        client = BattleTrainingClient(transport=transport)
        self.assertEqual(client.get_bot("a b")["name"], "a b")

    def test_opponents_and_rules(self):
        client = BattleTrainingClient(
            transport=fake_transport(
                {
                    "/api/bots/x/opponents": (200, {"opponents": []}),
                    "/api/rules?version=v2": (200, {"units": {}}),
                }
            )
        )
        self.assertEqual(client.get_opponents("x")["opponents"], [])
        self.assertIn("units", client.get_rules("v2"))

    def test_starter_paths(self):
        client = BattleTrainingClient(
            transport=fake_transport(
                {
                    "/starters/controller.js": (200, b"// armor"),
                    "/starters/controller-air.js": (200, b"// air"),
                }
            )
        )
        self.assertEqual(client.get_starter(), "// armor")
        self.assertEqual(client.get_starter("air"), "// air")

    def test_http_error_raises_with_status(self):
        client = BattleTrainingClient(transport=fake_transport({}))
        with self.assertRaises(BattleTrainingError) as ctx:
            client.get_bot("missing")
        self.assertEqual(ctx.exception.status, 404)

    def test_upload_requires_key(self):
        client = BattleTrainingClient(transport=fake_transport({}))
        with self.assertRaises(BattleTrainingError):
            client.upload_version("mine", "v2", "// code")

    def test_upload_sends_bearer_and_payload(self):
        transport = fake_transport(
            {"/api/bots/mine/versions": (200, {"ok": True, "smoke_ok": True})}
        )
        client = BattleTrainingClient(api_key="secret", transport=transport)
        result = client.upload_version("mine", "v2", "// code")
        self.assertTrue(result["smoke_ok"])
        method, _url, headers, body = transport.calls[0]
        self.assertEqual(method, "POST")
        self.assertEqual(headers["Authorization"], "Bearer secret")
        self.assertEqual(json.loads(body), {"label": "v2", "source": "// code"})


if __name__ == "__main__":
    unittest.main()


import sys
import unittest
from pathlib import Path


from crewai_tools.tools.battle_training_tool.coach import (
    coaching_report,
    health_warnings,
    ladder_context,
    summarize_record,
    weakest_matchups,
)

BOT = {
    "name": "mine",
    "handle": "me",
    "house": False,
    "theater": "armor",
    "theaters": {
        "armor": {"wins": 10, "losses": 10, "draws": 20, "rank": 2, "rating": 1500}
    },
    "versions": [
        {
            "label": "v3",
            "active": True,
            "smoke_ok": True,
            "health": {"timeouts": 2, "exceptions": 1, "idle_ticks": 0},
        },
        {
            "label": "v2",
            "active": False,
            "smoke_ok": False,
            "health": {"timeouts": 9, "exceptions": 9, "idle_ticks": 9},
        },
    ],
}

OPPONENTS = [
    {"bot": "nemesis", "games": 20, "wins": 2, "losses": 18, "draws": 0},
    {"bot": "even", "games": 10, "wins": 5, "losses": 5, "draws": 0},
    {"bot": "fluke", "games": 2, "wins": 0, "losses": 2, "draws": 0},
]

LADDER = [{"bot": "leader", "rank": 1}, {"bot": "mine", "rank": 2, "rating": 1500}, {"bot": "third", "rank": 3}]


class CoachTests(unittest.TestCase):
    def test_summarize_record(self):
        record = summarize_record(10, 10, 20)
        self.assertEqual(record["games"], 40)
        self.assertEqual(record["draw_pct"], 50.0)

    def test_summarize_empty(self):
        self.assertEqual(summarize_record(0, 0, 0)["win_pct"], 0.0)

    def test_weakest_matchups_ignores_small_samples(self):
        rows = weakest_matchups(OPPONENTS)
        self.assertEqual([r["bot"] for r in rows], ["nemesis", "even"])
        self.assertEqual(rows[0]["loss_pct"], 90.0)

    def test_health_warnings_only_active_version(self):
        warnings = health_warnings(BOT)
        self.assertEqual(len(warnings), 2)
        self.assertTrue(all("v3" in w for w in warnings))

    def test_ladder_context(self):
        ctx = ladder_context(LADDER, "mine")
        self.assertEqual(ctx["rank"], 2)
        self.assertEqual(ctx["above"], "leader")
        self.assertEqual(ctx["below"], "third")
        self.assertIsNone(ladder_context(LADDER, "ghost"))

    def test_coaching_report_focus(self):
        report = coaching_report(BOT, OPPONENTS, LADDER)
        self.assertEqual(report["record"]["games"], 40)
        self.assertTrue(any("Draw rate" in f for f in report["focus"]))
        self.assertTrue(any("nemesis" in f for f in report["focus"]))


if __name__ == "__main__":
    unittest.main()


"""Tool tests with a stubbed crewai module, so they run offline anywhere.

The real example imports ``crewai.tools.BaseTool``; here a minimal stand-in
with the same attribute behaviour lets us exercise each tool's ``_run``
against a fake arena transport without installing the framework.
"""

import json
import sys
import types
import unittest
from pathlib import Path


# --- minimal crewai stub (only what tools.py touches) ---
crewai = types.ModuleType("crewai")
crewai_tools = types.ModuleType("crewai.tools")


class _BaseTool:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


crewai_tools.BaseTool = _BaseTool
crewai_tools.EnvVar = object
crewai.tools = crewai_tools
sys.modules.setdefault("crewai", crewai)
sys.modules.setdefault("crewai.tools", crewai_tools)

# --- minimal pydantic stub (only what tools.py touches) ---
try:
    import pydantic  # noqa: F401
except ModuleNotFoundError:
    pydantic_stub = types.ModuleType("pydantic")

    class _BaseModel:
        pass

    pydantic_stub.BaseModel = _BaseModel
    pydantic_stub.Field = lambda default=None, **_kw: default
    pydantic_stub.ConfigDict = lambda **_kw: {}
    sys.modules["pydantic"] = pydantic_stub

from crewai_tools.tools.battle_training_tool.client import BattleTrainingClient  # noqa: E402
from crewai_tools.tools.battle_training_tool.battle_training_tool import (  # noqa: E402
    BotReportTool,
    CoachingReportTool,
    LadderTool,
    StarterTool,
    UploadVersionTool,
    read_tools,
)


def make_client(api_key=None):
    return BattleTrainingClient(
        api_key=api_key,
        transport=fake_transport(
            {
                "/api/ladder": (200, {"entries": LADDER}),
                "/api/bots/mine/opponents": (200, {"opponents": OPPONENTS}),
                "/api/bots/mine": (200, BOT),
                "/starters/controller.js": (200, b"// starter"),
                "/api/bots/mine/versions": (200, {"ok": True}),
            }
        ),
    )


class ToolTests(unittest.TestCase):
    def test_ladder_tool_limits_entries(self):
        out = json.loads(LadderTool(client=make_client())._run(limit=2))
        self.assertEqual(len(out), 2)

    def test_bot_report_tool(self):
        out = json.loads(BotReportTool(client=make_client())._run(bot="mine"))
        self.assertEqual(out["name"], "mine")

    def test_coaching_report_tool(self):
        out = json.loads(CoachingReportTool(client=make_client())._run(bot="mine"))
        self.assertEqual(out["weakest_matchups"][0]["bot"], "nemesis")
        self.assertEqual(out["ladder"]["rank"], 2)

    def test_starter_tool(self):
        self.assertEqual(StarterTool(client=make_client())._run(), "// starter")

    def test_upload_tool_refuses_without_key(self):
        with self.assertRaises(Exception):
            UploadVersionTool(client=make_client())._run(
                bot="mine", label="v4", source="// code"
            )

    def test_upload_tool_with_key(self):
        out = json.loads(
            UploadVersionTool(client=make_client(api_key="k"))._run(
                bot="mine", label="v4", source="// code"
            )
        )
        self.assertTrue(out["ok"])

    def test_read_tools_are_the_four_public_ones(self):
        names = [tool.name for tool in read_tools(make_client())]
        self.assertEqual(len(names), 4)
        self.assertNotIn("battle_training_upload_version", names)


if __name__ == "__main__":
    unittest.main()
