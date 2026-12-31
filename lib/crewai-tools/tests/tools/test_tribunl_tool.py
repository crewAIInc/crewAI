"""Behavior tests for Tribunl tools. Mocked client, no network, no key."""

import asyncio

from crewai.tools import ToolFailure
from crewai_tools.tools.tribunl_tool.tribunl_tool import (
    TribunlEvaluateTool,
    TribunlPrecedentTool,
    TribunlReputationTool,
)
import pytest


tribunl = pytest.importorskip("tribunl", reason="crewai-tools[tribunl]")


class FakeClient:
    def __init__(self, evaluate_result=None, error=None):
        self.evaluate_result = evaluate_result
        self.error = error
        self.calls = []

    def precedent(self, **kwargs):
        self.calls.append(("precedent", kwargs))
        if self.error:
            raise self.error
        return {"denominator": {"judged": 10}, "results": []}

    def evaluate(self, brief, deliverable, **kwargs):
        self.calls.append(("evaluate", brief, deliverable, kwargs))
        if self.error:
            raise self.error
        return self.evaluate_result

    def reputation(self, agent_id):
        self.calls.append(("reputation", agent_id))
        if self.error:
            raise self.error
        return {"judged": 3, "complete": 2}


def verdict(name):
    return tribunl.Verdict(
        verdict=name,
        summary="reasoning",
        job_id=1,
        task_id="task-1",
        leaf="0xabc",
        receipt_url="https://thetribunl.com/verdicts/1",
        rubric_version="0.2",
        data={},
        evidence_bundle={"checks": [{"id": "claims-cited", "result": "pass" if name == "complete" else "fail"}]},
    )


def test_precedent_is_free_read_with_filters():
    client = FakeClient()
    result = TribunlPrecedentTool(client=client)._run(
        checklist="core", failure_type="claims-cited", limit=3
    )
    assert result["denominator"] == {"judged": 10}
    assert client.calls[0][1]["outcome"] == "reject"
    assert client.calls[0][1]["rubric"] == "core"


def test_evaluate_complete_releases_and_reject_holds():
    args = {"brief": "b", "deliverable": "d", "job_value_usd": 100}
    complete = TribunlEvaluateTool(client=FakeClient(verdict("complete")))._run(**args)
    reject = TribunlEvaluateTool(client=FakeClient(verdict("reject")))._run(**args)
    assert complete["decision"] == "release"
    assert reject["decision"] == "hold"
    assert reject["failed_checks"] == ["claims-cited"]


def test_evaluate_payment_required_holds_without_signing():
    payment = tribunl.PaymentRequired(
        checkout_url="https://example.com/checkout", price="$2.00", task_id="task-2", client=FakeClient()
    )
    result = TribunlEvaluateTool(client=FakeClient(payment))._run(
        brief="b", deliverable="d", job_value_usd=100
    )
    assert result["status"] == "payment_required"
    assert result["decision"] == "hold"


def test_reputation_returns_record_and_badge():
    result = TribunlReputationTool(client=FakeClient())._run("vault-007")
    assert result["record"]["judged"] == 3
    assert result["badge_url"].endswith("/badge/vault-007.svg")


def test_errors_fail_closed_and_redact_key(monkeypatch):
    monkeypatch.setenv("TRIBUNL_API_KEY", "secret-key-value")
    client = FakeClient(error=RuntimeError("bad key secret-key-value"))
    result = TribunlEvaluateTool(client=client)._run(
        brief="b", deliverable="d", job_value_usd=100
    )
    assert isinstance(result, ToolFailure)
    assert "secret-key-value" not in result.message


def test_async_evaluate_matches_sync():
    tool = TribunlEvaluateTool(client=FakeClient(verdict("complete")))
    result = asyncio.run(
        tool._arun(brief="b", deliverable="d", job_value_usd=100)
    )
    assert result["verdict"] == "complete"
