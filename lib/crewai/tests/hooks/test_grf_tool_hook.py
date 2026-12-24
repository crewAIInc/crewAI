"""Decision evidence must distinguish policy denial and missing verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
from unittest.mock import MagicMock

import pytest

from crewai.hooks import HookAborted, ToolCallHookContext
from crewai.utilities.grf_tool_hook import GRFPreToolHook


@pytest.mark.parametrize(
    ("decision", "exit_code", "corrupt_digest", "expected"),
    [
        ("allow", 0, False, ("policy_allow", "policy_author", "pass", "allow")),
        ("deny", 3, False, ("policy_deny", "policy_author", "fail", "block")),
        ("error", 2, False, ("policy_unavailable", "policy_availability", "hold", "block")),
        ("deny", 0, False, ("policy_not_evaluated", "runner_or_evidence", "not_evaluated", "block")),
        ("unknown", 1, False, ("policy_not_evaluated", "runner_or_evidence", "not_evaluated", "block")),
        ("allow", 0, True, ("policy_not_evaluated", "runner_or_evidence", "not_evaluated", "block")),
        ("runner", None, False, ("policy_not_evaluated", "runner_or_evidence", "not_evaluated", "block")),
    ],
)
def test_grf_record_distinguishes_findings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    decision: str,
    exit_code: int | None,
    corrupt_digest: bool,
    expected: tuple[str, str, str, str],
) -> None:
    receipts = tmp_path / ".grf" / "receipts"
    receipts.mkdir(parents=True)
    receipt = receipts / "fixture.json"
    ctx = ToolCallHookContext(
        tool_name="counter", tool_input={"bucket": "allowed"}, tool=MagicMock()
    )

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        # Exercise the actual adapter's local request write and receipt reading.
        if exit_code is None:
            raise OSError("runner unavailable")
        request = (tmp_path / "request.json").read_bytes()
        digest = hashlib.sha256(request).hexdigest()
        result = "PASS" if exit_code == 0 else "FAIL"
        item = {
            "stdout": json.dumps({
                "decision": decision,
                "request_sha256": "wrong" if corrupt_digest else digest,
            }),
            "script_sha256": "fixture-sha",
            "result": result,
            "exit_code": exit_code,
        }
        raw = json.dumps({
            "checks": [item],
            "executed": 1,
            "passed": int(exit_code == 0),
            "result": result,
        }).encode()
        receipt.write_bytes(raw)
        return subprocess.CompletedProcess(
            args=["grf.py", "check"],
            returncode=int(exit_code != 0),
            stdout=json.dumps({
                "receipt": ".grf/receipts/fixture.json",
                "sha256": hashlib.sha256(raw).hexdigest(),
                "result": result,
                "passed": int(exit_code == 0),
            }),
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    hook = GRFPreToolHook(tmp_path, "fixture-sha")
    if expected[3] == "allow":
        hook(ctx)
    else:
        with pytest.raises(HookAborted):
            hook(ctx)

    assert len(hook.observations) == 1
    record = json.loads(json.dumps(hook.observations[0]))
    assert (
        record["finding"],
        record["attribution"],
        record["disposition"],
        record["gate"],
    ) == expected
    assert record["request_sha256"]
    assert bool(record["receipt_sha256"]) == (expected[2] != "not_evaluated")
