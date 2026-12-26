"""Decision evidence must distinguish policy denial and missing verification."""

from __future__ import annotations

import hashlib
import json
import sys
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
            "script_sha256": "a" * 64,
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
    hook = GRFPreToolHook(tmp_path, "a" * 64)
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
    assert bool(record["receipt_sha256"]) == (exit_code is not None)
    assert "receipt" not in record
    assert not (tmp_path / ".grf-pre-tool.lock").exists()

@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), True])
def test_invalid_timeout(tmp_path: Path, timeout: float) -> None:
    with pytest.raises(ValueError, match="finite positive"):
        GRFPreToolHook(tmp_path, "a" * 64, timeout=timeout)


@pytest.mark.parametrize("digest", ["fixture-sha", "g" * 64, "A" * 64, "a" * 63])
def test_invalid_policy_digest(tmp_path: Path, digest: str) -> None:
    with pytest.raises(ValueError, match="lowercase SHA-256"):
        GRFPreToolHook(tmp_path, digest)


def test_project_lock_blocks_another_process_and_preserves_request(tmp_path: Path) -> None:
    marker = tmp_path / "request.json"
    marker.write_text("other request")
    lock = tmp_path / ".grf-pre-tool.lock"
    subprocess.run(
        [sys.executable, "-c", "from pathlib import Path; Path('.grf-pre-tool.lock').touch(exist_ok=False)"],
        cwd=tmp_path, check=True,
    )
    hook = GRFPreToolHook(tmp_path, "a" * 64)
    ctx = ToolCallHookContext(tool_name="counter", tool_input={}, tool=MagicMock())
    with pytest.raises(HookAborted):
        hook(ctx)
    assert marker.read_text() == "other request"
    assert lock.exists()
    assert hook.observations[-1]["finding"] == "policy_not_evaluated"


def test_env_scrub_and_bounded_observations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SYNTHETIC_API_KEY", "not-a-real-key")
    # Real checker process returns a receipt containing a synthetic stdout
    # sentinel. The adapter must not retain the receipt or expose inherited keys.
    script = """import hashlib, json, os, pathlib
request = pathlib.Path('request.json').read_bytes()
decision = 'allow' if 'SYNTHETIC_API_KEY' not in os.environ else 'deny'
check = dict(stdout=json.dumps(dict(decision=decision, request_sha256=hashlib.sha256(request).hexdigest(), sentinel='synthetic-receipt-content')),script_sha256='a'*64,result='PASS',exit_code=0)
raw = json.dumps(dict(checks=[check], executed=1, passed=1, result='PASS')).encode()
receipt = pathlib.Path('.grf/receipts/fixture.json')
receipt.parent.mkdir(parents=True,exist_ok=True)
receipt.write_bytes(raw)
print(json.dumps(dict(receipt=str(receipt),sha256=hashlib.sha256(raw).hexdigest(),result='PASS',passed=1)))
"""
    (tmp_path / "grf.py").write_text(script)
    hook = GRFPreToolHook(tmp_path, "a" * 64)
    ctx = ToolCallHookContext(tool_name="counter", tool_input={}, tool=MagicMock())
    hook(ctx)
    assert hook.observations[-1]["gate"] == "allow"
    assert "synthetic-receipt-content" not in json.dumps(hook.observations)
    # The same append path is exercised without repeatedly spawning Python.
    for i in range(101):
        hook._observe({"sequence": i})
    assert len(hook.observations) == 100
    assert hook.observations[0] == {"sequence": 1}

def test_second_instance_fails_while_first_holds_lock(tmp_path: Path) -> None:
    first = GRFPreToolHook(tmp_path, "a" * 64)
    second = GRFPreToolHook(tmp_path, "a" * 64)
    ctx = ToolCallHookContext(tool_name="counter", tool_input={}, tool=MagicMock())
    marker = tmp_path / "request.json"
    marker.write_text("first request")
    with first._project_lock():
        with pytest.raises(HookAborted):
            second(ctx)
        assert marker.read_text() == "first request"
        assert (tmp_path / ".grf-pre-tool.lock").exists()
    assert not (tmp_path / ".grf-pre-tool.lock").exists()
