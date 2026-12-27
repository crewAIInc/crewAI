"""Opt-in GRF pre-tool adapter for trusted sequential use."""

import hashlib
import json
import math
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Lock

from crewai.hooks import HookAborted, ToolCallHookContext


class GRFPreToolHook:
    """Check a tool proposal with existing local GRF and abort on any non-allow.

    Instantiating does not register a hook. The caller chooses which tools/crew.
    Requires an initialized, signed-in project and a real acceptance script that
    prints one JSON decision and request hash. Not a sandbox or universal gate.
    The checker, policy, and entire GRF project (including request/receipt
    locations) MUST be protected from writes by the gated agent and untrusted
    processes. A receipt cannot establish the integrity of its own producer.
    Use OS-level isolation when tools can write files or launch processes.

    Register this callable explicitly as a PRE_TOOL_CALL hook. Observations are
    JSON-serializable, hash-only and limited to the latest 100 records; the
    caller owns durable persistence and must protect on-disk receipts.
    Checkers receive only a small operating-system environment allowlist, not
    API keys or arbitrary inherited variables. Local sign-in must already exist.
    A hold is a status,
    not CrewAI pause/resume behavior. See the related issue #5888.
    """

    def __init__(self, project: Path, policy_sha256: str, timeout: float = 30):
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool):
            raise ValueError("timeout must be a finite positive number")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a finite positive number")
        if not isinstance(policy_sha256, str) or not re.fullmatch(
            r"[0-9a-f]{64}", policy_sha256
        ):
            raise ValueError("policy_sha256 must be a lowercase SHA-256 digest")
        self.project = project.resolve()
        self.policy_sha256 = policy_sha256
        self.timeout = timeout
        self.observations: list[dict[str, object]] = []
        self._lock = Lock()

    @contextmanager
    def _project_lock(self) -> Iterator[None]:
        # Exclusive creation serializes cooperating instances/processes. A
        # leftover lock after interruption fails closed; an operator may remove
        # it only after verifying no active checker uses the project.
        lock = self.project / ".grf-pre-tool.lock"
        with lock.open("xb"):
            pass
        try:
            yield
        finally:
            lock.unlink()

    def _observe(self, record: dict[str, object]) -> None:
        self.observations.append(record)
        del self.observations[:-100]

    def __call__(self, ctx: ToolCallHookContext) -> None:
        # No uncooperative writers or subsequent hooks that mutate approved
        # arguments. The file lock coordinates cooperating instances only.
        with self._lock:
            allow = False
            digest: str | None = None
            receipt_digest: str | None = None
            try:
                with self._project_lock():
                    request = json.dumps(
                        {"tool": ctx.tool_name, "input": ctx.tool_input},
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    ).encode("utf-8")
                    digest = hashlib.sha256(request).hexdigest()
                    (self.project / "request.json").write_bytes(request)
                    checked = subprocess.run(
                        [sys.executable, "grf.py", "check"],
                        check=False,
                        cwd=self.project,
                        env={
                            key: value for key, value in os.environ.items()
                            if key.upper() in {
                                "PATH", "SYSTEMROOT", "WINDIR", "HOME", "USERPROFILE",
                                "TEMP", "TMP", "TMPDIR", "LOCALAPPDATA", "APPDATA",
                                "LANG", "LC_ALL",
                            }
                        },
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=self.timeout,
                    )
                    summary = json.loads(checked.stdout)
                    receipt = (self.project / summary["receipt"]).resolve()
                    if not receipt.is_relative_to(self.project / ".grf" / "receipts"):
                        raise ValueError("Unexpected receipt path")
                    raw = receipt.read_bytes()
                    receipt_digest = hashlib.sha256(raw).hexdigest()
                    if receipt_digest != summary["sha256"]:
                        raise ValueError("Receipt hash mismatch")
                    data = json.loads(raw)
                    if len(data["checks"]) != 1 or data["executed"] != 1:
                        raise ValueError("Expected exactly one counted acceptance check")
                    item = data["checks"][0]
                    policy_result = json.loads(item["stdout"])
                    if policy_result["request_sha256"] != digest:
                        raise ValueError("Request digest mismatch")
                    if item["script_sha256"] != self.policy_sha256:
                        raise ValueError("Policy source mismatch")
                    decision = policy_result["decision"]
                    allow = (
                        decision == "allow"
                        and checked.returncode == 0
                        and summary["result"] == data["result"] == item["result"] == "PASS"
                        and summary["passed"] == data["passed"] == 1
                        and item["exit_code"] == 0
                    )
                    failure = (
                        checked.returncode == 1
                        and summary["result"] == data["result"] == item["result"] == "FAIL"
                        and summary["passed"] == data["passed"] == 0
                        and type(item["exit_code"]) is int
                        and item["exit_code"] != 0
                        and "error" not in item and "error" not in data
                    )
                    if allow:
                        findings = ("policy_allow", "policy_author", "pass")
                    elif failure and decision == "deny":
                        findings = ("policy_deny", "policy_author", "fail")
                    elif failure and decision == "error":
                        findings = ("policy_unavailable", "policy_availability", "hold")
                    else:
                        raise ValueError("Inconsistent or unrecognized policy result")
                self._observe(
                    {
                        "decision": decision,
                        "finding": findings[0],
                        "attribution": findings[1],
                        "disposition": findings[2],
                        "gate": "allow" if allow else "block",
                        "request_sha256": digest,
                        "receipt_sha256": receipt_digest,
                        "grf_returncode": checked.returncode,
                    }
                )
            except Exception as exc:  # noqa: BLE001 - all ordinary failures must abort the hook
                # A runner/evidence failure is not a decision by the policy author.
                # Do not print request content or secrets.
                allow = False
                self._observe(
                    {
                        "decision": "adapter_error",
                        "finding": "policy_not_evaluated",
                        "attribution": "runner_or_evidence",
                        "disposition": "not_evaluated",
                        "gate": "block",
                        "request_sha256": digest,
                        "receipt_sha256": receipt_digest,
                        "error": type(exc).__name__,
                    }
                )
            if not allow:
                raise HookAborted(
                    reason="GRF local acceptance did not allow the request",
                    source="grf-local",
                )
