"""Check evidence coverage locally against pinned public ProofTask templates."""

import hashlib
import json
from typing import Any, Literal

from crewai.tools import BaseTool
import httpx
from pydantic import BaseModel, Field


TEMPLATES = {
    "chatbot": (
        "customer-support-agent",
        4,
        "3c608a4ecd3498f423c49af53bb2b63f5b87a9d14ea9def1a03922dfaee73391",
    ),
    "website": (
        "website-build",
        3,
        "55d36d182ef35463f2dfabfdaaed1aface62e2ff90ec65b2c3e67c8dd3a8b199",
    ),
    "software": (
        "software-implementation",
        3,
        "999f6cfc1ac9426e01d7c4401067cfb594528dae157d6ecd7e6e8a05babb46d5",
    ),
    "n8n": (
        "business-automation",
        3,
        "4b1e4b365c97ee5d0d56605bb0494e2d670cc890e4cce83749a1c3a8ac07eeb7",
    ),
}


def _template_digest(template: dict[str, Any]) -> str:
    """Reproduce the ProofTask content hash without the self-referential digest."""
    artifact = {
        "protocol": "prooftask",
        "type": "result-template-content/v1",
        "value": {k: v for k, v in template.items() if k != "digest"},
    }
    # Sorted compact JSON matches JCS for these pins (ASCII keys, integer numbers).
    canonical = json.dumps(
        artifact,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def check_delivery(
    scenario: str, evidence: dict[str, str], optional: list[str] | None = None
) -> dict[str, Any]:
    """Compare references with required and explicitly selected optional criteria.

    Never send evidence, follow evidence links, or grant acceptance.
    """
    if scenario not in TEMPLATES:
        raise ValueError("Choose chatbot, website, software or n8n.")
    if not isinstance(evidence, dict) or not all(
        isinstance(v, str) for v in evidence.values()
    ):
        raise ValueError("Use an object mapping criterion IDs to string references.")
    if optional is not None and (
        not isinstance(optional, list) or not all(isinstance(k, str) for k in optional)
    ):
        raise ValueError("Optional criteria must be a list of IDs.")
    slug, version, digest = TEMPLATES[scenario]
    url = f"https://prooftask.com/api/public/specifications/{slug}?version={version}"
    try:
        response = httpx.get(url, timeout=15.0, follow_redirects=False)
        response.raise_for_status()
        data = response.json()
        template = data["template"]
        if (data["slug"], data["version"], data["digest"]) != (
            slug,
            version,
            digest,
        ) or (template["version"], template["digest"]) != (version, digest):
            raise ValueError
        if _template_digest(template) != digest:
            raise ValueError
        criteria = template["criteria"]
        if not isinstance(criteria, list) or not criteria:
            raise ValueError
        checklist = {}
        extras: set[str] = set()
        for item in criteria:
            key = item["id"]
            required = item["evidenceRequired"]
            if (
                not all(isinstance(s, str) and s.strip() for s in (key, required))
                or key in checklist
            ):
                raise ValueError
            if not isinstance(item.get("optional", False), bool):
                raise TypeError
            if item.get("optional"):
                extras.add(key)
            checklist[key] = required
        if len(extras) == len(checklist):
            raise ValueError
    except (
        httpx.HTTPError,
        KeyError,
        TypeError,
        ValueError,
        AttributeError,
        RecursionError,
    ) as exc:
        raise ValueError(
            "Cannot verify the pinned ProofTask template. Pause review and retry."
        ) from exc
    selected = set(optional or [])
    if not selected <= extras or not evidence.keys() <= checklist.keys():
        raise ValueError(
            "Unknown criterion or invalid optional selection. Check the pinned template."
        )
    active = [key for key in checklist if key not in extras or key in selected]
    missing = [key for key in active if not evidence.get(key, "").strip()]
    return {
        "status": "HOLD" if missing else "READY_FOR_REVIEW",
        "source": url,
        "digest": digest,
        "required": active,
        "missing": missing,
        "optional": sorted(extras),
        "evidence_required": checklist,
        "scope": "Reference presence only. Check actual results and obtain buyer approval separately.",
    }


class DeliveryInput(BaseModel):
    """Public template and local evidence references."""

    scenario: Literal["chatbot", "website", "software", "n8n"]
    evidence: dict[str, str] = Field(
        default_factory=dict,
        description="Criterion IDs mapped to local reference labels.",
    )
    optional: list[str] = Field(
        default_factory=list, description="Additional optional criterion IDs in scope."
    )


class ProofTaskDeliveryTool(BaseTool):
    """List evidence requirements and check coverage before buyer review."""

    name: str = "prooftask_delivery_verification"
    description: str = (
        "Check local evidence references against a versioned ProofTask checklist. "
        "Use empty evidence to discover IDs. Never approves delivery."
    )
    args_schema: type[BaseModel] = DeliveryInput

    def _run(
        self,
        scenario: str,
        evidence: dict[str, str] | None = None,
        optional: list[str] | None = None,
    ) -> dict[str, Any]:
        return check_delivery(scenario, {} if evidence is None else evidence, optional)
