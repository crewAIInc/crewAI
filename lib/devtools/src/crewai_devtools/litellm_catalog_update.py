# ruff: noqa: T201
"""Refresh the checked-in LiteLLM model catalog.

``devtools release`` calls :func:`update_catalog` first, in its own PR, before
the version-bump PR. The standalone script
``scripts/update_litellm_catalog.py`` is the manual wrapper.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Final


CATALOG_URL: Final[str] = (
    "https://raw.githubusercontent.com/BerriAI/litellm/main/"
    "model_prices_and_context_window.json"
)
CATALOG_RELATIVE: Final[Path] = Path(
    "lib/crewai/src/crewai/llms/litellm_catalog/model_prices_and_context_window.json"
)
# All that ``crewai.llms.context_window`` reads. Prices and the rest are most of
# the published file, which would be installed and parsed by every ``import crewai``.
CATALOG_FIELDS: Final[tuple[str, ...]] = ("litellm_provider", "max_input_tokens")


def trim_catalog(catalog: dict[str, dict[str, Any]]) -> str:
    """Return the catalog as JSON with every model but only ``CATALOG_FIELDS``.

    Args:
        catalog: The catalog as LiteLLM publishes it.

    Returns:
        A JSON object with one model per line, so a refresh shows as a readable diff.
    """
    lines = []
    for name, props in catalog.items():
        kept = {
            field: props[field]
            for field in CATALOG_FIELDS
            if props.get(field) is not None
        }
        lines.append(f"{json.dumps(name)}: {json.dumps(kept)}")
    return "{\n" + ",\n".join(lines) + "\n}\n"


def update_catalog(repo_root: Path) -> Path:
    """Download the LiteLLM catalog with curl and write it, trimmed, into the checkout.

    Args:
        repo_root: Checkout root that contains ``lib/crewai``.

    Returns:
        Path of the catalog file that was written.

    Raises:
        RuntimeError: curl is missing or the download fails.
        ValueError: the response is not a LiteLLM catalog object.
        json.JSONDecodeError: the response is not valid JSON.
    """
    destination = repo_root / CATALOG_RELATIVE
    curl = shutil.which("curl")
    if curl is None:
        raise RuntimeError("curl is not installed or not on PATH")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent,
        prefix=".model_prices_and_context_window.",
        suffix=".json",
        delete=False,
    ) as handle:
        temp_path = Path(handle.name)

    try:
        print(f"Downloading {CATALOG_URL}")
        completed = subprocess.run(  # noqa: S603 - fixed curl binary and catalog URL
            [
                curl,
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--output",
                str(temp_path),
                CATALOG_URL,
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            detail = completed.stderr.strip() or f"curl exited {completed.returncode}"
            raise RuntimeError(detail)

        payload = json.loads(temp_path.read_bytes())
        if not isinstance(payload, dict) or "sample_spec" not in payload:
            raise ValueError("Downloaded catalog is not a LiteLLM model prices object")

        temp_path.write_text(trim_catalog(payload), encoding="utf-8")

        print(f"Updating {CATALOG_RELATIVE}")
        temp_path.replace(destination)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise

    return destination
