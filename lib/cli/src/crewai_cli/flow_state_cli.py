"""Read-only listing, inspection and comparison of persisted Flow states.

Reads the ``flow_states`` table that ``SQLiteFlowPersistence`` writes: one row
per completed flow method. These rows are not the full-object checkpoints that
``crewai checkpoint`` browses.

Depends only on the standard library and click, so crewai-cli can read a store
without importing the full crewai framework. The database is opened read-only:
inspection never creates a missing file, writes state, or changes journal
settings.
"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
from typing import Any

import click
from crewai_core.constants import DEFAULT_HISTORY_LIMIT
from crewai_core.flow_state_diff import compare_flow_states
from crewai_core.paths import db_storage_dir

from crewai_cli.checkpoint_cli import _is_sqlite


STORAGE_KIND = "flow_states"
DEFAULT_DB_NAME = "flow_states.db"
MAX_HISTORY_OFFSET = 2**63 - 1

_SELECT_STATE = """
SELECT id, flow_uuid, method_name, timestamp, state_json
FROM flow_states
WHERE id = ? AND flow_uuid = ?
"""

# The query ``SQLiteFlowPersistence.read_history`` runs: oldest first by row id.
_SELECT_HISTORY = """
SELECT id, method_name, timestamp
FROM flow_states
WHERE flow_uuid = ?
ORDER BY id ASC
LIMIT ? OFFSET ?
"""


def _read_only_uri(db_path: str) -> str:
    """Build a SQLite URI that reads the store without leaving files behind.

    The store is in WAL mode, where even a read-only connection creates
    ``-wal`` and ``-shm`` files next to the database. ``immutable=1`` avoids
    that, but it also skips a pending ``-wal``, so it is only used when no
    ``-wal`` file exists and every saved state is already in the main file.
    """
    path = Path(db_path).resolve()
    query = "mode=ro" if Path(f"{path}-wal").exists() else "mode=ro&immutable=1"
    return f"{path.as_uri()}?{query}"


def _utc_timestamp(record_id: int, value: str) -> str:
    """Return a stored timestamp in ISO 8601, reading a naive one as UTC.

    Older releases wrote naive UTC timestamps; this matches how
    ``SQLiteFlowPersistence.read_history`` normalises them.

    Raises:
        click.ClickException: If the value is not an ISO 8601 timestamp.
    """
    try:
        timestamp = datetime.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise click.ClickException(
            f"Record {record_id} does not hold a valid timestamp: {value!r}"
        ) from exc
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    return timestamp.isoformat()


def default_db_path() -> str:
    """Return the store a default ``SQLiteFlowPersistence()`` writes to.

    It depends on the current folder's name, or on ``CREWAI_STORAGE_DIR``.
    Nothing is created: the folder may not exist when no flow has run here.
    """
    return str(db_storage_dir() / DEFAULT_DB_NAME)


def _existing_store(db_path: str | None) -> str:
    """Return the store to read: ``db_path``, or the default when None.

    Raises:
        click.ClickException: If the file is missing or is not a SQLite
            database.
    """
    if db_path is None:
        db_path = default_db_path()
        if not Path(db_path).is_file():
            raise click.ClickException(
                f"Flow state database not found: {db_path} (the default for "
                "this folder; pass --db to read another store)"
            )
    elif not Path(db_path).is_file():
        raise click.ClickException(f"Flow state database not found: {db_path}")
    if not _is_sqlite(db_path):
        raise click.ClickException(f"Not a SQLite database: {db_path}")
    return db_path


def _query(db_path: str, sql: str, params: tuple[Any, ...]) -> list[tuple[Any, ...]]:
    """Run one query against the store over a read-only connection.

    Args:
        db_path: An existing SQLite store, as :func:`_existing_store` returns.
        sql: The query to run.
        params: Values bound to the query's placeholders.

    Returns:
        Every row the query returns.

    Raises:
        click.ClickException: If SQLite cannot open the store or run the query.
    """
    try:
        with closing(sqlite3.connect(_read_only_uri(db_path), uri=True)) as conn:
            return conn.execute(sql, params).fetchall()
    except sqlite3.Error as exc:
        raise click.ClickException(
            f"Unsupported flow state database {db_path}: {exc}"
        ) from exc


def load_flow_state(
    db_path: str | None, flow_uuid: str, record_id: int
) -> dict[str, Any] | None:
    """Load one persisted state of a flow, scoped to that flow's UUID.

    Args:
        db_path: SQLite file written by ``SQLiteFlowPersistence``, or None for
            the store a default ``SQLiteFlowPersistence()`` uses.
        flow_uuid: Unique identifier of the flow instance.
        record_id: Row id of the saved state in the ``flow_states`` table.
            This is not the flow's ``state.id``.

    Returns:
        The record with its storage kind, source, method name, timestamp and
        state, or None when the flow has no state with that row id.

    Raises:
        click.ClickException: If the file is missing, is not a SQLite database,
            has no readable ``flow_states`` table, or holds a state that is not
            a JSON object.
    """
    db_path = _existing_store(db_path)

    rows = _query(db_path, _SELECT_STATE, (record_id, flow_uuid))
    if not rows:
        return None

    row_id, row_uuid, method_name, timestamp, state_json = rows[0]
    try:
        state = json.loads(state_json)
    except (TypeError, ValueError) as exc:
        raise click.ClickException(
            f"Record {record_id} does not hold valid JSON: {exc}"
        ) from exc
    if not isinstance(state, dict):
        raise click.ClickException(f"Record {record_id} does not hold a JSON object.")

    return {
        "storage": STORAGE_KIND,
        "db": db_path,
        "flow_uuid": row_uuid,
        "record_id": row_id,
        "method_name": method_name,
        "timestamp": timestamp,
        "state": state,
    }


def _replace_non_finite(
    value: Any, path: str, replacements: list[tuple[str, str]]
) -> Any:
    """Copy a JSON payload, recording non-finite numbers replaced with null."""
    if isinstance(value, dict):
        sanitized = {}
        for key, item in value.items():
            if isinstance(key, str) and key.isidentifier():
                child_path = f"{path}.{key}" if path else key
            else:
                child_path = f"{path}[{json.dumps(key)}]"
            sanitized[key] = _replace_non_finite(item, child_path, replacements)
        return sanitized
    if isinstance(value, (list, tuple)):
        return [
            _replace_non_finite(item, f"{path}[{index}]", replacements)
            for index, item in enumerate(value)
        ]
    if isinstance(value, float) and not math.isfinite(value):
        token = (
            "NaN" if math.isnan(value) else ("-Infinity" if value < 0 else "Infinity")
        )
        replacements.append((path, token))
        return None
    return value


def _echo_flow_json(payload: dict[str, Any]) -> None:
    """Print a Flow state or diff as strict JSON."""
    replacements: list[tuple[str, str]] = []
    try:
        try:
            output = json.dumps(payload, indent=2, allow_nan=False)
        except ValueError:
            sanitized = _replace_non_finite(payload, "", replacements)
            if not replacements:
                raise
            output = json.dumps(sanitized, indent=2, allow_nan=False)
    except (ValueError, TypeError, RecursionError) as exc:
        click.echo(f"Error: Cannot write Flow JSON: {exc}", err=True)
        return
    click.echo(output)
    for path, token in replacements:
        click.echo(
            f"Warning: Replaced {token} at {path} with null in JSON output.", err=True
        )


def inspect_flow_state(
    db_path: str | None, flow_uuid: str, record_id: int, *, as_json: bool = False
) -> None:
    """Print one persisted state of a flow as text, or as JSON for scripts."""
    record = load_flow_state(db_path, flow_uuid, record_id)
    if record is None:
        raise click.ClickException(
            f"No state with record id {record_id} for flow {flow_uuid} in "
            f"{db_path or default_db_path()}"
        )

    if as_json:
        _echo_flow_json(record)
        return

    click.echo("Storage:   flow state history (flow_states), not a checkpoint")
    click.echo(f"Source:    {record['db']}")
    click.echo(f"Flow UUID: {record['flow_uuid']}")
    click.echo(f"Record:    {record['record_id']}")
    click.echo(f"Method:    {record['method_name']}")
    click.echo(f"Time:      {record['timestamp']}")
    click.echo("State:")
    click.echo(json.dumps(record["state"], indent=2))


def diff_flow_states(
    db_path: str | None,
    flow_uuid: str,
    before_id: int,
    after_id: int,
    *,
    as_json: bool = False,
) -> None:
    """Print what changed between two persisted states of one flow.

    Both states are read with :func:`load_flow_state`, so a record saved by
    another flow is reported as missing.
    """
    records: list[dict[str, Any]] = []
    for record_id in (before_id, after_id):
        record = load_flow_state(db_path, flow_uuid, record_id)
        if record is None:
            raise click.ClickException(
                f"No state with record id {record_id} for flow {flow_uuid} in "
                f"{db_path or default_db_path()}"
            )
        records.append(record)
    before, after = records
    diff = compare_flow_states(before["state"], after["state"])

    if as_json:
        summary_keys = ("record_id", "method_name", "timestamp")
        payload = {
            "storage": STORAGE_KIND,
            "db": before["db"],
            "flow_uuid": flow_uuid,
            "before": {key: before[key] for key in summary_keys},
            "after": {key: after[key] for key in summary_keys},
            **diff.to_dict(),
        }
        _echo_flow_json(payload)
        return

    click.echo("Storage:   flow state history (flow_states), not a checkpoint")
    click.echo(f"Source:    {before['db']}")
    click.echo(f"Flow UUID: {flow_uuid}")
    for label, record in (("Before:", before), ("After:", after)):
        click.echo(
            f"{label:<11}record {record['record_id']}  "
            f"{record['method_name']}  {record['timestamp']}"
        )
    click.echo()
    click.echo(diff.render_text())


def list_flow_states(
    db_path: str | None,
    flow_uuid: str,
    *,
    limit: int = DEFAULT_HISTORY_LIMIT,
    offset: int = 0,
) -> dict[str, Any]:
    """List the persisted states of a flow, oldest first, without their state.

    Returns the rows ``SQLiteFlowPersistence.list_state_history`` returns for
    the same ``limit`` and ``offset``, read through the same read-only opener
    as :func:`load_flow_state`.

    Args:
        db_path: SQLite file written by ``SQLiteFlowPersistence``, or None for
            the store a default ``SQLiteFlowPersistence()`` uses.
        flow_uuid: Unique identifier of the flow instance.
        limit: Maximum number of states to list, from 1 to
            ``MAX_HISTORY_LIMIT``.
        offset: Number of states to skip, oldest first.

    Returns:
        The storage kind, source, flow UUID, ``limit``, ``offset`` and the
        ``records``, each with its record id, method name and timestamp. A flow
        with no saved states has no records. Timestamps are ISO 8601 in UTC.

    Raises:
        click.ClickException: If the file is missing, is not a SQLite database,
            has no readable ``flow_states`` table, or holds an invalid
            timestamp.
    """
    db_path = _existing_store(db_path)

    rows = _query(db_path, _SELECT_HISTORY, (flow_uuid, limit, offset))

    return {
        "storage": STORAGE_KIND,
        "db": db_path,
        "flow_uuid": flow_uuid,
        "limit": limit,
        "offset": offset,
        "records": [
            {
                "record_id": row_id,
                "method_name": method_name,
                "timestamp": _utc_timestamp(row_id, timestamp),
            }
            for row_id, method_name, timestamp in rows
        ],
    }


def show_flow_states(
    db_path: str | None,
    flow_uuid: str,
    *,
    limit: int = DEFAULT_HISTORY_LIMIT,
    offset: int = 0,
    as_json: bool = False,
) -> None:
    """Print the persisted states of a flow as a table, or as JSON for scripts."""
    listing = list_flow_states(db_path, flow_uuid, limit=limit, offset=offset)

    if as_json:
        click.echo(json.dumps(listing, indent=2))
        return

    records = listing["records"]
    click.echo("Storage:   flow state history (flow_states), not a checkpoint")
    click.echo(f"Source:    {listing['db']}")
    click.echo(f"Flow UUID: {flow_uuid}")
    if not records:
        if offset:
            click.echo(f"No saved states after the first {offset}.")
        else:
            click.echo("No saved states for this flow.")
        return

    click.echo(f"States:    {len(records)} shown (offset {offset}, limit {limit})")
    click.echo()
    id_width = max(len("Record"), *(len(str(r["record_id"])) for r in records))
    method_width = max(len("Method"), *(len(r["method_name"]) for r in records))
    click.echo(f"{'Record':>{id_width}}  {'Method':<{method_width}}  Time")
    for record in records:
        click.echo(
            f"{record['record_id']:>{id_width}}  "
            f"{record['method_name']:<{method_width}}  {record['timestamp']}"
        )
    click.echo()
    if len(records) == limit:
        click.echo(
            f"More may follow: pass --offset {offset + limit} for the next page."
        )
    click.echo(f"Show one: crewai flow state {flow_uuid} RECORD_ID")
