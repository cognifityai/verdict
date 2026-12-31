"""Bounded normalized Agent Run queries shared by dashboard views."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping

from verdict.dashboard.local_history_page import verified_local_positions
from verdict.dashboard.query import QuerySession
from verdict.evidence import AgentRunBundle
from verdict.local_source_revision import LocalSourceRevision, revision_from_row
from verdict.normalized_evidence import bundle_from_normalized_rows
from verdict.redaction import redact_structure

_TABLES = ("import_sources", "agent_runs", "agent_turns", "agent_events")
_MAX_FOLLOWUP_TEXT_CHARACTERS = 65_536


def local_revisions(
    session: QuerySession, tenant_id: str, run_ids: tuple[str, ...],
) -> dict[str, LocalSourceRevision | None]:
    """Read source coverage in the same dashboard transaction as run evidence."""
    if not run_ids or "local_full_bytes" not in session.columns("import_sources"):
        return {}
    placeholders = ",".join("?" for _ in run_ids)
    rows = session.execute(
        "SELECT r.run_id,s.local_full_bytes,s.local_full_sha256,"
        "s.local_prefix_bytes,s.local_prefix_sha256,s.local_partial_line,"
        "s.local_source_turn_count,s.local_source_event_count,"
        "s.local_v1_turn_count,s.local_v1_event_count,"
        "s.local_min_turn_at,s.local_max_turn_at "
        "FROM agent_runs r JOIN import_sources s ON "
        "s.tenant_id=r.tenant_id AND s.source_session_id=r.source_session_id "
        "WHERE r.tenant_id=? AND r.run_id IN (" + placeholders + ")",  # nosec B608
        (tenant_id, *run_ids),
    )
    return {str(row["run_id"]): revision_from_row(row) for row in rows}


def first_capture_limit_sequence(
    session: QuerySession, tenant_id: str, run_id: str,
) -> int | None:
    """Return where the first omitted source-event range begins for a run."""
    row = session.execute(
        "SELECT MIN(t.sequence) AS sequence FROM agent_events e "
        "JOIN agent_turns t ON t.tenant_id=e.tenant_id AND t.run_id=e.run_id "
        "AND t.turn_id=e.turn_id WHERE e.tenant_id=? AND e.run_id=? "
        "AND e.provenance='verdict:capture_limit'",
        (tenant_id, run_id),
    ).fetchone()
    return int(row["sequence"]) if row is not None and row["sequence"] is not None else None


def session_run_ids(
    session: QuerySession, tenant_id: str, source_kind: str, session_id: str,
    *, limit: int,
) -> tuple[tuple[str, ...], int]:
    """Resolve the exact source-qualified session, including runs with no turns."""
    if not available(session):
        return (), 0
    rows = list(session.execute(
        """SELECT r.run_id FROM agent_runs r JOIN import_sources s
           ON s.tenant_id=r.tenant_id AND s.source_session_id=r.source_session_id
           WHERE r.tenant_id=? AND s.source_kind=?
             AND COALESCE(NULLIF(r.session_id,''),r.source_session_id)=?
           ORDER BY r.started_at,r.run_id LIMIT ?""",
        (tenant_id, source_kind, session_id, limit + 1),
    ))
    return tuple(str(row["run_id"]) for row in rows[:limit]), len(rows)


def available(session: QuerySession) -> bool:
    return all(session.table_exists(table) for table in _TABLES)


def _run_group_filter(source_kind: str | None, agent_name: str | None) -> tuple[str, tuple[str, ...]]:
    conditions = []
    values = []
    if source_kind is not None:
        conditions.append(" AND s.source_kind=?")
        values.append(source_kind)
    if agent_name is not None:
        conditions.append(" AND COALESCE(NULLIF(TRIM(r.agent_name),''),'Unnamed agent')=?")
        values.append(agent_name)
    return "".join(conditions), tuple(values)


def count_runs(session: QuerySession, tenant_id: str, *, source_kind: str | None = None,
               agent_name: str | None = None) -> int:
    if not available(session):
        return 0
    if source_kind is None and agent_name is None:
        row = session.execute(
            "SELECT COUNT(*) AS count FROM agent_runs WHERE tenant_id=?",
            (tenant_id,),
        ).fetchone()
    else:
        extra, values = _run_group_filter(source_kind, agent_name)
        row = session.execute(
            """SELECT COUNT(*) AS count FROM agent_runs r JOIN import_sources s
               ON s.tenant_id=r.tenant_id AND s.source_session_id=r.source_session_id
               WHERE r.tenant_id=?""" + extra,
            (tenant_id, *values),
        ).fetchone()
    return int(row["count"] if row else 0)


def recent_followups(session: QuerySession, tenant_id: str, *, limit: int, offset: int) -> dict:
    """List answered prior Turns followed by an ended recorded request in the same run."""
    if not available(session):
        return {"followups": [], "page": {"shown": 0, "limit": limit, "hasMore": False}}
    rows = list(session.execute(
        """SELECT t.run_id,t.turn_id,p.turn_id AS prior_turn_id,t.started_at,
                  t.user_request_redacted AS request_text,
                  p.final_response_redacted AS prior_response_text,
                  r.agent_name,s.source_kind
           FROM agent_turns t JOIN agent_turns p ON
             p.tenant_id=t.tenant_id AND p.run_id=t.run_id
             AND p.sequence=t.sequence-1
           JOIN agent_runs r ON r.tenant_id=t.tenant_id AND r.run_id=t.run_id
           JOIN import_sources s ON s.tenant_id=r.tenant_id
             AND s.source_session_id=r.source_session_id
           WHERE t.tenant_id=? AND p.request_state='present'
             AND p.response_state='present' AND t.request_state='present'
             AND p.ended_at IS NOT NULL AND t.ended_at IS NOT NULL
             AND NOT p.request_truncated AND NOT p.response_truncated
             AND NOT t.request_truncated
             AND p.user_request_redacted IS NOT NULL
             AND p.final_response_redacted IS NOT NULL
             AND t.user_request_redacted IS NOT NULL
             AND LENGTH(p.user_request_redacted)<=65536
             AND LENGTH(p.final_response_redacted)<=65536
             AND LENGTH(t.user_request_redacted)<=65536
           ORDER BY t.started_at DESC,t.run_id DESC,t.turn_id DESC
           LIMIT ? OFFSET ?""",
        (tenant_id, limit + 1, offset),
    ))
    visible = rows[:limit]
    return {
        "followups": [{
            "runId": row["run_id"], "turnId": row["turn_id"],
            "priorTurnId": row["prior_turn_id"],
            "sourceKind": row["source_kind"], "agentName": row["agent_name"] or None,
            "startedAt": row["started_at"],
            "requestExcerpt": _safe_followup_excerpt(row["request_text"]),
            "priorResponseExcerpt": _safe_followup_excerpt(row["prior_response_text"]),
        } for row in visible],
        "page": {"shown": len(visible), "limit": limit, "hasMore": len(rows) > limit},
    }


def _safe_followup_excerpt(value: str) -> str:
    """Inspect the whole bounded text so a secret cannot straddle 160 chars."""
    if not isinstance(value, str) or len(value) > _MAX_FOLLOWUP_TEXT_CHARACTERS:
        raise ValueError("follow-up text exceeds preview limit")
    safe = redact_structure(value)
    if not isinstance(safe, str):
        raise ValueError("follow-up excerpt unavailable")
    return safe[:160]


def followup_pair(
    session: QuerySession, tenant_id: str, run_id: str, turn_id: str,
) -> dict[str, str]:
    """Read one complete adjacent text pair for an operator review."""
    if not available(session):
        raise KeyError(turn_id)
    selected = session.execute(
        "SELECT 1 FROM agent_turns WHERE tenant_id=? AND run_id=? AND turn_id=?",
        (tenant_id, run_id, turn_id),
    ).fetchone()
    if selected is None:
        raise KeyError(turn_id)
    row = session.execute(
        """SELECT p.turn_id AS prior_turn_id,
                  p.user_request_redacted AS prior_request,
                  p.final_response_redacted AS prior_answer,
                  t.user_request_redacted AS later_request
           FROM agent_turns t JOIN agent_turns p ON
             p.tenant_id=t.tenant_id AND p.run_id=t.run_id
             AND p.sequence=t.sequence-1
           WHERE t.tenant_id=? AND t.run_id=? AND t.turn_id=?
             AND p.request_state='present' AND p.response_state='present'
             AND t.request_state='present'
             AND p.ended_at IS NOT NULL AND t.ended_at IS NOT NULL
             AND NOT p.request_truncated AND NOT p.response_truncated
             AND NOT t.request_truncated
             AND p.user_request_redacted IS NOT NULL
             AND p.final_response_redacted IS NOT NULL
             AND t.user_request_redacted IS NOT NULL
             AND LENGTH(p.user_request_redacted)<=65536
             AND LENGTH(p.final_response_redacted)<=65536
             AND LENGTH(t.user_request_redacted)<=65536""",
        (tenant_id, run_id, turn_id),
    ).fetchone()
    if row is None:
        raise ValueError("complete adjacent text unavailable")
    return {key: str(value) for key, value in row.items()}


def list_run_rows(
    session: QuerySession, tenant_id: str, *, limit: int, offset: int = 0,
    run_ids: tuple[str, ...] | None = None, source_kind: str | None = None,
    agent_name: str | None = None,
) -> list[dict]:
    """Read page metadata and child counts without loading event content."""
    where = "r.tenant_id=?"
    params: tuple = (tenant_id,)
    if run_ids is not None:
        placeholders = ",".join("?" for _ in run_ids)
        where += f" AND r.run_id IN ({placeholders})"  # nosec B608
        params += run_ids
    else:
        extra, values = _run_group_filter(source_kind, agent_name)
        where += extra
        params += values
        params += (limit, offset)
    pagination = "" if run_ids is not None else " LIMIT ? OFFSET ?"
    rows = session.execute(
        """SELECT r.run_id,r.started_at,r.status,r.agent_name,s.source_kind,
                  (SELECT COUNT(*) FROM agent_turns t
                   WHERE t.tenant_id=r.tenant_id AND t.run_id=r.run_id) AS turn_count,
                  (SELECT COUNT(*) FROM agent_events e
                   WHERE e.tenant_id=r.tenant_id AND e.run_id=r.run_id) AS event_count
           FROM agent_runs r JOIN import_sources s
             ON s.tenant_id=r.tenant_id AND s.source_session_id=r.source_session_id
           WHERE """ + where + " ORDER BY r.started_at DESC,r.run_id DESC" + pagination,  # nosec B608
        params,
    )
    return [
        {
            "runId": str(row["run_id"]), "sourceKind": row["source_kind"],
            "startedAt": row["started_at"], "status": row["status"],
            "agentName": row["agent_name"] or None,
            "turnCount": int(row["turn_count"]), "eventCount": int(row["event_count"]),
        }
        for row in rows
    ]


def load_bundles(
    session: QuerySession,
    tenant_id: str,
    *,
    limit: int,
    run_ids: tuple[str, ...] | None = None,
    oldest_first: bool = False,
    offset: int = 0,
) -> list[AgentRunBundle]:
    """Load a bounded run slice in four queries, independent of run count."""
    if not available(session):
        return []
    direction = "ASC" if oldest_first else "DESC"
    if run_ids is None:
        run_rows = list(
            session.execute(
                """SELECT r.*,
                      s.source_kind,
                      s.source_locator_hash,
                      s.started_at AS source_started_at,
                      s.observed_at AS source_observed_at,
                      s.ended_at AS source_ended_at
               FROM agent_runs r
               JOIN import_sources s
                 ON s.tenant_id=r.tenant_id
                AND s.source_session_id=r.source_session_id
               WHERE r.tenant_id=?
               ORDER BY r.started_at """
                + direction
                + ",r.run_id "
                + direction
                + " LIMIT ? OFFSET ?",
                (tenant_id, limit, offset),
            )
        )
    else:
        placeholders = ",".join("?" for _ in run_ids)
        run_rows = list(
            session.execute(
                """SELECT r.*,
                      s.source_kind,
                      s.source_locator_hash,
                      s.started_at AS source_started_at,
                      s.observed_at AS source_observed_at,
                      s.ended_at AS source_ended_at
               FROM agent_runs r
               JOIN import_sources s
                 ON s.tenant_id=r.tenant_id
                AND s.source_session_id=r.source_session_id
               WHERE r.tenant_id=? AND r.run_id IN ("""
                + placeholders
                + ") ORDER BY r.started_at "
                + direction
                + ",r.run_id "
                + direction,  # nosec B608 -- placeholders are generated, never user text
                (tenant_id, *run_ids),
            )
        )
    selected = tuple(str(row["run_id"]) for row in run_rows)
    if not selected:
        return []
    placeholders = ",".join("?" for _ in selected)
    child_params = (tenant_id, *selected)
    turn_rows = list(
        session.execute(
            "SELECT * FROM agent_turns WHERE tenant_id=? AND run_id IN ("
            + placeholders
            + ") ORDER BY run_id,sequence,turn_id",  # nosec B608
            child_params,
        )
    )
    event_rows = list(
        session.execute(
            "SELECT * FROM agent_events WHERE tenant_id=? AND run_id IN ("
            + placeholders
            + ") ORDER BY run_id,turn_id,sequence,event_id",  # nosec B608
            child_params,
        )
    )
    turns_by_run: dict[str, list[Mapping[str, object]]] = {}
    for row in turn_rows:
        turns_by_run.setdefault(str(row["run_id"]), []).append(row)
    events_by_run: dict[str, list[Mapping[str, object]]] = {}
    for row in event_rows:
        events_by_run.setdefault(str(row["run_id"]), []).append(row)
    bundles = []
    for row in run_rows:
        run_id = str(row["run_id"])
        source = {
            "tenant_id": row["tenant_id"],
            "source_session_id": row["source_session_id"],
            "source_kind": row["source_kind"],
            "source_locator_hash": row["source_locator_hash"],
            "started_at": row["source_started_at"],
            "observed_at": row["source_observed_at"],
            "ended_at": row["source_ended_at"],
        }
        bundles.append(
            bundle_from_normalized_rows(
                source,
                row,
                turns_by_run.get(run_id, ()),
                events_by_run.get(run_id, ()),
            )
        )
    return bundles


def iter_bundles(
    session: QuerySession,
    tenant_id: str,
    *,
    limit: int,
    page_size: int = 100,
) -> Iterable[AgentRunBundle]:
    """Yield a large scan without materializing every selected run at once."""
    for offset in range(0, limit, page_size):
        page = load_bundles(
            session,
            tenant_id,
            limit=min(page_size, limit - offset),
            oldest_first=True,
            offset=offset,
        )
        yield from page
        if len(page) < page_size:
            return


def iter_capture_snapshots(
    session: QuerySession, tenant_id: str, *, limit: int, page_size: int = 100,
) -> Iterable[tuple[AgentRunBundle, LocalSourceRevision | None]]:
    """Stream bounded bundles with coverage from each matching query page."""
    for offset in range(0, limit, page_size):
        page = load_bundles(
            session, tenant_id, limit=min(page_size, limit - offset),
            oldest_first=True, offset=offset,
        )
        revisions = local_revisions(
            session, tenant_id, tuple(bundle.run.run_id for bundle in page),
        )
        for bundle in page:
            yield bundle, revisions.get(bundle.run.run_id)
        if len(page) < page_size:
            return


def load_run_page(
    session: QuerySession,
    tenant_id: str,
    run_id: str,
    *,
    event_limit: int,
    event_offset: int,
    turn_limit: int,
    turn_offset: int,
    event_id: str | None,
    turn_id: str | None = None,
) -> dict[str, object] | None:
    """Read one run and bounded child pages without constructing a whole bundle."""
    if not available(session):
        return None
    run = session.execute(
        """SELECT r.*,s.source_kind
           FROM agent_runs r JOIN import_sources s
             ON s.tenant_id=r.tenant_id
            AND s.source_session_id=r.source_session_id
           WHERE r.tenant_id=? AND r.run_id=?""",
        (tenant_id, run_id),
    ).fetchone()
    if run is None:
        return None
    event_count = session.execute(
        "SELECT COUNT(*) AS count FROM agent_events WHERE tenant_id=? AND run_id=?",
        (tenant_id, run_id),
    ).fetchone()
    turn_count = session.execute(
        "SELECT COUNT(*) AS count FROM agent_turns WHERE tenant_id=? AND run_id=?",
        (tenant_id, run_id),
    ).fetchone()
    producer_count = session.execute(
        "SELECT COUNT(DISTINCT producer_id) AS count FROM agent_events "
        "WHERE tenant_id=? AND run_id=? AND producer_id<>''",
        (tenant_id, run_id),
    ).fetchone()
    resolved_offset = event_offset
    order = "occurred_at,producer_id,COALESCE(producer_sequence,sequence),event_id"
    if event_id is not None:
        focused = session.execute(
            "SELECT ordinal FROM (SELECT event_id,ROW_NUMBER() OVER (ORDER BY "
            + order
            + ")-1 AS ordinal FROM agent_events WHERE tenant_id=? AND run_id=?) page "
            "WHERE event_id=?",  # nosec B608 -- order is a fixed schema expression
            (tenant_id, run_id, event_id),
        ).fetchone()
        if focused is None:
            raise KeyError(event_id)
        resolved_offset = (int(focused["ordinal"]) // event_limit) * event_limit
    events = list(session.execute(
        "SELECT * FROM agent_events WHERE tenant_id=? AND run_id=? ORDER BY "
        + order
        + " LIMIT ? OFFSET ?",  # nosec B608 -- order is a fixed schema expression
        (tenant_id, run_id, event_limit, resolved_offset),
    ))
    prefix = int(turn_count["count"] if turn_count else 0)
    revision = local_revisions(session, tenant_id, (run_id,)).get(run_id)
    source_turns = revision.source_turn_count if revision else None
    available_turns = prefix
    if source_turns is not None and source_turns > prefix:
        try:
            verified_local_positions(session, tenant_id, run_id)
        except (KeyError, ValueError, RuntimeError):
            # A partial or inconsistent projection cannot extend the browser.
            pass
        else:
            available_turns = source_turns
    resolved_turn_offset = turn_offset
    if turn_id is not None:
        focused_turn = session.execute(
            "SELECT ordinal FROM (SELECT turn_id,ROW_NUMBER() OVER "
            "(ORDER BY sequence,turn_id)-1 AS ordinal FROM agent_turns "
            "WHERE tenant_id=? AND run_id=?) page WHERE turn_id=?",
            (tenant_id, run_id, turn_id),
        ).fetchone()
        if focused_turn is None and available_turns > prefix:
            focused_turn = session.execute(
                "SELECT sequence AS ordinal FROM local_tail_turn_facts "
                "WHERE tenant_id=? AND run_id=? AND turn_id=?",
                (tenant_id, run_id, turn_id),
            ).fetchone()
        if focused_turn is None:
            raise KeyError(turn_id)
        resolved_turn_offset = (int(focused_turn["ordinal"]) // turn_limit) * turn_limit
    turns = list(session.execute(
        """SELECT * FROM agent_turns WHERE tenant_id=? AND run_id=?
           ORDER BY sequence,turn_id LIMIT ? OFFSET ?""",
        (tenant_id, run_id, turn_limit, resolved_turn_offset),
    ))
    start = max(prefix, resolved_turn_offset)
    end = min(available_turns, resolved_turn_offset + turn_limit)
    if start < end:
        turns.extend(json.loads(row["payload_json"]) for row in session.execute(
            "SELECT payload_json FROM local_tail_turn_facts WHERE tenant_id=? AND run_id=? "
            "AND sequence>=? AND sequence<? ORDER BY sequence",
            (tenant_id, run_id, start, end),
        ))
    return {
        "run": run,
        "events": events,
        "turns": turns,
        "eventCount": int(event_count["count"] if event_count else 0),
        "turnCount": available_turns,
        "prefixTurns": prefix,
        "revision": revision,
        "producerCount": int(producer_count["count"] if producer_count else 0),
        "eventOffset": resolved_offset,
        "turnOffset": resolved_turn_offset,
    }


def source_metadata(session: QuerySession, tenant_id: str) -> dict[str, object]:
    if not available(session):
        return {
            "available": 0,
            "sources": [],
            "sourcesTruncated": False,
            "agents": [],
            "agentsTruncated": False,
            "lastCapturedAt": None,
            "lastStoredAt": None,
        }
    available_runs = count_runs(session, tenant_id)
    rows = session.execute(
        """SELECT s.source_kind,COUNT(*) AS count
           FROM agent_runs r JOIN import_sources s
             ON s.tenant_id=r.tenant_id
            AND s.source_session_id=r.source_session_id
           WHERE r.tenant_id=?
           GROUP BY s.source_kind ORDER BY s.source_kind LIMIT 16""",
        (tenant_id,),
    )
    sources = [{"sourceKind": row["source_kind"], "runs": int(row["count"])} for row in rows]
    agent_rows = list(session.execute(
        """SELECT COALESCE(NULLIF(TRIM(agent_name),''),'Unnamed agent') AS agent_name,
                  COUNT(*) AS count
           FROM agent_runs WHERE tenant_id=?
           GROUP BY COALESCE(NULLIF(TRIM(agent_name),''),'Unnamed agent')
           ORDER BY count DESC,agent_name LIMIT 17""",
        (tenant_id,),
    )) if "agent_name" in session.columns("agent_runs") else []
    agents = [{"agentName": row["agent_name"], "runs": int(row["count"])}
              for row in agent_rows[:16]]
    source_count = session.execute(
        """SELECT COUNT(DISTINCT s.source_kind) AS count
           FROM agent_runs r JOIN import_sources s
             ON s.tenant_id=r.tenant_id
            AND s.source_session_id=r.source_session_id
           WHERE r.tenant_id=?""",
        (tenant_id,),
    ).fetchone()
    latest = session.execute(
        "SELECT MAX(started_at) AS newest_started_at"
        + (",MAX(updated_at) AS newest_stored_at" if "updated_at" in session.columns("agent_runs")
           else "") + " FROM agent_runs WHERE tenant_id=?",
        (tenant_id,),
    ).fetchone()
    newest = latest["newest_started_at"] if latest else None
    stored = latest.get("newest_stored_at") if latest else None
    if hasattr(newest, "isoformat"):
        newest = newest.isoformat()
    if hasattr(stored, "isoformat"):
        stored = stored.isoformat()
    return {
        "available": available_runs,
        "sources": sources,
        "sourcesTruncated": int(source_count["count"] if source_count else 0) > len(sources),
        "agents": agents,
        "agentsTruncated": len(agent_rows) > len(agents),
        "lastCapturedAt": newest,
        "lastStoredAt": stored,
    }
