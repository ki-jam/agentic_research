"""
Append-only JSONL audit log of graph decision events.

Each line is a self-contained JSON object:

    {"ts": "2026-12-08T12:00:00+01:00", "plan_id": "plan_ad1fdcd3",
     "event": "route_decided", "route": "manage_backlog", "iteration": 2}

Events are emitted at the graph's decision points — plan created, question
selected (or backlog exhausted), search executed, guard evaluated, verdicts
computed, route chosen, human review commands, report written, session cost.
The log answers "what did the agent decide, and why now" without re-reading
the whole DB; the DB remains the content store (the audit carries counts,
IDs and choices — never content bodies).

The log is append-only and fail-safe: a logging failure can never break a
research run (one warning, then it continues unlogged).

Path: $RESEARCH_AUDIT_PATH if set, else <base_dir>/audit.jsonl
(i.e. data/audit.jsonl).  Tests redirect it by pointing
paths_config.base_dir at a tmp dir (or setting the env var directly).

Query examples (jq):
    jq -c 'select(.event=="guard_evaluated" and .blocked>0)' data/audit.jsonl
    jq -r 'select(.plan_id=="plan_x") | [.ts, .event, .route // empty] | @tsv' data/audit.jsonl
    jq -c 'select(.event=="route_decided")' data/audit.jsonl
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime

# Printed once per process when the audit log itself cannot be written.
_warned = False


def audit_path() -> str:
    """Where the audit log lives (env override wins over base_dir)."""
    override = os.getenv("RESEARCH_AUDIT_PATH")
    if override:
        return override
    from config.settings import paths_config

    return os.path.join(paths_config.base_dir, "audit.jsonl")


def log_event(event: str, plan_id: str | None = None, **payload) -> None:
    """Append one decision event to the audit log.  Fail-safe: never raises.

    Args:
        event: Short snake_case event name (plan_created, question_selected,
            search_executed, guard_evaluated, guard_unavailable,
            findings_extracted, verdicts_deterministic, verdicts_alignment,
            route_decided, review_command, report_written, session_cost).
        plan_id: Plan the event belongs to; None for pre-plan or
            process-wide events (e.g. session_cost).
        **payload: Small decision-relevant fields only (counts, IDs, the
            choice made) — no content bodies.
    """
    global _warned
    try:
        record = {
            "ts": datetime.now().astimezone().isoformat(timespec="seconds"),
            "plan_id": plan_id or None,
            "event": event,
        }
        record.update(payload)
        path = audit_path()
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except Exception as e:
        if not _warned:
            _warned = True
            print(
                f"  [AUDIT] audit log unavailable "
                f"({type(e).__name__}: {str(e)[:80]}) — continuing without it",
                file=sys.stderr,
            )
