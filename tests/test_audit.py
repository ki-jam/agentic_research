"""
Tests for the JSONL audit log (utils/audit.py) and its graph wiring.

Unit tests cover the module itself: line shape, path resolution
(RESEARCH_AUDIT_PATH override, base_dir default), append semantics, and
the fail-safe guarantee (a logging failure never raises, warns once).

The E2E test drives a complete mock session through main() — same recipe
as test_cli.TestEndToEnd (scripted LLM, mocked search, base_dir → tmp_path)
— and asserts the full decision chain lands in tmp_path/audit.jsonl, in
order.  The guard is forced into its fail-open path deterministically
(monkeypatched _ensure_model), so the chain includes guard_unavailable
without any network access or model load.
"""

from __future__ import annotations

import builtins
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(__file__) + "/..")

import run as run_mod  # noqa: E402
from test_nodes import MockLLM, _mock_search  # noqa: E402
from utils import audit  # noqa: E402


# ── Fixtures & helpers ──────────────────────────────────────────────


@pytest.fixture(autouse=True)
def fresh_test_db():
    """Same DB isolation as test_cli: RESEARCH_DB_PATH → knowledge_test.db."""
    import db.engine as engine_mod

    db_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    test_db = os.path.join(db_dir, "knowledge_test.db")

    os.environ["RESEARCH_DB_PATH"] = test_db
    if os.path.exists(test_db):
        os.remove(test_db)
    engine_mod.init_db()

    yield

    if os.path.exists(test_db):
        os.remove(test_db)
    os.environ.pop("RESEARCH_DB_PATH", None)


@pytest.fixture
def audit_file(tmp_path, monkeypatch):
    """Point the audit log at a tmp file; reset the one-time warning flag."""
    path = tmp_path / "audit.jsonl"
    monkeypatch.setenv("RESEARCH_AUDIT_PATH", str(path))
    audit._warned = False
    yield path
    audit._warned = False


def _events(path) -> list[dict]:
    """Parse a JSONL audit file into a list of records (missing → [])."""
    if not os.path.exists(str(path)):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _script_input(monkeypatch, script: list[str]) -> None:
    """Feed scripted lines to input(); EOF once the script is exhausted."""
    it = iter(script)

    def fake_input(prompt=""):
        try:
            return next(it)
        except StopIteration:
            raise EOFError

    monkeypatch.setattr(builtins, "input", fake_input)


# ── Module unit tests ────────────────────────────────────────────────


class TestAuditModule:
    def test_log_event_writes_single_json_line(self, audit_file):
        audit.log_event("plan_created", "plan_x", query="q", questions=3)
        events = _events(audit_file)
        assert len(events) == 1
        rec = events[0]
        assert rec["event"] == "plan_created"
        assert rec["plan_id"] == "plan_x"
        assert rec["query"] == "q"
        assert rec["questions"] == 3
        assert "T" in rec["ts"]  # ISO 8601 timestamp

    def test_events_append_in_order(self, audit_file):
        audit.log_event("a", "p1", x=1)
        audit.log_event("b", "p2", x=2)
        events = _events(audit_file)
        assert [e["event"] for e in events] == ["a", "b"]

    def test_empty_plan_id_serializes_as_null(self, audit_file):
        audit.log_event("session_cost", "", calls=3)
        assert _events(audit_file)[0]["plan_id"] is None

    def test_default_path_is_base_dir_audit_jsonl(self, tmp_path, monkeypatch):
        from config.settings import paths_config

        monkeypatch.delenv("RESEARCH_AUDIT_PATH", raising=False)
        # Nested base dir that does not exist yet — log_event must create it.
        monkeypatch.setattr(paths_config, "base_dir", str(tmp_path / "sub"))
        audit.log_event("route_decided", "p", route="human_review")
        events = _events(tmp_path / "sub" / "audit.jsonl")
        assert events[0]["route"] == "human_review"

    def test_env_override_wins_over_base_dir(self, tmp_path, monkeypatch):
        from config.settings import paths_config

        monkeypatch.setattr(paths_config, "base_dir", str(tmp_path / "base"))
        monkeypatch.setenv("RESEARCH_AUDIT_PATH", str(tmp_path / "custom.jsonl"))
        assert audit.audit_path() == str(tmp_path / "custom.jsonl")

    def test_fail_safe_when_path_unwritable(self, tmp_path, monkeypatch, capsys):
        # A regular file where the log's directory should be → makedirs fails.
        blocker = tmp_path / "blocker"
        blocker.write_text("x")
        monkeypatch.setenv("RESEARCH_AUDIT_PATH", str(blocker / "audit.jsonl"))
        audit._warned = False

        audit.log_event("boom")  # must not raise
        audit.log_event("boom-again")  # warning is printed only once

        err = capsys.readouterr().err
        assert err.count("[AUDIT]") == 1


# ── E2E: full session through main() ───────────────────────────────


class TestEndToEndAudit:
    def test_full_session_decision_chain(self, tmp_path, monkeypatch, capsys):
        """A complete mock session must emit the full decision chain."""
        from config import settings
        from config.settings import paths_config, search_config, workflow_config
        import nodes.search as search_mod
        import utils.promptguard as promptguard_mod

        monkeypatch.setattr(
            settings.LLMConfig,
            "get_chat_model",
            lambda self, model="", max_tokens=None, task="": MockLLM(),
        )
        monkeypatch.setattr(search_mod, "_search_exa", _mock_search)
        monkeypatch.setattr(search_mod, "_search_arxiv", lambda q: [])
        monkeypatch.setattr(search_config, "enable_citation_discovery", False)
        monkeypatch.setattr(workflow_config, "min_findings", 1)
        monkeypatch.setattr(workflow_config, "max_iterations", 10)
        monkeypatch.setattr(workflow_config, "review_every_n_iterations", 1)
        monkeypatch.setattr(paths_config, "base_dir", str(tmp_path))
        monkeypatch.delenv("RESEARCH_AUDIT_PATH", raising=False)

        # Deterministic guard failure: no network, no model load. The first
        # gate evaluation must emit a one-time guard_unavailable event.
        def _no_guard():
            raise OSError("gated (test)")

        monkeypatch.setattr(promptguard_mod, "_ensure_model", _no_guard)
        promptguard_mod._guard_warned = False

        MockLLM.prompts.clear()
        _script_input(monkeypatch, ["2"])  # numbered shortcut for "stop"

        run_mod.main(["ask", "what is an F1 visa"])

        events = _events(tmp_path / "audit.jsonl")
        assert [e["event"] for e in events] == [
            "plan_created",
            "question_selected",
            "guard_unavailable",
            "search_executed",
            "findings_extracted",
            "verdicts_deterministic",
            "verdicts_alignment",
            "route_decided",
            "review_command",
            "report_written",
            "session_cost",
        ]

        by_name = {e["event"]: e for e in events}
        plan_id = by_name["plan_created"]["plan_id"]
        assert plan_id.startswith("plan_")
        # Every plan-scoped event carries the same plan id (session_cost is
        # process-scoped and not tied to a single plan).
        for e in events:
            assert e["plan_id"] == plan_id or e["event"] == "session_cost"

        assert by_name["plan_created"]["query"] == "what is an F1 visa"
        assert by_name["plan_created"]["questions"] == 1  # short query
        assert by_name["search_executed"]["mode"] == "fresh"
        assert by_name["search_executed"]["results"] >= 1
        assert by_name["findings_extracted"]["findings"] == 1
        assert by_name["verdicts_deterministic"]["checked"] == 1
        assert by_name["verdicts_alignment"]["checked"] == 1
        assert by_name["verdicts_alignment"]["llm_calls"] == 1
        assert by_name["verdicts_alignment"]["skipped_already_checked"] == 0
        assert by_name["route_decided"]["route"] == "human_review"
        assert by_name["route_decided"]["iteration"] == 1
        assert by_name["review_command"]["command"] == "stop"
        assert by_name["report_written"]["report_id"].startswith("report_")
        assert "no_evidence" not in by_name["report_written"]
        # Mock responses carry no usage metadata, so call/token counts are
        # legitimately 0 here — assert shape, not values.
        assert isinstance(by_name["session_cost"]["calls"], int)
        assert isinstance(by_name["session_cost"]["per_task"], dict)
