"""Shared fixtures for the whole test suite.

Goal: hermetic — no test may depend on the developer's real .env (live
keys, LAN LLM endpoint) or reach the network.
"""

from __future__ import annotations

import os
import sys

import pytest

# Ensure the package root is importable (same pattern as the test files).
sys.path.insert(0, os.path.dirname(__file__) + "/..")

from config.settings import config  # noqa: E402


@pytest.fixture(autouse=True)
def dead_local_endpoint(monkeypatch):
    """Pin the local LLM endpoint to a dead loopback port.

    The effective-config banner probes LOCAL_BASE_URL (GET /models) to
    warn before a session that would otherwise degrade silently. Port 9
    on loopback refuses instantly, so the probe fails fast and
    deterministically — no external network, no dependence on whether
    the developer's local LLM server happens to be up.
    """
    monkeypatch.setattr(config, "local_base_url", "http://127.0.0.1:9/v1")


@pytest.fixture(autouse=True)
def isolated_audit_log(tmp_path, monkeypatch):
    """Redirect the JSONL audit log to a per-test tmp file.

    Production data/audit.jsonl must reflect real runs only — any test
    that drives a decision node (planning, search, verification,
    consolidation, curation, guard) would otherwise append test events
    to it.  The one-time audit-failure warning flag is reset per test so
    fail-safe behavior stays observable everywhere.
    """
    import utils.audit as audit_mod

    monkeypatch.setenv("RESEARCH_AUDIT_PATH", str(tmp_path / "audit.jsonl"))
    monkeypatch.setattr(audit_mod, "_warned", False)
