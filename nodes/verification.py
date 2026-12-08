"""
Verification nodes — validate findings against their source references.

This module provides two separate LangGraph nodes:

1. **verify_findings_node** — Deterministic reference validation.
   Checks that each finding's facts are actually supported by the raw
   source content (n-gram overlap, keyword matching, entity comparison).
   Fast, free, no circularity.  Runs on EVERY finding every iteration
   (it's free) and MERGES its verdicts into the existing _verification
   state — findings already LLM-verified keep their LLM fields.

2. **verify_alignment_node** — LLM-based counterfactual alignment.
   Asks: "If this reference didn't exist, would the finding still make
   sense?"  Catches subtle misattribution that deterministic checks
   miss.  Runs ONCE per finding: a successful check stamps the verdict
   with llm_checked, and later iterations skip stamped findings, so
   verification cost grows linearly with findings instead of with
   iterations × findings.

Both nodes run between extraction and consolidation. They never block
the pipeline — on any error, findings pass through for human review.
An LLM failure also leaves the finding UNSTAMPED, so the next
iteration retries it.
"""

from __future__ import annotations

from utils.audit import log_event
from utils.verifier import verify_findings, _verify_alignment_llm
from db.knowledge import get_plan_findings
from db.engine import get_db


# Verdict fields that belong to the LLM pass and must survive a
# deterministic re-check in a later iteration.
_LLM_FIELDS = ("aligned", "alignment_reason", "specific_to_reference", "llm_checked")


def _merge_verdict(prev: dict, fresh: dict) -> dict:
    """Merge a fresh deterministic verdict over a previous one.

    Deterministic fields (reference_valid, supported_ratio, ...) are
    refreshed from `fresh`; LLM fields from an earlier
    verify_alignment pass are preserved.  The flag is recomputed so a
    finding is flagged if EITHER check fails.
    """
    merged = dict(fresh)
    for key in _LLM_FIELDS:
        if key in prev:
            merged[key] = prev[key]
    merged["flagged"] = not merged.get("reference_valid", True) or not merged.get("aligned", True)
    return merged


# ── Node 1: Deterministic reference validation ─────────────────────


def verify_findings_node(state) -> dict:
    """Verify findings against their source references.

    Runs deterministic reference validation on the current plan's
    findings and MERGES the verdicts into the existing _verification
    state (a bare replace here would wipe the LLM verdicts from earlier
    iterations, forcing them to be re-verified).  On any error returns
    {} so the pipeline continues unimpeded.

    The verifier is a quality gate, not a blocking step — it flags
    questionable findings for the human review screen but never drops
    findings on its own.
    """
    plan_id = state.get("plan_ref")
    if not plan_id:
        return {}

    try:
        verdicts = verify_findings(plan_id)
        if verdicts:
            existing = dict(state.get("_verification") or {})
            for finding_id, verdict in verdicts.items():
                prev = existing.get(finding_id)
                existing[finding_id] = _merge_verdict(prev, verdict) if prev else verdict
            flagged = sum(1 for v in existing.values() if v.get("flagged"))
            total = len(existing)
            print(f"  [VERIFIER] Checked {total} findings, {flagged} flagged for review")
            log_event(
                "verdicts_deterministic",
                plan_id,
                checked=total,
                flagged=flagged,
                flagged_ids=[fid for fid, v in existing.items() if v.get("flagged")],
            )
            return {"_verification": existing}
    except Exception as e:
        # Verification must never block the pipeline
        print(f"  [VERIFIER] Skipped ({type(e).__name__}: {str(e)[:120]})")

    return {}


# ── Node 2: LLM counterfactual alignment ───────────────────────────


def verify_alignment_node(state) -> dict:
    """Run LLM-based counterfactual alignment on findings.

    For each finding, asks the model: "If this reference didn't exist,
    would the finding still make sense?"  The verdict is merged into
    the existing _verification state (updating the 'aligned' and
    'alignment_reason' fields).

    Verify-once: findings already stamped llm_checked by an earlier
    iteration are carried through unchanged — no repeated LLM calls.

    On any error (LLM down, network failure, bad JSON) the finding
    passes through WITHOUT the llm_checked stamp, so the next iteration
    retries it; the pipeline never blocks.
    """
    plan_id = state.get("plan_ref")
    if not plan_id:
        return {}

    existing = state.get("_verification", {})
    findings = get_plan_findings(plan_id)

    if not findings:
        return {}

    aligned_verdicts: dict[str, dict] = {}
    llm_calls = 0  # LLM checks actually attempted this pass
    skipped = 0  # findings carried over (already llm_checked)

    for finding in findings:
        finding_id = finding["id"]
        raw_result_id = finding.get("raw_result_id")
        facts = finding.get("facts", [])
        summary = finding.get("summary", "")
        prev = existing.get(finding_id, {})

        # Verify-once: an LLM verdict from an earlier iteration stands.
        if prev.get("llm_checked"):
            aligned_verdicts[finding_id] = prev
            skipped += 1
            continue

        # Skip findings without a source
        if not raw_result_id:
            aligned_verdicts[finding_id] = {
                "reference_valid": prev.get("reference_valid", True),
                "aligned": True,
                "alignment_reason": "No raw result ID",
                "specific_to_reference": None,
                "confidence": "low",
                "flagged": prev.get("flagged", False),
            }
            continue

        # Fetch the raw content
        with get_db() as conn:
            row = conn.execute(
                "SELECT content, query FROM raw_results WHERE id = ?",
                (raw_result_id,),
            ).fetchone()

        if not row:
            aligned_verdicts[finding_id] = {
                "reference_valid": prev.get("reference_valid", True),
                "aligned": True,
                "alignment_reason": "Raw result not found",
                "specific_to_reference": None,
                "confidence": "low",
                "flagged": prev.get("flagged", False),
            }
            continue

        raw_content = row["content"]
        question = row["query"]

        try:
            llm_calls += 1
            result = _verify_alignment_llm(raw_content, facts, summary, question)

            # Merge into existing verdicts
            ref_valid = prev.get("reference_valid", True)

            aligned_verdicts[finding_id] = {
                "reference_valid": ref_valid,
                "aligned": result.get("aligned", True),
                "alignment_reason": result.get("alignment_reason", ""),
                "specific_to_reference": result.get("specific_to_reference"),
                "confidence": result.get("confidence", "low"),
                "llm_checked": True,
                # Flag if either check fails
                "flagged": not ref_valid or not result.get("aligned", True),
            }
        except Exception as e:
            # On error, pass through WITHOUT llm_checked — the next
            # iteration retries this finding. Never block the pipeline.
            print(f"  [ALIGNMENT] Skipped finding {finding_id} ({type(e).__name__}: {str(e)[:80]})")
            aligned_verdicts[finding_id] = {
                "reference_valid": prev.get("reference_valid", True),
                "aligned": True,
                "alignment_reason": f"Verification skipped ({type(e).__name__})",
                "specific_to_reference": None,
                "confidence": "low",
                "flagged": prev.get("flagged", False),
            }

    if aligned_verdicts:
        flagged = sum(1 for v in aligned_verdicts.values() if v.get("flagged"))
        total = len(aligned_verdicts)
        print(f"  [ALIGNMENT] Checked {total} findings, {flagged} flagged for review")
        log_event(
            "verdicts_alignment",
            plan_id,
            checked=total,
            flagged=flagged,
            llm_calls=llm_calls,
            skipped_already_checked=skipped,
        )

    return {"_verification": aligned_verdicts}
