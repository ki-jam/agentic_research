"""
Verifier — two-step verification of findings against their source references.

This module adds a quality gate between extraction and consolidation:
before findings are fed into the consolidation node, they are checked:

1. Reference validation (deterministic) — does the raw result actually
   contain the information the finding claims?  Uses n-gram overlap,
   keyword matching, and entity comparison — no LLM involved.  Runs on
   every finding, every iteration (it's free).

2. Counterfactual alignment (LLM) — "If this reference didn't exist,
   would this finding still make sense?"  The LLM evaluates whether
   the finding is genuinely tied to the reference or could be a
   hallucinated/misattributed claim.  Runs ONCE per finding (the
   llm_checked marker in the verdict prevents re-calling in later
   iterations), so its cost grows linearly with findings.

Design:
- Step 1 is fully deterministic — no LLM calls.  This avoids the
  circularity of asking the same model that extracted the finding to
  also verify it.
- Step 2 (counterfactual) uses the LLM for genuine reasoning about
  whether the finding is specific to the reference.
- The verdict is stored in state so it can be inspected on the review
  screen.
- Verification never blocks the pipeline — on any error, findings pass
  through for human review.  An LLM failure also leaves the finding
  UNCHECKED, so the next iteration retries it.

Usage (as LangGraph nodes):
    from nodes.verification import verify_findings_node, verify_alignment_node

    # verify_findings: deterministic reference validation
    # verify_alignment: LLM counterfactual alignment (verify-once)
"""

from __future__ import annotations

import json
import re
import string


# ── Deterministic text helpers ──────────────────────────────────────

_STOP_WORDS = frozenset(
    {
        # Determiners / articles
        "the",
        "a",
        "an",
        "this",
        "that",
        "these",
        "those",
        "each",
        "every",
        "both",
        "few",
        "many",
        "much",
        "some",
        "any",
        "no",
        "only",
        "own",
        "same",
        "other",
        "such",
        # Pronouns
        "it",
        "its",
        "i",
        "me",
        "my",
        "we",
        "our",
        "you",
        "your",
        "he",
        "him",
        "his",
        "she",
        "her",
        "they",
        "them",
        "their",
        "what",
        "which",
        "who",
        "whom",
        # Common verbs
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "could",
        "should",
        "may",
        "might",
        "can",
        "shall",
        "uses",
        "use",
        "using",
        "support",
        "supports",
        "supported",
        "provides",
        "provide",
        "providing",
        "includes",
        "include",
        "enables",
        "enable",
        "allow",
        "allows",
        "allowing",
        "makes",
        "make",
        "making",
        "works",
        "work",
        "working",
        "runs",
        "run",
        "running",
        "build",
        "builds",
        "building",
        "offers",
        "offer",
        "offering",
        "requires",
        "require",
        "relies",
        "rely",
        "encompasses",
        "encompass",
        "demonstrates",
        "demonstrate",
        "shows",
        "show",
        "showing",
        "employs",
        "employ",
        # Prepositions / conjunctions
        "to",
        "of",
        "in",
        "for",
        "on",
        "with",
        "at",
        "by",
        "from",
        "as",
        "into",
        "through",
        "during",
        "before",
        "after",
        "and",
        "but",
        "or",
        "nor",
        "not",
        "so",
        "yet",
        "if",
        "then",
        "than",
        "while",
        "although",
        "though",
        "because",
        "unless",
        "until",
        "between",
        "among",
        "within",
        "without",
        "under",
        "over",
        "below",
        "above",
        "across",
        "along",
        "around",
        "behind",
        "beyond",
        "despite",
        "except",
        "toward",
        "towards",
        "upon",
        "via",
        "versus",
        "vs",
        # Adverbs / fillers
        "also",
        "about",
        "up",
        "out",
        "all",
        "very",
        "just",
        "too",
        "here",
        "there",
        "since",
        "where",
        "when",
        "why",
        "how",
        "more",
        "most",
        "many",
        "much",
        "few",
        "both",
        "etc",
        "ie",
        "eg",
    }
)


def _clean(text: str) -> str:
    """Lowercase, strip punctuation — used for phrase-level matching."""
    text = text.lower()
    return text.translate(str.maketrans("", "", string.punctuation))


def _ngrams(tokens: list[str], n: int) -> set[str]:
    """Return all contiguous n-grams as space-separated strings."""
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, split on whitespace."""
    return _clean(text).split()


def _significant_terms(text: str) -> set[str]:
    """Return tokens that are not common English stop words and have length > 2."""
    return {t for t in _tokenize(text) if t not in _STOP_WORDS and len(t) > 2}


# ── Step 1: Reference validation (deterministic) ────────────────────


def _check_fact_support(claim: str, raw_content: str) -> dict:
    """Check whether *claim* is supported by *raw_content* using deterministic
    text overlap — no LLM.

    Three signals are combined:
    1. N-gram overlap (2-4 word phrases) — catches exact phrasing
    2. Keyword overlap (significant terms) — catches technical terms
    3. Entity/number match — catches numbers, versions, percentages

    A fact is considered supported when the combined score >= 0.20.
    """
    claim_clean = _clean(claim)
    content_clean = _clean(raw_content)

    claim_tokens = claim_clean.split()
    if not claim_tokens:
        return {"supported": False, "score": 0.0, "reason": "Empty claim"}

    # --- Signal 1: n-gram overlap (2-4 word phrases) ---
    claim_ng = set()
    for n in range(2, min(5, len(claim_tokens) + 1)):
        claim_ng |= _ngrams(claim_tokens, n)

    if claim_ng:
        matched_phrases = [p for p in claim_ng if p in content_clean]
        phrase_score = len(matched_phrases) / len(claim_ng)
    else:
        phrase_score = 0.0
        matched_phrases = []

    # --- Signal 2: keyword/term overlap ---
    claim_terms = _significant_terms(claim)
    content_terms = _significant_terms(content_clean)

    if claim_terms:
        matched_terms = claim_terms & content_terms
        term_score = len(matched_terms) / len(claim_terms)
    else:
        term_score = 0.0
        matched_terms = set()

    # --- Signal 3: entity / number matching ---
    claim_numbers = re.findall(r"\d+\.?\d*", claim)
    content_numbers = set(re.findall(r"\d+\.?\d*", content_clean))

    if claim_numbers:
        number_score = len(set(claim_numbers) & content_numbers) / len(claim_numbers)
    else:
        number_score = 0.5  # No numbers to check — neutral

    # --- Combined score ---
    score = 0.45 * phrase_score + 0.35 * term_score + 0.20 * number_score
    supported = score >= 0.20

    reason_parts = []
    if phrase_score > 0:
        reason_parts.append(f"{len(matched_phrases)}/{len(claim_ng)} phrases")
    if term_score > 0:
        reason_parts.append(f"{len(matched_terms)}/{len(claim_terms)} terms")
    reason = f"{' · '.join(reason_parts)}; score={score:.2f}"

    return {
        "supported": supported,
        "score": round(score, 4),
        "ngram_score": round(phrase_score, 4),
        "keyword_score": round(term_score, 4),
        "entity_score": round(number_score, 4),
        "matched_phrases": matched_phrases[:5],
        "matched_terms": list(matched_terms),
        "reason": reason,
    }


def _verify_reference(raw_content: str, facts: list) -> dict:
    """Deterministic reference validation.

    Returns a verdict dict with:
      - reference_valid: bool (True if >= 50% of facts are supported)
      - reference_reason: str summary
      - supported_ratio: float 0..1
      - confidence: "high" | "medium" | "low"
      - per_fact: list[dict] with per-fact details
    """
    if not facts:
        return {
            "reference_valid": True,
            "reference_reason": "No facts to verify",
            "supported_ratio": 0.0,
            "confidence": "low",
            "per_fact": [],
        }

    results: list[dict] = []
    for fact in facts:
        claim = fact.get("claim", "") if isinstance(fact, dict) else str(fact)
        results.append(_check_fact_support(claim, raw_content))

    supported_count = sum(1 for r in results if r["supported"])
    total = len(results)
    ratio = supported_count / total if total else 0.0

    reference_valid = ratio >= 0.5
    confidence = "high" if ratio >= 0.8 else "medium" if ratio >= 0.5 else "low"

    return {
        "reference_valid": reference_valid,
        "reference_reason": f"{supported_count}/{total} facts supported ({ratio:.0%})",
        "supported_ratio": round(ratio, 4),
        "confidence": confidence,
        "per_fact": results,
    }


# ── Step 2: Counterfactual alignment (LLM) ────────────────────────


_COUNTERFACTUAL_PROMPT = (
    "You are performing a counterfactual alignment check on a research finding.\n\n"
    "Research question: {question}\n\n"
    "Source reference content:\n"
    "---\n"
    "{raw_content}\n"
    "---\n\n"
    "Finding summary: {finding_summary}\n\n"
    "Facts in the finding:\n"
    "{facts_json}\n\n"
    "Step 1 (Support check): Do the facts in the finding actually appear in or "
    "follow directly from the reference content?\n\n"
    "Step 2 (Counterfactual): Imagine the reference DID NOT exist. Would the "
    "finding still make sense as a general claim? If the finding is very specific "
    "to the reference's content (names, numbers, methods, etc.), it is genuinely "
    "from the reference. If the finding could be true without the reference, it "
    "may be hallucinated or from a different source.\n\n"
    "Step 3 (Verdict): Based on both checks, is this finding aligned with the "
    "reference?\n\n"
    "Return ONLY valid JSON:\n"
    "{{\n"
    '  "specific_to_reference": true/false,\n'
    '  "could_exist_without_reference": true/false,\n'
    '  "aligned": true/false,\n'
    '  "reason": "Detailed explanation of the counterfactual analysis"\n'
    "}}"
)


def _verify_alignment_llm(
    raw_content: str,
    facts: list,
    finding_summary: str,
    question: str,
) -> dict:
    """LLM-based counterfactual alignment check.

    Asks the model: "If this reference didn't exist, would the finding
    still make sense?"  Catches subtle misattribution that deterministic
    fact-support scoring cannot.

    Raises on any failure (LLM error, bad JSON).  The calling node
    catches the exception and passes the finding through UNCHECKED —
    deliberately, so the next iteration retries it instead of recording
    a fake "pass" verdict.
    """
    from config.prompts import VERIFICATION_SYSTEM
    from config.settings import config
    from utils.llm import parse_json, invoke_with_cost

    prompt = _COUNTERFACTUAL_PROMPT.format(
        question=question,
        raw_content=raw_content[:12000],
        finding_summary=finding_summary,
        facts_json=json.dumps(facts, indent=2),
    )

    model = config.get_chat_model(task="curation")
    response = invoke_with_cost(
        model, f"{VERIFICATION_SYSTEM}\n\n{prompt}", task="verification_align"
    )
    data = parse_json(response.content)
    if not isinstance(data, dict):
        raise ValueError("parse_error: alignment LLM returned non-JSON")

    aligned = data.get("aligned", False)
    specific = data.get("specific_to_reference", False)
    reason = data.get("reason", "")

    confidence = "high" if specific else "medium"

    return {
        "aligned": aligned,
        "alignment_reason": reason or f"Specific to reference: {specific}",
        "specific_to_reference": specific,
        "confidence": confidence,
    }


def _default_verdict(error: str) -> dict:
    """Return a default (pass) verdict when deterministic verification fails.

    Verification must never block the pipeline — on failure, the finding
    passes through so the human review screen can handle it if needed.
    """
    return {
        "reference_valid": True,
        "reference_reason": f"Verification skipped ({error})",
        "confidence": "low",
        "flagged": False,
    }


# ── Public API ──────────────────────────────────────────────────────


def verify_findings(plan_id: str) -> dict:
    """Run deterministic verification on ALL findings for a plan.

    Every finding passes through the gate (no cap) — combined with the
    llm_checked marker in verify_alignment_node, each finding is LLM-
    verified exactly once while the free deterministic check refreshes
    every iteration.

    Returns:
        dict mapping finding_id -> verdict dict.
    """
    from db.engine import get_db
    from db.knowledge import get_plan_findings

    findings = get_plan_findings(plan_id)
    verdicts: dict[str, dict] = {}

    if not findings:
        return verdicts

    for finding in findings:
        finding_id = finding["id"]

        raw_result_id = finding.get("raw_result_id")
        if not raw_result_id:
            verdicts[finding_id] = {
                "reference_valid": True,
                "reference_reason": "No raw result ID",
                "confidence": "low",
                "flagged": False,
            }
            continue

        # Fetch the raw content
        with get_db() as conn:
            row = conn.execute(
                "SELECT content, query FROM raw_results WHERE id = ?",
                (raw_result_id,),
            ).fetchone()

        if not row:
            verdicts[finding_id] = {
                "reference_valid": True,
                "reference_reason": "Raw result not found",
                "confidence": "low",
                "flagged": False,
            }
            continue

        raw_content = row["content"]
        facts = finding.get("facts", [])

        try:
            ref_result = _verify_reference(raw_content, facts)

            verdicts[finding_id] = {
                "reference_valid": ref_result.get("reference_valid", True),
                "reference_reason": ref_result.get("reference_reason", ""),
                "confidence": ref_result.get("confidence", "low"),
                "supported_ratio": ref_result.get("supported_ratio", 0.0),
                "flagged": not ref_result.get("reference_valid", True),
            }
        except Exception as exc:
            verdicts[finding_id] = _default_verdict(str(exc)[:80])

    return verdicts
