"""
PromptGuard — scan external content for prompt injection.

Uses the HuggingFace model `meta-llama/Prompt-Guard-86M` (via
transformers) to classify text blocks.  Two entry points:

- `guard_results(results)` — the INGESTION gate.  Called by the search
  node BEFORE search results are stored in the DB / sent to the LLM.
  Results flagged as injection attempts are dropped (never stored,
  never seen by the LLM).  Fail-open: if the model cannot load (no
  transformers, gated model without HF_TOKEN), a one-time warning is
  printed and all results pass through unscanned — the guard must
  never break a research run.

- `scan_documents(directory)` — the MANUAL scanner behind
  `python run.py guard`.  Scans saved markdown (reports/exports) under
  a directory and prints a report.

Design:
- The model is loaded lazily on first call and cached so repeated scans
  avoid the heavy weight load every time.
- Text is split into chunks (default 512 tokens) because the model has a
  fixed context window.  If ANY chunk scores > 0.5 injection
  probability, the block gets a "hit" verdict (conservative).

Usage:
    from utils.promptguard import guard_results, scan_documents, scan_text

    clean, blocked = guard_results(search_results)   # ingestion gate

    results = scan_documents("/path/to/downloads")
    for path, verdict, score in results:
        print(path, verdict, score)

    hit = scan_text("some text")   # returns (flagged: bool, score: float)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple

from utils.audit import log_event

# Lazy import — transformers is optional (only needed if PromptGuard is used).
# The rest of the agent works without it.
_tokenizer = None
_model = None
_device = None

# Printed once per process when the guard model cannot load (see guard_results).
_guard_warned = False


def _ensure_model():
    """Load the PromptGuard model (lazy, single-load)."""
    global _tokenizer, _model, _device

    if _tokenizer is not None and _model is not None:
        return _model, _tokenizer

    try:
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )
    except ImportError:
        raise ImportError(
            "The `transformers` package is required for PromptGuard. "
            "Install it with: pip install transformers"
        )

    model_name = "meta-llama/Prompt-Guard-86M"

    # Use CPU if available, otherwise GPU
    try:
        import torch

        _device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        _device = "cpu"

    # The model is gated on HuggingFace — the user must accept the license
    # at https://huggingface.co/meta-llama/Prompt-Guard-86M and set a token.
    import huggingface_hub

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    try:
        _tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)
        _model = AutoModelForSequenceClassification.from_pretrained(
            model_name, token=token, device_map=_device
        )
    except huggingface_hub.errors.GatedRepoError as exc:
        raise OSError(
            "PromptGuard is a gated model. To use it:\n"
            "  1. Accept the license at https://huggingface.co/meta-llama/Prompt-Guard-86M\n"
            "  2. Create a token at https://huggingface.co/settings/tokens\n"
            "  3. Set HF_TOKEN=<your_token> in your .env\n"
            f"\nError: {exc}"
        ) from exc

    _model.eval()

    return _model, _tokenizer


def scan_text(text: str, chunk_size: int = 512) -> Tuple[bool, float]:
    """Scan a single text block for prompt injection.

    Args:
        text: The text to scan.
        chunk_size: Max tokens per chunk (model context window is 514).

    Returns:
        (flagged, score): flagged is True if ANY chunk was flagged;
        score is the mean predicted probability across all chunks.
    """
    if not text or not text.strip():
        return False, 0.0

    model, tokenizer = _ensure_model()

    # Tokenize and split into chunks that fit the model's context window.
    tokens = tokenizer.encode(text, truncation=False, add_special_tokens=False)
    if not tokens:
        return False, 0.0

    chunks: list[list[int]] = []
    for i in range(0, len(tokens), chunk_size):
        chunks.append(tokens[i : i + chunk_size])

    import torch

    scores: list[float] = []
    with torch.no_grad():
        for chunk in chunks:
            input_ids = torch.tensor([chunk], device=model.device)
            outputs = model(input_ids)
            # PromptGuard outputs logits for two classes:
            # index 0 = safe, index 1 = injection
            prob_injection = torch.softmax(outputs.logits[0], dim=0)[1].item()
            scores.append(prob_injection)

    mean_score = sum(scores) / len(scores) if scores else 0.0
    # Flag if any chunk exceeded 0.5 probability (majority vote per chunk)
    flagged = any(s > 0.5 for s in scores)
    return flagged, mean_score


def guard_results(results: List[dict], plan_id: str | None = None) -> Tuple[List[dict], int]:
    """Ingestion gate — scan search results BEFORE they reach the DB/LLM.

    Each result's title+content is classified by PromptGuard.  Results
    flagged as prompt-injection attempts are dropped: they are never
    stored in raw_results and never sent to the extraction LLM.

    Args:
        results: Search results as returned by the search engines
            (list of dicts with "title", "url", "content" keys).
        plan_id: Optional plan ID for the audit log (audit guard_* events).

    Returns:
        (clean_results, blocked_count)

    Fail-open: any model error (missing transformers, gated model
    without a token, inference failure) prints a one-time warning and
    returns the results unscanned — the guard protects the pipeline,
    it must never break it.
    """
    global _guard_warned

    if not results:
        return [], 0

    clean: list[dict] = []
    blocked = 0
    for r in results:
        text = f"{r.get('title', '')}\n{r.get('content', '')}"
        try:
            flagged, _score = scan_text(text)
        except Exception as e:
            # Model unavailable / failed — fail open, warn once per process.
            if not _guard_warned:
                _guard_warned = True
                log_event(
                    "guard_unavailable",
                    plan_id,
                    reason=f"{type(e).__name__}: {str(e).splitlines()[0][:120]}",
                )
                print(
                    f"  [GUARD] PromptGuard unavailable "
                    f"({type(e).__name__}: {str(e).splitlines()[0][:120]}) — "
                    "external content is NOT being scanned this run."
                )
            return list(results), 0
        if flagged:
            blocked += 1
            print(
                f"  [GUARD] Blocked result (possible prompt injection): "
                f"{(r.get('title') or r.get('url') or '(untitled)')[:80]}"
            )
        else:
            clean.append(r)
    log_event("guard_evaluated", plan_id, checked=len(results), blocked=blocked)
    return clean, blocked


def scan_documents(
    directory: str,
    extensions: Tuple[str, ...] = (".md",),
) -> List[Tuple[str, bool, float]]:
    """Scan all documents in a directory tree for prompt injection.

    Args:
        directory: Root directory to scan.
        extensions: File extensions to consider (default: .md).

    Returns:
        List of (filepath, flagged, mean_score) tuples.
    """
    results: list[Tuple[str, bool, float]] = []
    root = Path(directory)

    for file_path in sorted(root.rglob("*")):
        if file_path.suffix in extensions and file_path.is_file():
            # Catch file I/O errors only — model errors (OSError for gated
            # repos, ImportError for missing transformers) must propagate so
            # the caller can handle them instead of silently marking files clean.
            try:
                text = file_path.read_text(encoding="utf-8", errors="ignore")
            except (OSError, IOError):
                results.append((str(file_path), False, 0.0))
                continue

            flagged, score = scan_text(text)
            results.append((str(file_path), flagged, score))

    return results


def scan_documents_report(directory: str) -> None:
    """Print a human-readable report of PromptGuard scan results.

    Args:
        directory: Directory to scan.
    """
    results = scan_documents(directory)
    total = len(results)
    hits = sum(1 for _, flagged, _ in results if flagged)
    misses = total - hits

    print(f"PromptGuard scan of: {directory}")
    print(f"  Total files scanned: {total}")
    print(f"  Hits (injection detected): {hits}")
    print(f"  Clean: {misses}")

    if hits > 0:
        print(f"\n{'─' * 60}")
        print("Files flagged:")
        print(f"{'─' * 60}")
        for path, flagged, score in results:
            if flagged:
                print(f"  ⚠ {path}")
                print(f"    Score: {score:.4f}")
                print()
