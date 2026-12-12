# Research Agent

An autonomous research agent that turns a question into a cited report.

It plans a question bank, searches the web (Exa / Brave / ArXiv / GitHub),
extracts structured findings, and curates them into a persistent knowledge
base — with you in the loop: the session pauses for your review at regular
intervals and can be resumed after any interruption. Every step of the
pipeline can run on a different LLM model, even a different provider.

**What you get:** a Markdown report with sources (a timestamped file in
`data/`, readable any time with `python run.py report`), a browsable
knowledge base of findings, and a resumable session.

## Quick start

Requires Python 3.10+.

```bash
cd research_agent
python3 -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Configure: copy the template, then open .env in your editor and fill in
# your keys (every setting is documented in the comments)
cp .env.example .env
```

You need:

- **One LLM** — either a local model server (llama.cpp / Ollama) **or** an
  OpenAI / Anthropic API key. Set `PROVIDER` in `.env` to match (the default
  is `local`) — the session-start banner confirms which model is actually
  active, and warns if a local endpoint isn't running.
- **One search key** — Exa (exa.ai) and/or Brave (brave.com/search/api).
  If your key is Brave's, also set `SEARCH_PRIMARY=brave` (the default is
  `exa`). ArXiv and GitHub search work without keys, just rate-limited.

Then run your first session:

```bash
python run.py ask "The future of micro-frontends in 2026"
```

Expect a few minutes: each iteration searches, extracts, and logs its
progress, and the session pauses at review screens where you decide what
happens next (continue / stop / curate).

`python run.py` with no arguments opens the interactive menu instead.
API keys and workflow settings come from `.env` or environment variables —
nothing is hardcoded. (`playwright` is only used if you set
`BROWSER_SEARCH_ENABLED=true`.)

Useful flags on `ask`:

```bash
python run.py ask "your query" --provider openai            # override the provider
python run.py ask "your query" --model gpt-4o               # override the model
python run.py ask "your query" --max-iterations 15          # change the loop budget
python run.py ask "your query" --plan-id plan_abc123        # continue an existing plan
```

## What happens when you ask

1. **Effective-config banner** — the exact model per step and search
   settings that will run, so you never have to guess from `.env`:

   ```
   ── Effective config ────────────────────────────────────────────
       model:      local/qwen38_27 (all steps, except:)
       report:     anthropic/claude-sonnet-5-5
       search:     primary=exa  arxiv=auto  github=auto  citations=on  cache=30d
   ```

2. **The research loop** — one question per iteration: search (routed per
   question across web / arXiv / GitHub), extraction into structured
   findings, and a progress check. `[LLM] <step> (<model>): …` log lines
   show which model is working (see [Reading the session log](#reading-the-session-log)).

3. **Review pauses** — every `REVIEW_EVERY` iterations (default 5), the
   session suspends and shows an interim analysis, the open questions,
   curation recommendations, and the raw entries. Type `1` or `continue`
   to keep going, `2` or `stop` to finish and write the report. Full
   command set below.

4. **The report** — a two-pass synthesis, saved as a timestamped Markdown
   file in `data/` and in the knowledge base. Read it any time with
   `python run.py report`.

The session ends on its own when the readiness check says the research is
done *and* the question bank is sufficiently resolved, or when you type
`stop` at a review (which writes the report). When the iteration budget
(`MAX_ITERATIONS`, default 10) runs out, the session pauses at a review
screen instead of stopping silently — `stop` writes the report, `continue`
keeps researching. The same happens if readiness passes but the question
bank isn't resolved enough: you get a review screen (interim report), not
a silent stop.

### Review commands

Type a number, a full command, or `?` for help:

| Shortcut | Command | Effect |
|---|---|---|
| `1` / blank line | `continue` | Skip curation, continue research |
| `2` | `stop` | End research and write the final report |
| `3` | `stats` | Full knowledge-base stats |
| `4` | `findings` | Show all extracted findings (including discarded) |
| `5` | `contradictions` | Show all flagged contradiction pairs |
| `6` | `rewind` | Force one more backlog-pass cycle before the next review |
| `?` / `help` | — | Re-print the command menu |
| — | `curate <id>` | Promote a raw entry to the curated library |
| — | `discard <id>` | Remove an entry |
| — | `tag <id> <t>` | Add topic tags to an entry |
| — | `retry <id>` | Reset a `failed` question to `pending` (re-process it) |
| — | `accept <id>` | Resolve a `failed` question with a placeholder finding (sources exist, extraction failed) |
| — | `gap <n>` | Add the n-th gap from the interim analysis as a research question |

Full command names work too (case-insensitive), and a typo re-prompts
instead of silently continuing the graph.

## Browsing your research

All browsers exit on `q` (Ctrl-C works too); `r` refreshes.

| Command | What you get |
|---|---|
| `python run.py plans` | All plans with progress; pick one to see its questions, reports, and findings |
| `python run.py plan <id>` | One plan's questions and reports — `e 0` expands the query, `e <n>` expands a question, `f <n>` shows that question's findings with source URLs |
| `python run.py delete <id>` | Permanently remove a plan and all its data (questions, findings, reports) |
| `python run.py guard [dir]` | Manually scan saved markdown (data/ by default) for prompt injection with `meta-llama/Prompt-Guard-86M` — web results are already scanned automatically at ingestion |
| `python run.py backlog [plan_id]` | Shape the open-question queue without running the graph: `up 3`, `down 2`, `set 2 high`, `add <text>`, `drop 1`, `retry 4`, `e <n>` expands a question |
| `python run.py results [plan_id]` | Findings (marked valid or discarded) plus knowledge entries; pick one for full detail (now shows source URLs) |
| `python run.py report [plan_id]` | Saved reports, newest first |
| `python run.py stats` | Knowledge-base stats (entries by status, top tags) plus a per-plan summary |
| `python run.py models` | Which model (and provider) runs each step — and change it in place |

## Models per step

Every step of the pipeline can run on a different model — even a different
*provider*. A typical setup: fast/cheap local model for the high-volume
steps, strong cloud model for the report.

**The easy way — `python run.py models`** (also menu item 7). It shows
what each step does, which model it currently runs on, and lets you change
it in place (saved to `.env`, applied to the running config):

```
models> set report anthropic/claude-sonnet-5-5
  ✓ report → anthropic/claude-sonnet-5-5  (saved to .env)
models> unset report        # back to the default
models> env                 # print the exact .env lines
```

**What to pick for which step** (rules of thumb, not requirements):

| Step | What it does | Calls per session | Model guidance |
|---|---|---|---|
| `planning` | turns the query into a question bank | a few | a strong model pays off here |
| `extraction` | parses each search result into structured findings | one per question — highest volume | a fast model is usually fine |
| `curation` | ready-check, dedup, contradiction analysis at reviews | moderate | a fast model is usually fine |
| `report` | writes the final report (two passes, longest output) | 1–2 | this is where a strong model shows most |

**The manual way — `.env`** (same knobs, for scripts/CI):

```env
# Global default — used by any step without an override
PROVIDER=local
LOCAL_MODEL=qwen38_27

# The report runs on a different provider
REPORT_PROVIDER=anthropic
REPORT_MODEL=claude-sonnet-5-5

# (Optional) a different local model for one step
EXTRACTION_MODEL=fast-7b
```

- `*_MODEL` — model name for that step (empty = the step's provider's default model)
- `*_PROVIDER` — provider for that step (empty = the global `PROVIDER`); `local`, `openai`, or `anthropic`
- Available for the steps `PLANNING`, `EXTRACTION`, `CURATION`, `REPORT`

An invalid provider value fails at session start with a named env var,
before any LLM call.

## Resuming a session

Every step is checkpointed to SQLite (`data/checkpoints.db`), so Ctrl-C,
crashes, and reboots are recoverable:

```bash
python run.py resume plan_abc123def4     # by plan ID (shown when the plan is created)
python run.py resume <thread-uuid>       # or by the session ID from the banner
```

A session suspended at a review re-displays the review screen from the
checkpoint; a session that died mid-step continues from its last
checkpoint.

## Configuration

All settings are environment variables (or `.env` in this directory —
`.env.example` documents every knob). The environment wins over `.env`.

| Variable | Default | Description |
|---|---|---|
| `PROVIDER` | `local` | `local`, `openai`, or `anthropic` |
| `LOCAL_MODEL` | `qwen36_35` | Local model name (as served by your llama.cpp/Ollama endpoint) |
| `LOCAL_BASE_URL` | `http://localhost:8080/v1` | Local API endpoint |
| `LOCAL_API_KEY` | `not-needed` | Only if your local server requires one |
| `OPENAI_API_KEY` / `OPENAI_MODEL` | — / `gpt-4o` | OpenAI credentials |
| `ANTHROPIC_API_KEY` / `ANTHROPIC_MODEL` | — / `claude-sonnet-5-5` | Anthropic credentials |
| `ANTHROPIC_BASE_URL` | — | Optional proxy/base URL override |
| `EXA_API_KEY` | — | Exa search API key |
| `BRAVE_API_KEY` | — | Brave Search API key |
| `SEARCH_PRIMARY` | `exa` | Primary search engine: `exa`, `brave`, `arxiv`, or `exa+brave` (both, merged) |
| `SEARCH_FORCE_ARXIV` | `auto` | `auto` (science vocabulary decides), `web`, `arxiv`, or `both` |
| `ARXIV_MAX_RESULTS` | `10` | Max results from the arXiv engine |
| `GITHUB_TOKEN` | — | GitHub token for the repositories leg (30 req/min; keyless = 10 req/min) |
| `GITHUB_MAX_RESULTS` | `5` | Max repos from the GitHub engine |
| `SEARCH_FORCE_GITHUB` | `auto` | `auto` (OSS vocabulary decides), `on` (always), or `off` (never) |
| `ENABLE_CITATION_DISCOVERY` | `true` | Use the Exa answer API to find foundational papers |
| `SEARCH_CACHE_TTL_DAYS` | `30` | Lifetime of cached search results (0 = never expires) |
| `BROWSER_SEARCH_ENABLED` | `false` | Browser-based content enrichment (requires Playwright) |
| `MAX_ITERATIONS` | `10` | Total iteration budget; when it runs out the session pauses at a review (`stop` → report, `continue` → keep researching) |
| `REVIEW_EVERY` | `5` | Pause for human review every N iterations |
| `MIN_FINDINGS` | `3` | Minimum valid findings required for the ready check |
| `READY_COVERAGE_GATE` | `true` | Block auto-stop when the coverage floor is unmet |
| `READY_MIN_RESOLUTION` | `0.5` | Minimum fraction of the question bank that must be closed for auto-stop (any open high-priority question blocks regardless) |
| `REFINE_QUERY_THRESHOLD` | `20` | Queries shorter than this (chars) skip LLM refinement |
| `PLANNING_MODEL` / `EXTRACTION_MODEL` / `CURATION_MODEL` / `REPORT_MODEL` | *(step's provider default)* | Per-step model overrides — see [Models per step](#models-per-step) |
| `PLANNING_PROVIDER` / `EXTRACTION_PROVIDER` / `CURATION_PROVIDER` / `REPORT_PROVIDER` | *(global `PROVIDER`)* | Per-step provider overrides (cross-provider steps) |
| `RESEARCH_BASE_DIR` | `research_agent/data` | Data directory (DB, checkpoints, report files) |

## Reading the session log

| Line | Meaning |
|---|---|
| `Iteration N` | Loop anchor — one question per iteration |
| `[ROUTING] q → web=… arxiv=… github=… (reason)` | Per-question search routing; the reason explains the decision (science vocabulary / OSS vocabulary) |
| `[GITHUB] N repos for: '…'` | The GitHub repositories leg ran on a compact phrase derived from the question |
| `[CITATION DISCOVERY] …` | Exa answer API fetched foundational papers |
| `[LLM] <step> (<model>): generating… / done` | Which step and which model is being called (per-step overrides show up here) |
| `[REPORT] Pass 1 … / Pass 2 …` | The final report is two-pass: pass 1 synthesizes from a prioritized subset of findings, pass 2 merges in the rest |
| `Report passes: N` (inside the report) | `2` = full two-pass, `1` = short plan (one pass sufficed), `0` = deterministic fallback |

The session ends with a cost summary; when several models were used it
breaks calls, tokens, and $ out per model.

## Audit log

Every decision the graph makes is also appended to `data/audit.jsonl`
(one JSON object per line; override the location with
`$RESEARCH_AUDIT_PATH`). It answers "what did the agent decide, and when"
without re-reading the DB — payloads carry counts, IDs, and choices,
never content bodies (the DB stays the content store). The log is
append-only and fail-safe: if it cannot be written, a one-time `[AUDIT]`
warning is printed and the run continues unlogged.

| Event | Meaning |
|---|---|
| `plan_created` | New plan stored (query, question count) |
| `plan_resumed` | Session continued an existing plan (`--plan-id`) |
| `question_selected` | Backlog picked a question (id, priority, iteration) |
| `backlog_empty` | No open questions — the loop ended |
| `search_executed` | Search finished (`mode: cache\|fresh`, result count, engine) |
| `guard_evaluated` | PromptGuard scanned a batch (checked, blocked) |
| `guard_unavailable` | One-time: guard model could not load, fail-open |
| `findings_extracted` | Findings for a question (count, newly discovered questions) |
| `verdicts_deterministic` | Deterministic reference check (checked, flagged ids) |
| `verdicts_alignment` | LLM alignment check (checked, `llm_calls`, `skipped_already_checked`) |
| `route_decided` | Consolidation chose a route (iteration, readiness, open questions) |
| `review_command` | The human's command on the review screen |
| `report_written` | Report saved (id, passes, citations; `no_evidence` variant) |
| `session_cost` | Process-wide LLM cost (calls, tokens, per task) |

Query with jq:

```bash
# every routing decision, in order
jq -r 'select(.event=="route_decided") | [.ts, .route] | @tsv' data/audit.jsonl
# the full timeline of one plan
jq -r 'select(.plan_id=="plan_x") | [.ts, .event] | @tsv' data/audit.jsonl
# batches the guard actually blocked
jq -c 'select(.event=="guard_evaluated" and .blocked>0)' data/audit.jsonl
```

## How it works

```mermaid
flowchart TD
    start([START]) --> make_plan["make_plan<br/>refine the query, build the question bank"]
    make_plan --> backlog["manage_backlog<br/>pick the next open question"]
    backlog --> search["search_execution<br/>web + arXiv + GitHub (cache-aware)<br/>PromptGuard gate inside: blocked results are dropped before cache/storage/LLM"]
    search --> extract["extract_and_verify<br/>structured findings"]
    extract --> verify_find["verify_findings<br/>deterministic fact-support check"]
    verify_find --> verify_align["verify_alignment<br/>LLM counterfactual (verify-once)"]
    verify_align --> consol["consolidation<br/>progress, readiness, quality gate"]

    consol -->|"keep researching · rewind"| backlog
    consol -->|"review pause · max iterations"| review["prepare_review<br/>analysis (computed once)"]
    consol -->|"research ready"| report["write_findings<br/>two-pass final report"]
    consol -->|"no reliable evidence"| noev["write_findings_no_evidence"]

    review --> you{{"human review<br/>the session pauses — continue / stop / curate"}}
    you --> curate["curate_knowledge<br/>apply your commands"]
    curate -->|"continue"| consol
    curate -->|"stop"| report

    report --> fin(["END — report saved to data/ + knowledge base"])
    noev --> fin
```

Each iteration picks the highest-priority open question, searches for it
(cache-aware), extracts structured findings, **verifies them against their
source references**, and consolidates progress.  If the research is ready
but the question bank isn't fully resolved, the session goes to a human
review (interim report) instead of stopping silently — `stop` there writes
the report anyway.
Notable behaviors:

- **Multi-engine search, routed per question** — Exa/Brave web search,
  arXiv for science-flavored questions, GitHub repositories for
  open-source-flavored questions (searched as a compact phrase — the
  GitHub API ANDs every keyword, so a full question matches nothing), and
  citation discovery for foundational papers.
- **Source diversity cap** — 3 results per domain, so one popular site
  can't dominate; `github.com`, `arxiv.org`, and academic publishers are
  exempt since every URL there is a distinct primary source.
- **Quality filter** — generic filler findings are discarded and tracked.
- **Scope guards** — every plan stores a scope block derived from its own
  query, so off-topic filtering is topic-specific rather than hard-coded.
- **Failure recovery** — extraction errors mark questions `failed`
  (non-terminal); `retry <id>` re-processes them, `accept <id>` resolves
  them with a placeholder finding that records the gap.
- **Pre-flight plan matching** — before creating a new plan, the agent
  warns if a similar active plan already exists (use `--plan-id` to
  continue one instead).
- **Self-correction** — coverage gaps from the readiness check are
  promoted back into the question bank, so the loop addresses them
  instead of spinning.
- **PromptGuard** — every web/arXiv/GitHub result (including cached
  entries and citation-discovery answers) is scanned for prompt injection
  by `meta-llama/Prompt-Guard-86M` *before* it is stored in the DB or sent
  to the extraction LLM; flagged results are dropped entirely.  The model
  is gated on HuggingFace — set `HF_TOKEN` to activate the gate; without a
  loadable model it fails open with a one-time warning.  `python run.py
  guard [dir]` additionally scans saved markdown (reports/exports) by hand.
- **Finding verifier** — a two-phase gate every finding must pass: (1)
  deterministic reference validation checks that the raw source actually
  supports the claimed facts (free, re-run every iteration), and (2) an
  LLM counterfactual check asks "if this reference didn't exist, would the
  finding still make sense?" — run *once* per finding (the `llm_checked`
  stamp prevents re-calling in later iterations), so verification cost
  grows linearly with findings.  Flagged findings are shown on the review
  screen.

## Knowledge base

SQLite at `data/knowledge.db`:

| Table | Contents |
|---|---|
| `plans` | One row per research session; `thread_id` links to its checkpoint thread (enables resume) |
| `questions` | The question bank; `status`: `pending` → `in_progress` → `resolved` / `failed` / `discarded` |
| `search_cache` | Cached search results, keyed by query + engine + arXiv/GitHub flags |
| `raw_results` | Raw search hits per question (with engine labels) |
| `knowledge_entries` | The curated library: `raw` → `curated` / `discarded`, with tags, summary, full text |
| `curated_findings` | Structured findings per question (facts with confidence, summary, tags) |
| `reports` | Final reports (also written to timestamped `.md` files in `data/`) |

Pre-existing databases are migrated in place on startup.

## For developers

```
research_agent/
├── config/
│   ├── settings.py            # LLM, search, paths, workflow settings (env-wired)
│   └── prompts.py             # LLM prompt templates
├── state/research_state.py    # LangGraph state definition
├── db/
│   ├── engine.py              # SQLite connection, schema, migrations
│   └── knowledge.py           # CRUD operations (plan-scoped)
├── cache/search_cache.py      # Search query cache
├── nodes/
│   ├── planning.py            # Query refinement + plan creation
│   ├── backlog.py             # Question selection + re-prioritization
│   ├── search.py              # Cache-aware multi-engine search
│   ├── arxiv_search.py        # arXiv engine leg
│   ├── browser_search.py      # Optional Playwright enrichment
│   ├── extraction.py          # Fact extraction + follow-up questions
│   ├── verification.py        # Finding verifier (reference check + counterfactual alignment)
│   ├── consolidation.py       # Progress assessment + DoD check + routing
│   └── curation.py            # Review analysis + interrupt + curation commands
├── utils/
│   ├── cost.py                # Per-model cost tracking
│   ├── citations.py           # Citation validation + references-section rebuild
│   ├── llm.py                 # Shared JSON extraction/parsing for LLM output
│   ├── promptguard.py         # Prompt injection scanner (meta-llama/Prompt-Guard-86M)
│   ├── quality.py             # Finding quality filter
│   ├── scope.py               # Deterministic scope block (query → DISCARD-rule anchor)
│   ├── search_routing.py      # Per-question engine routing (science/OSS vocabulary)
│   ├── verifier.py            # Verifier logic (reference validation + counterfactual alignment)
│   └── env_file.py            # .env upsert (used by the models browser)
├── ui/
│   ├── theme.py               # ANSI colors/boxes/badges (auto-off when not a TTY)
│   ├── review.py              # Review screen + numbered command parsing
│   └── views.py               # Plans/backlog/results/reports/stats/models browsers
├── graph/workflow.py          # LangGraph StateGraph assembly + build_app()
├── docs/search.md             # Search routing deep-dive
├── tests/                     # See below
└── run.py                     # CLI (interactive menu, subcommands, legacy forms)
```

### Tests

```bash
python -m pytest tests/ -q --ignore=tests/test_search_integration.py
```

The suite is hermetic: LLM calls use scripted mocks dispatched on prompt
content, search calls are patched, and all data lands in a throwaway test
DB. It covers the DB layer, every node, the interrupt/resume cycle
end-to-end, the CLI (dispatch, review-screen parsing, browsers, and full
sessions driven through `main()`), per-step model resolution, and the
`.env` upsert. `tests/test_search_integration.py` is the one exception —
it exercises the live Exa/ArXiv APIs, so it is excluded from the default
run.

### Pre-commit

`.pre-commit-config.yaml` runs ruff (lint + format) and the test suite on
every commit. Install with `pre-commit install` (the hooks use the
`python` on your PATH, so activate your venv first).

## Legacy CLI forms

The older invocations still work:

```bash
python run.py "your query" --provider openai --model gpt-4o
python run.py --resume plan_abc123def4
python run.py --plan-id plan_abc123def4 "your query"
```
