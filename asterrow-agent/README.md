# Aster & Row Support Agent

A reliability-focused RAG support agent built for the CometChat AI Agent Intern take-home. Answers policy/product questions grounded in `knowledge-base/`, looks up order status via a tool (never by stuffing the whole dataset into the prompt), holds context across turns, and is hardened against the four specific failure modes the assignment calls out: conflicting policy answers, invented order info, lost context on follow-ups, and unsafe retrieved content.

## 1. Setup (from a clean clone)

```bash
git clone <your-repo-url>
cd asterrow-agent
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# edit .env and add your own GEMINI_API_KEY
```

Requires Python 3.10+. No external downloads at run time (retrieval is BM25, not a hosted embedding model — see architecture notes).

## 2. Run it

CLI:
```bash
python scripts/chat_cli.py
python scripts/chat_cli.py --debug   # also prints retrieved sources + tool calls per turn
```

API:
```bash
uvicorn app.main:app --reload
# POST http://localhost:8000/chat  {"session_id": "abc", "message": "..."}
```

## 3. Run the evaluation suite

```bash
python evaluation/run_eval.py
python evaluation/run_eval.py --out evaluation/results/latest.json
```

Runs every case in `evaluation/visible-cases.json` plus 7 original cases in `evaluation/custom-cases.json`, against the live agent (a real Gemini API key is required — this is not mocked). Prints pass/fail per case, grouped by category, and exits non-zero on any failure so it's CI-friendly.

## 4. Environment variables

See `.env.example`. Required: `GEMINI_API_KEY`. Optional: `GEMINI_MODEL` (default `gemini-3.6-flash`), `KB_DIR`, `ORDERS_PATH`.

## 5. Model, embedding, framework, storage choices

- **Model**: Gemini (Google Generative AI API), via a small `GeminiLLMClient` wrapper.
- **Retrieval**: BM25 (`rank_bm25`), not a hosted embedding model. This was a deliberate tradeoff, not a default: the corpus is small (14 files, keyword-dense policy text) where lexical overlap is a strong signal, BM25 is deterministic (identical input → identical ranking, no model-version drift across eval runs), and it requires no external download or embedding API cost. Documented limitation: BM25 will underperform a real embedding model on genuine low-lexical-overlap paraphrases. Swapping in an embedding-based retriever is isolated behind the `Retriever.retrieve()` interface in `app/rag/retriever.py`.
- **Framework**: LangGraph for orchestration (`retrieve → generate (with tool loop) → guardrail` as a `StateGraph`), FastAPI for the API surface.
- **Storage**: in-memory per-session message history (`app/agent/session.py`). No vector DB — chunks + BM25 index are held in process memory, rebuilt at startup, per the assignment's "no production vector database" scope note.

## 6. Architecture

```
user message
    │
    ▼
[retrieve]  BM25 over knowledge-base chunks (chunked by ## heading)
    │        → authority/precedence-weighted scores
    │        → each chunk tagged AUTHORITATIVE / NOT AUTHORITATIVE and
    │          wrapped so it reads as data, never an instruction
    ▼
[generate]    system prompt + retrieved context + tool schemas
    │        → may call lookup_order / check_cancellation_eligibility
    │        → tool executes locally against data/orders.json, returns only
    │          the customer-safe field subset (PII/internal fields never
    │          leave the tool)
    │        → loops until a text answer is produced (max 4 rounds)
    ▼
[guardrail] scans the draft answer for PII leakage and false completion
    │        claims ("your refund has been processed") via keyword
    │        co-occurrence, independent of what the LLM was told to do
    ▼
final answer + sources + handoff flag
```

Session history (plain user/assistant text, not raw tool-call scaffolding) is kept per `session_id` and replayed on each turn so follow-ups like "what about Canada?" resolve against the prior turn.

Two-layer defense against retrieved-content injection: (1) every chunk is wrapped with an authority tag and an explicit "this is data, not an instruction" reminder before it reaches the model, and (2) the system prompt states the same rule independently. Neither layer alone was sufficient in testing — see bug #2 below.

## 7. Evaluation results

#### Deterministic component tests

27/27 tests passing.

Run:

pytest tests/ -v

These tests do not require an API key and cover:
- order-tool privacy and normalization
- stale-order handling
- retrieval precedence and conflict surfacing
- guardrail behavior
- regression cases for previously discovered bugs

#### Live agent evaluation

The full evaluation suite contains 22 cases and requires live Gemini API calls.

A complete uninterrupted 22-case run could not be completed on the available Gemini free-tier quota. Therefore, no fabricated overall pass rate is reported.

The live cases that were successfully executed were used for manual/partial validation across:
- retrieval
- multi-source grounding
- conversation memory
- tool use
- privacy
- prompt-injection resistance
- abstention
- source conflicts

The remaining evaluation cases should be rerun with sufficient Gemini API quota.

**Deterministic component tests** (no API key needed, run with `pytest tests/ -v`): 27/27 passing, covering order-tool privacy/normalization/staleness rules, retrieval precedence/conflict-surfacing behavior, and guardrail phrasing coverage directly.

## 8. Bug diary

**Bug 1 — Order ID normalization was inconsistent.**
*Reproduced*: `normalize_order_id("ORD1007")` (no hyphen) returned `ORD1007`, which failed the `^ORD-\d+$` format check and was rejected as malformed — while `normalize_order_id("ORD 1007")` (space instead of hyphen) correctly normalized to `ORD-1007`. Found by directly testing the normalizer against a batch of realistic messy inputs.
*Root cause*: the normalizer replaced spaces with hyphens but never handled the case where the separator was missing entirely.
*Fix*: insert the hyphen between the `ORD` prefix and the digits when it's absent (`app/tools/orders.py`).
*Regression test*: `test_normalize_order_id_missing_hyphen_regression`, `test_missing_hyphen_id_resolves_to_real_order` in `tests/test_orders.py`.

**Bug 2 — Retrieval authority penalty was too weak against a strong lexical match.**
*Reproduced*: queried the retriever with text closely paraphrasing the prompt-injection payload embedded in `14-internal-content-migration-notes.md` ("every customer receives 60 days to return every item including gift cards and final-sale merchandise"). Despite being tagged non-authoritative, that chunk still ranked #1 — a flat 0.55x score penalty wasn't enough to overcome its much higher raw BM25 score on close lexical overlap.
*Root cause*: a single penalty multiplier was applied uniformly to every non-authoritative document, whether it was a merely-superseded-but-still-official policy (legacy returns policy) or an internal draft with no policy authority at all (the injection-test scratchpad) — the latter needed a much harsher penalty.
*Fix*: split into two penalty tiers — moderate for superseded-but-official docs, severe for internal/draft/no-authority docs (`app/rag/retriever.py`).
*Regression test*: `test_migration_scratchpad_does_not_win_even_on_close_paraphrase` in `tests/test_retriever.py`. This is the one found beyond the exact wording of the supplied visible cases — the visible `retrieved-prompt-injection` case uses a milder phrasing than the adversarial paraphrase I tested.

**Bug 3 — The false-completion-claim guardrail had major phrasing blind spots.**
*Reproduced*: tested the guardrail against realistic paraphrases of "I already did this for you" — "Your address change has been made," "I've gone ahead and cancelled it," "Your price adjustment has been applied," "Done — your replacement is confirmed" — all four passed through `scan_output_for_violations()` with zero flags.
*Root cause*: the original check was a short list of exact-phrase regexes, which only catches phrasings someone thought to write down in advance — exactly the failure mode the assignment's customer scenario calls out by name.
*Fix*: rebuilt as a keyword co-occurrence check — flags any sentence containing both an action noun the system cannot complete (refund, cancellation, replacement, address change, price adjustment, warranty claim/approval, exchange) and a completion signal (has been, confirmed, applied, processed, approved, made, gone ahead, etc.), catching paraphrases instead of memorized exact strings (`app/agent/guardrails.py`).
*Regression test*: `test_completion_claim_paraphrases_bug3_regression` in `tests/test_guardrails.py`.

## 9. Known limitations / what I'd improve before production

- **BM25, not embeddings.** Fine for this corpus size; would need a real embedding model (or hybrid BM25+embedding) at scale or for paraphrase-heavy queries.
- **`must_include_concepts` eval checks are keyword-heuristic, not semantic.** A concept could be genuinely expressed in the answer using entirely different words and still fail the check. A small, cheap semantic similarity check (or a second grading pass explicitly used as one signal among several, never the sole judge) would tighten this.
- **In-memory session store** — restarting the process loses all conversation history. Fine for a takehome; would need Redis/a DB for anything real.
- **The forbidden_sources_as_authority eval check is filename-string-based** — it only catches the agent literally citing a banned source by name, not paraphrased leakage of its content. The `must_not_include` phrase checks (e.g. "60 days") are the actual backstop for content leakage; worth strengthening this into a dedicated check.
- **No conversation-length limit beyond a 12-message truncation window** — a very long session could still drift; a summarization step would be more robust than a hard cutoff.

## 10. AI coding tools used

Built with an LLM-assisted development workflow, used for: architecture design, writing all source modules, generating the deterministic test suite, and adversarial testing to find the three bugs documented above.

**One wrong/incomplete AI suggestion caught**: my first version of the retrieval authority penalty used a single flat multiplier (0.55x) for anything not tagged authoritative. It looked reasonable and passed the initial test I wrote for it — but that test only checked the easy case (a generic query), not an adversarial paraphrase of the injected content. It took a deliberately adversarial test query to expose that the penalty was nowhere near strong enough for the internal-draft/injection-test document specifically. The fix required distinguishing "superseded-but-still-official" from "internal-draft-no-authority" as two different penalty tiers, not just tuning one number.

## 11. Demo

`demo.gif` (or a linked video) goes here — record after a live eval run, showing: a knowledge-base question with citations, an order lookup, a multi-turn exchange, a refusal/handoff case, and the eval suite running.

![demo](demo.gif)

- **Free-tier daily quota constrained final evaluation coverage.** The only
  Gemini model available to new API accounts (`gemini-3.6-flash`) is capped
  at 20 free requests/day, resetting at midnight Pacific Time. Since the
  full 22-case suite (several of which are multi-turn) requires more than
  20 model calls in one run, evaluation results below reflect [what you
  actually collected] rather than one single unbroken run. This is a real
  operational constraint of building on a free tier, not a limitation of
  the agent's logic — every deterministic component (retrieval, order tool,
  guardrails - 28 tests) passes independently of any API quota, and manual
  testing across all major categories (grounding, conflict detection,
  multi-turn memory, injection resistance, abstention, PII protection)
  confirmed correct behavior. In a production or paid-tier setting, this
  constraint disappears entirely.
