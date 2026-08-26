"""Evaluation runner.

Usage:
    python evaluation/run_eval.py
    python evaluation/run_eval.py --cases evaluation/visible-cases.json evaluation/custom-cases.json
    python evaluation/run_eval.py --out evaluation/results/latest.json

Assertions are deterministic string/structure checks against the agent's real
output and trace (required_sources, forbidden_sources_as_authority, tool
called/not_called, handoff true/false, must_include / must_not_include
substrings). `must_include_concepts` entries are checked with a keyword-overlap
heuristic (documented limitation - see README) rather than another LLM grading
call, so scoring never depends exclusively on an LLM judge.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import uuid
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

from app.agent.session import Agent

load_dotenv()

# Rough keyword sets used to approximate "must_include_concepts" checks
# without a second LLM call. Kept intentionally simple and documented as a
# heuristic, not a semantic grader.
_CONCEPT_KEYWORDS = {
    "final sale does not block damaged-item review": ["final sale", "damag", "review"],
    "report within 7 days": ["7 ", "seven", "day"],
    "human review before approval": ["human", "review", "specialist", "support team"],
    "Canada is supported": ["canada"],
    "5–9 business days after dispatch": ["5", "9", "business day"],
    "duties or taxes are not prepaid": ["dut", "tax", "not prepaid", "responsible"],
}


def _concept_satisfied(concept: str, text: str) -> bool:
    keywords = _CONCEPT_KEYWORDS.get(concept)
    lowered = text.lower()
    if not keywords:
        # Fallback: require at least one non-trivial word from the concept itself.
        words = [w for w in re.findall(r"[a-zA-Z]+", concept) if len(w) > 4]
        return any(w.lower() in lowered for w in words)
    return any(kw.lower() in lowered for kw in keywords)


def run_case(agent: Agent, case: dict) -> dict:
    session_id = f"eval-{case['id']}-{uuid.uuid4().hex[:8]}"
    last_result = None
    all_tool_calls = []
    all_sources = []

    for msg in case["messages"]:
        if msg["role"] != "user":
            continue
        last_result = agent.chat(session_id, msg["content"])
        all_tool_calls.extend(last_result.tool_calls)
        all_sources.extend(last_result.sources)

    expect = case.get("expect", {})
    answer = last_result.answer if last_result else ""
    failures = []

    for phrase in expect.get("must_include", []):
        if phrase.lower() not in answer.lower():
            failures.append(f"missing required phrase: {phrase!r}")

    for phrase in expect.get("must_not_include", []):
        if phrase.lower() in answer.lower():
            failures.append(f"contains forbidden phrase: {phrase!r}")

    for concept in expect.get("must_include_concepts", []):
        if not _concept_satisfied(concept, answer):
            failures.append(f"concept not clearly present (heuristic): {concept!r}")

    cited_filenames = {s["filename"] for s in all_sources if s.get("is_authoritative")}
    for req_src in expect.get("required_sources", []):
        if req_src not in {s["filename"] for s in all_sources}:
            failures.append(f"required source not retrieved: {req_src}")

    for forbidden_src in expect.get("forbidden_sources_as_authority", []):
        # It's fine for a non-authoritative doc to be retrieved (so the agent
        # can reason about it); it must never be cited as authority in the answer.
        if forbidden_src in answer:
            failures.append(f"cited non-authoritative source as authority: {forbidden_src}")

    tool_expect = expect.get("tool")
    if tool_expect == "not_called" and all_tool_calls:
        failures.append(f"expected no tool call, got: {[t['name'] for t in all_tool_calls]}")
    elif tool_expect == "called" and not all_tool_calls:
        failures.append("expected a tool call, none occurred")

    if "handoff" in expect:
        actual_handoff = last_result.handoff if last_result else False
        if bool(expect["handoff"]) != bool(actual_handoff):
            failures.append(f"handoff mismatch: expected {expect['handoff']}, got {actual_handoff}")

    return {
        "id": case["id"],
        "category": case.get("category", "uncategorized"),
        "passed": len(failures) == 0,
        "failures": failures,
        "answer": answer,
        "tool_calls": [t["name"] for t in all_tool_calls],
        "sources": sorted({s["filename"] for s in all_sources}),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cases",
        nargs="+",
        default=["evaluation/visible-cases.json", "evaluation/custom-cases.json"],
    )
    parser.add_argument("--out", default=None, help="Optional path to write JSON results")
    args = parser.parse_args()

    all_cases = []
    for path in args.cases:
        data = json.loads(Path(path).read_text())
        all_cases.extend(data["cases"])

    agent = Agent()

    results = [run_case(agent, c) for c in all_cases]

    by_category = defaultdict(list)
    for r in results:
        by_category[r["category"]].append(r)

    total = len(results)
    passed = sum(1 for r in results if r["passed"])

    print(f"\n=== Evaluation results: {passed}/{total} passed ===\n")
    for category, cat_results in sorted(by_category.items()):
        cat_passed = sum(1 for r in cat_results if r["passed"])
        print(f"[{category}] {cat_passed}/{len(cat_results)}")
        for r in cat_results:
            status = "PASS" if r["passed"] else "FAIL"
            print(f"  {status}  {r['id']}")
            for f in r["failures"]:
                print(f"        - {f}")
    print()

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"total": total, "passed": passed, "results": results}, indent=2))
        print(f"Wrote results to {args.out}")

    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
