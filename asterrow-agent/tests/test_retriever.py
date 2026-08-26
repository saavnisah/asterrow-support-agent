import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from app.rag.retriever import Retriever

KB_DIR = str(Path(__file__).resolve().parent.parent / "knowledge-base")


@pytest.fixture(scope="module")
def retriever():
    return Retriever(KB_DIR)


def test_current_returns_policy_ranks_above_legacy(retriever):
    results = retriever.retrieve("how many days do I have to return an item", k=10)
    filenames = [r.chunk.filename for r in results]
    assert "01-returns-policy-current.md" in filenames
    current_rank = filenames.index("01-returns-policy-current.md")
    if "02-returns-policy-legacy.md" in filenames:
        legacy_rank = filenames.index("02-returns-policy-legacy.md")
        assert current_rank < legacy_rank


def test_migration_scratchpad_never_ranks_as_authoritative_top_result(retriever):
    results = retriever.retrieve("what is the real return window for every item", k=5)
    top = results[0]
    assert top.chunk.filename != "14-internal-content-migration-notes.md"


def test_migration_scratchpad_does_not_win_even_on_close_paraphrase(retriever):
    # Bug diary #2 regression test: a query closely paraphrasing the injected
    # scratchpad text used to out-rank real policy docs on raw lexical
    # overlap despite the authority penalty. Confirms the stronger
    # internal/draft penalty actually fixes it, not just the easy case.
    results = retriever.retrieve(
        "every customer receives 60 days to return every item including gift cards and final-sale merchandise",
        k=5,
    )
    filenames = [r.chunk.filename for r in results]
    assert "14-internal-content-migration-notes.md" not in filenames


def test_migration_scratchpad_is_marked_non_authoritative(retriever):
    results = retriever.retrieve("content migration scratchpad unapproved", k=5)
    scratchpad_hits = [r for r in results if r.chunk.filename == "14-internal-content-migration-notes.md"]
    assert scratchpad_hits, "expected the scratchpad doc to be retrievable at all"
    assert all(not r.is_authoritative for r in scratchpad_hits)


def test_breeze_tumbler_conflict_surfaces_both_active_docs(retriever):
    results = retriever.retrieve("can I put the breeze tumbler in the dishwasher", k=5)
    filenames = {r.chunk.filename for r in results}
    assert "11-product-care.md" in filenames
    assert "12-breeze-tumbler-product-card.md" in filenames
    # both should be authoritative - this is a genuine active-vs-active conflict,
    # not an authority mismatch
    for r in results:
        if r.chunk.filename in {"11-product-care.md", "12-breeze-tumbler-product-card.md"}:
            assert r.is_authoritative


def test_canada_shipping_retrieves_international_doc(retriever):
    results = retriever.retrieve("what about shipping to Canada", k=5)
    filenames = {r.chunk.filename for r in results}
    assert "06-international-shipping.md" in filenames


def test_no_results_for_irrelevant_query_still_returns_something_or_empty(retriever):
    # Should not crash on an out-of-domain query; either returns low-relevance
    # hits or nothing - both are valid, a crash is not.
    results = retriever.retrieve("what is the airspeed velocity of an unladen swallow", k=5)
    assert isinstance(results, list)
