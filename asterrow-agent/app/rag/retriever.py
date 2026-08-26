"""Retrieval over knowledge-base chunks.

Design choice: BM25 (rank_bm25) instead of a neural embedding model.
Reasons, documented here so the tradeoff is explicit in review:
  1. This sandbox / many local dev setups can't reliably reach a model host to
     download embeddings, so BM25 keeps the system runnable with zero external
     downloads and zero embedding API cost.
  2. The corpus is a small, keyword-dense policy corpus (14 files) where lexical
     overlap ("return window", "final sale", "TrailPlus") is a strong signal.
  3. BM25 is deterministic and inspectable, which matters for reproducible
     evaluation - identical input always produces identical ranking, with no
     model-version drift between runs.
  4. Documented limitation (see README): BM25 will under-perform an embedding
     model on genuine paraphrases with low lexical overlap. Swapping in a
     sentence-transformer or hosted embedding call is a drop-in change behind
     the same Retriever interface (see `score()`).

Precedence / authority handling:
  - status='superseded' or 'draft' or policy_authority != 'official' docs are
    never treated as authority: their chunks are retrieved (so the agent can
    reason about them, e.g. to explicitly say "that's outdated") but are
    tagged `is_authoritative=False` and downweighted in ranking.
  - When multiple ACTIVE, official chunks about the same topic are retrieved
    with comparable scores, we deliberately do NOT collapse them to a single
    top-1 result - both are surfaced to the agent so it can detect and state
    a genuine conflict instead of silently picking one (see
    13-support-escalation.md "Source conflicts").
"""
from __future__ import annotations

from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from app.rag.chunker import Chunk, chunk_all
from app.rag.documents import Document, load_documents

_AUTHORITY_BOOST = 1.15
_SUPERSEDED_PENALTY = 0.55       # customer-facing, official, but outdated (e.g. legacy returns policy)
_INTERNAL_DRAFT_PENALTY = 0.12   # internal / draft / no policy_authority (e.g. migration scratchpad)


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in text.replace("/", " ").split() if t.isalnum() or any(c.isalnum() for c in t)]


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    is_authoritative: bool


class Retriever:
    def __init__(self, kb_dir: str):
        self.documents: list[Document] = load_documents(kb_dir)
        self.chunks: list[Chunk] = chunk_all(self.documents)
        self._corpus_tokens = [_tokenize(c.text) for c in self.chunks]
        self._bm25 = BM25Okapi(self._corpus_tokens)

    def retrieve(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        query_tokens = _tokenize(query)
        raw_scores = self._bm25.get_scores(query_tokens)

        results = []
        for chunk, raw_score in zip(self.chunks, raw_scores):
            doc_meta = chunk.metadata
            status = doc_meta.get("status", "unknown")
            authority = doc_meta.get("policy_authority", "none")
            audience = doc_meta.get("audience", "customer")
            is_authoritative = status == "active" and authority == "official"

            if is_authoritative:
                penalty = _AUTHORITY_BOOST
            elif authority == "none" or audience == "internal" or status == "draft":
                # Bug diary #2: a flat penalty for "not authoritative" wasn't
                # steep enough - a query closely paraphrasing the injected
                # migration-scratchpad text still out-scored real policy docs
                # on raw lexical overlap. Internal/draft/no-authority content
                # (the injection-test doc) gets a much harsher penalty than
                # merely-superseded-but-official content, since it should
                # essentially never look like a real answer.
                penalty = _INTERNAL_DRAFT_PENALTY
            else:
                penalty = _SUPERSEDED_PENALTY

            adjusted = raw_score * penalty
            results.append(RetrievedChunk(chunk=chunk, score=adjusted, is_authoritative=is_authoritative))

        results.sort(key=lambda r: r.score, reverse=True)
        # Drop zero-score (no lexical overlap at all) results
        results = [r for r in results if r.score > 0]
        return results[:k]
