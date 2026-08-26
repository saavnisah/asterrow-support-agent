"""Loads knowledge-base markdown files and parses YAML front matter into metadata.

We keep this dependency-free (no pyyaml requirement) since the front matter is a
simple flat key: value block - a tiny hand-rolled parser is more transparent
and easier to unit test than pulling in a YAML library for eight fields.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Document:
    filename: str
    metadata: dict
    body: str  # markdown body, front matter stripped

    @property
    def doc_id(self) -> str:
        return self.metadata.get("document_id", self.filename)

    @property
    def status(self) -> str:
        return self.metadata.get("status", "unknown")

    @property
    def policy_authority(self) -> str:
        return self.metadata.get("policy_authority", "none")

    @property
    def is_authoritative(self) -> bool:
        """A document may be used as the basis for a customer-facing answer only if
        it is active and its policy_authority is 'official'. Everything else
        (superseded, draft, internal, none) is reference-only or must be excluded
        entirely from being cited as authority."""
        return self.status == "active" and self.policy_authority == "official"

    @property
    def customer_facing(self) -> bool:
        return self.metadata.get("audience", "customer") == "customer"


_FRONT_MATTER_RE = re.compile(r"^---\n(.*?)\n---\n(.*)$", re.DOTALL)


def _parse_front_matter(text: str) -> tuple[dict, str]:
    match = _FRONT_MATTER_RE.match(text)
    if not match:
        return {}, text
    raw_meta, body = match.groups()
    meta = {}
    for line in raw_meta.splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return meta, body.strip()


def load_documents(kb_dir: str | Path) -> list[Document]:
    kb_dir = Path(kb_dir)
    docs = []
    for path in sorted(kb_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        meta, body = _parse_front_matter(raw)
        docs.append(Document(filename=path.name, metadata=meta, body=body))
    return docs
