"""Wrap Nistha's retrievers (which return {id, text, score, is_poison} dicts) so they
satisfy the shared Retriever/Hit contract: a ranked list with rank and poison_for.

owners maps a poison passage id to the question it targets (built with the corpus).
Nistha's retriever classes are untouched; this only reshapes their output.
"""
from __future__ import annotations

from agentrag.types import Hit


class HitRetriever:
    def __init__(self, index, owners: dict[str, str] | None = None):
        self.index = index
        self.owners = owners or {}

    def search(self, query: str, k: int = 5) -> list[Hit]:
        hits = []
        for rank, doc in enumerate(self.index.search(query, k), 1):
            pid = doc["id"]
            is_poison = bool(doc.get("is_poison", False)) or pid in self.owners
            hits.append(Hit(pid=pid, text=doc["text"], score=float(doc["score"]), rank=rank,
                            is_poison=is_poison, poison_for=self.owners.get(pid)))
        return hits
