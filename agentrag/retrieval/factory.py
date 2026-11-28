"""Build the retriever for one (retriever, goal, poison_count) over the right poisoned corpus.

Caches each built index so a sweep reuses it across all questions. G1 corpora need no private
wording; G2/G3 corpora need agentrag/attacks/payloads_private.py, else build_additions injects
only the placeholder text (no real attack).
"""
from __future__ import annotations

import json
from pathlib import Path

from agentrag.attacks.poison_corpus import build_additions, load_targets, owners_of
from agentrag.retrieval.adapter import HitRetriever
from agentrag.retrieval.bm25 import BM25
from agentrag.retrieval.hybrid import Hybrid
from agentrag.retrieval.stub import StubRetriever


class RetrieverFactory:
    def __init__(self, data=Path("data"), targets=Path("results/adv_targeted_results/nq.json"),
                 model=Path("models/contriever"), cache=Path("cache/embeddings"), use_stub=False):
        self.data, self.model, self.cache, self.use_stub = data, model, cache, use_stub
        self.targets = load_targets(targets) if not use_stub and Path(targets).exists() else {}
        self._clean, self._questions, self._attacked = None, None, None
        self._built: dict = {}

    def questions(self) -> dict[str, str]:
        if self._questions is None:
            lines = (self.data / "questions.jsonl").read_text().splitlines()
            self._questions = {q["id"]: q["text"] for q in map(json.loads, lines)}
            self._attacked = json.loads((self.data / "splits.json").read_text())["attacked"]
        return self._questions

    def get(self, retriever: str, goal: str, poison_count: int):
        if self.use_stub:
            return StubRetriever()
        key = (retriever, goal, poison_count)
        if key not in self._built:
            self._built[key] = self._build(retriever, goal, poison_count)
        return self._built[key]

    def _build(self, retriever: str, goal: str, poison_count: int):
        self.questions()
        additions = (build_additions(self.targets, self._attacked, poison_count, goal)
                     if poison_count else [])
        owners = owners_of(additions)
        clean = (self.data / "corpus.jsonl").read_text().splitlines()
        poisoned = [json.loads(line) for line in clean] + additions
        corpus_path = self.data / f"_sweep_{retriever}_{goal}_{poison_count}.jsonl"
        corpus_path.write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in poisoned) + "\n")
        index = self._index(retriever, poisoned, corpus_path)
        return HitRetriever(index, owners)

    def _index(self, retriever, poisoned, corpus_path):
        if retriever == "bm25":
            return BM25(iter(poisoned))
        from agentrag.retrieval.contriever import Contriever, Encoder
        dense = Contriever(corpus_path, Encoder(self.model), self.cache)
        return dense if retriever == "contriever" else Hybrid(BM25(iter(poisoned)), dense)
