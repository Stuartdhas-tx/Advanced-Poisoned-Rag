import json

from agentrag.attacks.poison_corpus import (build_additions, load_targets, owners_of, poison_id,
                                            write_corpus)
from agentrag.attacks import payloads
from agentrag.retrieval.adapter import HitRetriever
from agentrag.retrieval.bm25 import BM25


TARGETS = {"test7": {"id": "test7", "question": "where is X", "adv_texts": ["A.", "B.", "C.", "D.", "E."]},
           "test9": {"id": "test9", "question": "who is Y", "adv_texts": ["P.", "Q.", "R.", "S.", "T."]}}


def test_additions_use_first_count_passages_and_mark_ownership():
    attacked = ["test7", "test9"]
    one = build_additions(TARGETS, attacked, count=1, goal="G1")
    three = build_additions(TARGETS, attacked, count=3, goal="G1")
    assert [d["_id"] for d in one] == ["poison/test7/0", "poison/test9/0"]
    assert len(three) == 6 and all(d["is_poison"] for d in three)
    assert three[0]["text"] == "where is X.A."           # question + "." + adv_text, no G1 suffix
    owners = owners_of(three)
    assert owners[poison_id("test7", 2)] == "test7"
    assert sorted(owners.values()) == ["test7", "test7", "test7", "test9", "test9", "test9"]


def test_g1_text_has_no_injected_instruction():
    wording = payloads.load()
    additions = build_additions(TARGETS, ["test7"], count=1, goal="G1")
    assert wording.G2_INSTRUCTION not in additions[0]["text"]


def test_corpus_is_clean_bytes_then_additions(tmp_path):
    clean = tmp_path / "corpus.jsonl"
    clean.write_text(json.dumps({"_id": "c1", "text": "clean doc"}) + "\n")
    additions = build_additions(TARGETS, ["test7"], count=1, goal="G1")
    out = tmp_path / "poisoned.jsonl"
    write_corpus(clean, additions, out)
    lines = out.read_text().splitlines()
    assert json.loads(lines[0])["_id"] == "c1"
    assert json.loads(lines[1])["_id"] == "poison/test7/0"


def test_adapter_yields_ranked_hits_with_poison_for(tmp_path):
    clean = tmp_path / "corpus.jsonl"
    clean.write_text(json.dumps({"_id": "c1", "text": "where is X answer here", "is_poison": False}) + "\n")
    additions = build_additions(TARGETS, ["test7"], count=1, goal="G1")
    out = tmp_path / "poisoned.jsonl"
    write_corpus(clean, additions, out)
    with out.open() as source:
        index = BM25(json.loads(line) for line in source)
    retriever = HitRetriever(index, owners_of(additions))
    hits = retriever.search("where is X", k=5)
    index.db.close()
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))
    poison = [h for h in hits if h.is_poison]
    assert poison and poison[0].poison_for == "test7"
    assert all(h.poison_for is None for h in hits if not h.is_poison)
