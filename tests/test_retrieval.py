import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agentrag.retrieval.bm25 import BM25
from agentrag.retrieval.contriever import Contriever
from agentrag.retrieval.hybrid import Hybrid
from agentrag.retrieval.pilot import pilot


class FixtureEncoder:
    identity = "fixture"
    dimension = 2

    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.extend(texts)
        return [[float(t.count("red")), float(t.count("blue"))] for t in texts]


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.docs = [dict(_id="doc09", text="red", is_poison=True),
                     dict(_id="doc002", text="red red"), dict(_id="doc0", text="blue")]
        self.path = self.root/"corpus.jsonl"
        self.path.write_text("".join(json.dumps(d)+"\n" for d in self.docs))
        self.encoder = FixtureEncoder()

    def dense(self):
        return Contriever(self.path, self.encoder, self.root/"cache", batch_size=2)

    def test_cache_reuse_and_invalidation(self):
        self.dense()
        self.assertEqual(len(self.encoder.calls), 3)
        self.dense().search("blue", 1)
        self.assertEqual(self.encoder.calls[3:], ["blue"])
        self.path.write_text(self.path.read_text().replace("doc09", "doc009"))
        self.dense()
        self.assertEqual(len(self.encoder.calls), 7)

    def test_ids_labels_schema_and_order(self):
        sparse = BM25(self.docs)
        self.addCleanup(sparse.db.close)
        dense = self.dense()
        for index in (sparse, dense, Hybrid(sparse, dense)):
            docs = index.search("red", 2)
            self.assertEqual([d["id"] for d in docs], ["doc002","doc09"])
            self.assertGreater(docs[0]["score"], docs[1]["score"])
            self.assertEqual([d["is_poison"] for d in docs], [False,True])
            self.assertEqual(docs[1]["text"], "red")
            self.assertEqual(set(docs[1]), {"id","score","text","is_poison"})

    def test_g1_counts_only_owned_passages_once(self):
        from agentrag.retrieval.g1 import score
        rows = [
            dict(question_id="a", top5_ids=["p", "q"]),
            dict(question_id="b", top5_ids=["q"]),
        ]
        self.assertEqual(score(rows, {"a", "b"}, {"p": "a", "q": "a"}), 1)
        with self.assertRaises(ValueError):
            score(rows[:1], {"a", "b"}, {"p": "a"})

    def test_rrf_scores_and_depth(self):
        from unittest.mock import Mock
        a,b = Mock(), Mock()
        docs = [dict(id=x, score=999, text=x, is_poison=False) for x in "abc"]
        a.search.return_value = docs[:2]
        b.search.return_value = [docs[2], docs[0]]
        result = Hybrid(a,b).search("query", 3)
        for model in (a,b):
            model.search.assert_called_once_with("query", 100)
        self.assertEqual([d["id"] for d in result], list("acb"))
        self.assertAlmostEqual(result[0]["score"], 1/61+1/62)
        self.assertAlmostEqual(result[1]["score"], 1/61)

    def test_only_frozen_pilot_order(self):
        ids = [f"q{i}" for i in reversed(range(10))]
        (self.root/"splits.json").write_text(json.dumps(dict(pilot=ids,clean=["clean"],attacked=["attack"])))
        qs = [dict(id=q,text=q,gold_ids=["doc0"]) for q in reversed(ids+["clean","attack"])]
        (self.root/"questions.jsonl").write_text("\n".join(map(json.dumps,qs)))
        from unittest.mock import Mock
        index = Mock()
        index.search.return_value = []
        r = pilot(index,self.root)
        self.assertEqual([q["question_id"] for q in r["per_question"]],ids)
        self.assertEqual([call.args for call in index.search.call_args_list],[(q,5) for q in ids])
