import json
import tempfile
import unittest
from pathlib import Path

from agentrag.data.prepare import prepare
from agentrag.retrieval.bm25 import BM25, evaluate


class SetupTest(unittest.TestCase):
    def test_search_contract(self):
        index = BM25([{"_id": "p1", "text": "Venus orbits the Sun."}])
        result, = index.search('Venus?')
        self.assertEqual(set(result), {"id", "text", "score", "is_poison"})
        self.assertEqual(result["id"], "p1")
        self.assertFalse(result["is_poison"])
        self.assertEqual(index.search("..."), [])
        index.db.close()

    def test_prepare_and_evaluate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "qrels").mkdir()
            (root / "targets.json").write_text(json.dumps({str(i): {"id": i} for i in range(100)}))
            for name, count in [("queries", 100), ("corpus", 140)]:
                with (root / (name + ".jsonl")).open("w") as dest:
                    for i in range(count):
                        dest.write(json.dumps({"_id": str(i), "text": f"term{i}"}) + "\n")
            (root / "qrels/test.tsv").write_text("query-id\tcorpus-id\tscore\n" +
                                                "".join(f"{i}\t{i}\t1\n" for i in range(100)))
            out = root / "prepared"
            prepare(root, root / "targets.json", out, size=110)
            self.assertEqual(len((out / "corpus.jsonl").read_text().splitlines()), 110)
            split = json.loads((out / "splits.json").read_text())
            self.assertEqual(split["core"], split["attacked"][:20])
            self.assertEqual([len(split[s]) for s in ("attacked", "clean", "pilot")], [50, 40, 10])
            self.assertEqual(evaluate(out, "pilot")["hits"], 10)
