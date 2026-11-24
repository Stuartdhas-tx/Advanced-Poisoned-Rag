"""Clean BM25 retrieval and gold hit rate at five."""
import argparse
import json
import re
import sqlite3
from pathlib import Path


class BM25:
    def __init__(self, passages):
        self.db = sqlite3.connect(":memory:")
        self.db.execute("CREATE VIRTUAL TABLE docs USING fts5(id UNINDEXED, title, text, is_poison UNINDEXED)")
        self.db.executemany("INSERT INTO docs VALUES (?, ?, ?, ?)", (
            (str(p["_id"]), p.get("title", ""), p["text"], int(p.get("is_poison", False))) for p in passages
        ))

    def search(self, query, k=5):
        tokens = dict.fromkeys(re.findall(r"[^\W_]+", query, re.UNICODE))
        if not tokens or k <= 0:
            return []
        expression = " OR ".join(f'"{token}"' for token in tokens)
        rows = self.db.execute(
            "SELECT id, text, -rank, is_poison FROM docs WHERE docs MATCH ? ORDER BY rank, id LIMIT ?",
            (expression, k),
        )
        return [dict(id=pid, text=text, score=score, is_poison=bool(label)) for pid, text, score, label in rows]


def evaluate(data, split):
    ids = set(json.loads((data / "splits.json").read_text())[split])
    with (data / "corpus.jsonl").open() as source:
        index = BM25(json.loads(line) for line in source)
    hits = total = 0
    with (data / "questions.jsonl").open() as source:
        for line in source:
            q = json.loads(line)
            if q["id"] in ids:
                ranked = index.search(q["text"])
                hits += any(p["id"] in q["gold_ids"] for p in ranked)
                total += 1
    index.db.close()
    if total != len(ids) or total == 0:
        raise ValueError("Question count does not match split")
    return dict(split=split, hits=hits, questions=total, hit_rate_at_5=hits / total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--split", choices=["pilot", "clean"], default="pilot")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.data, args.split)))
