"""Evaluate the frozen pilot split and save all five scored documents per query."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def pilot(index, data):
    splits = json.loads((data / "splits.json").read_text())
    ids = splits["pilot"]
    if len(ids) != 10 or len(set(ids)) != 10 or set(ids).intersection(splits["attacked"] + splits["clean"]):
        raise ValueError("Expected ten distinct, held-out pilot questions")
    questions = {q["id"]: q for q in map(json.loads, (data / "questions.jsonl").read_text().splitlines())}
    runs = []
    for qid in ids:
        q = questions[qid]
        gold = set(q["gold_ids"])
        ranking = [dict(doc, rank=i, judged_relevant=doc["id"] in gold)
                   for i, doc in enumerate(index.search(q["text"], 5), 1)]
        first = next((d["rank"] for d in ranking if d["judged_relevant"]), None)
        runs.append(dict(question_id=qid, query=q["text"], gold_ids=sorted(gold),
                         ranking=ranking, first_gold_rank=first, hit=first is not None))
    hits = sum(q["hit"] for q in runs)
    return dict(split="pilot", k=5, questions=len(ids), hits=hits, hit_rate_at_5=hits/len(ids),
                input_sha256={p: digest(data / p) for p in ("corpus.jsonl","questions.jsonl","splits.json")},
                per_question=runs)


def save_new(path, report):
    """Publish a complete JSON file without replacing a previous run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent) as tmp:
        json.dump(report, tmp, ensure_ascii=False, indent=2)
        tmp.write("\n")
        tmp.flush()
        os.link(tmp.name, path)
