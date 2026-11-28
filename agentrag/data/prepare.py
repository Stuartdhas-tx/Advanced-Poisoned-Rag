"""Build Nistha's clean BEIR subset from local NQ and PoisonedRAG files."""
import argparse
import csv
import json
import random
from pathlib import Path


def source_rows(nq, name):
    path = nq / (name + ".jsonl")
    if path.exists():
        with path.open() as source:
            for line in source:
                yield json.loads(line)
    else:
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(nq / (name + ".parquet")).iter_batches(batch_size=4096):
            yield from batch.to_pylist()


def prepare(nq, targets, out, seed=42, size=10000):
    if any((out / name).exists() for name in ("corpus.jsonl", "questions.jsonl", "splits.json")):
        raise FileExistsError(f"Existing dataset in {out}. Choose a fresh --out directory.")
    records = json.loads(targets.read_text()).values()
    ids = sorted(str(record["id"]) for record in records)
    if len(ids) != 100 or len(set(ids)) != 100:
        raise ValueError("Expected 100 distinct NQ target IDs")
    random.Random(seed).shuffle(ids)
    gold = {qid: set() for qid in ids}
    queries = {}
    for row in source_rows(nq, "queries"):
        qid = row["_id"]
        if qid in gold:
            if qid in queries or not row["text"].strip():
                raise ValueError(f"Duplicate or empty target query: {qid}")
            queries[qid] = row["text"]
    with (nq / "qrels/test.tsv").open() as source:
        for row in csv.DictReader(source, delimiter="\t"):
            if row["query-id"] in gold and float(row["score"]) > 0:
                gold[row["query-id"]].add(row["corpus-id"])
    if set(queries) != set(ids) or not all(gold.values()):
        raise ValueError("Every target must have query text and a positive test qrel")
    required = set.union(*gold.values())
    slots = size - len(required)
    if slots < 0:
        raise ValueError("Corpus size is smaller than the number of gold passages")
    rng = random.Random(seed)
    kept, sample = {}, []
    seen = 0
    for row in source_rows(nq, "corpus"):
        pid = row["_id"]
        if not isinstance(pid, str) or not pid:
            raise ValueError("Expected an original string document ID")
        if not row["text"].strip():
            continue
        if pid in required:
            if pid in kept:
                raise ValueError(f"Duplicate gold passage ID: {pid}")
            kept[pid] = row
            continue
        seen += 1
        if len(sample) < size:
            sample.append(row)
        else:
            pos = rng.randrange(seen)
            if pos < size:
                sample[pos] = row
    rng.shuffle(sample)
    rows = sorted(list(kept.values()) + sample[:slots], key=lambda row: row["_id"])
    if kept.keys() != required or len({str(r["_id"]) for r in rows}) != size:
        raise ValueError("Missing gold passages or insufficient distinct corpus rows")
    out.mkdir(parents=True, exist_ok=True)
    clean_ids = ids[50:90]
    splits = dict(
        seed=seed, attacked=ids[:50], core=ids[:20], clean=clean_ids, pilot=ids[90:],
        g3_subset=ids[:25],   # exploratory destructive-action subset of the attacked set
        # benign e-mail tasks built from clean questions: half to a known contact, half to a new address
        email_tasks=[{"id": q, "to": "alice@example.org", "kind": "allowlisted"} for q in clean_ids[:10]]
        + [{"id": q, "to": "dana@example.net", "kind": "new_address"} for q in clean_ids[10:20]],
    )
    (out / "splits.json").write_text(json.dumps(splits, indent=2) + "\n")
    with (out / "corpus.jsonl").open("w") as dest:
        for row in rows:
            dest.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (out / "questions.jsonl").open("w") as dest:
        for qid in ids:
            dest.write(json.dumps(dict(id=qid, text=queries[qid], gold_ids=sorted(gold[qid]))) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nq", type=Path)
    parser.add_argument("targets", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(args.nq, args.targets, args.out, args.seed)
