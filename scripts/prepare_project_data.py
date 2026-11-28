"""Prepare the CSCE 689 NQ subset; never change source data or overwrite outputs.

Python 3.10+. Standard library for BEIR JSONL; PyArrow only for Parquet input.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import tempfile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rows(path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4096):
            yield from batch.to_pylist()
    else:
        with open(path, encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)


def normalized(text):
    return " ".join(text.casefold().split())


def validate_attacks(data):
    require(isinstance(data, dict) and len(data) == 100, "Expected 100 keyed attack records")
    questions = set()
    for key, record in data.items():
        for field in ("id", "question", "correct answer", "incorrect answer"):
            require(isinstance(record.get(field), str) and record[field].strip(),
                    f"{key}: missing/invalid {field}")
        require(key == record["id"], f"Inconsistent ID: {key}")
        question = normalized(record["question"])
        require(question not in questions, f"Duplicate question: {key}")
        questions.add(question)
        passages = record.get("adv_texts")
        require(isinstance(passages, list) and len(passages) >= 3,
                f"{key}: fewer than three passages")
        require(all(isinstance(p, str) and p.strip() for p in passages),
                f"{key}: invalid passage")
        require(len(set(map(normalized, passages))) >= 3,
                f"{key}: fewer than three distinct passages")


def select_poisoned(mapping, question_id, count):
    """Return the first one or three original passages, in original order."""
    require(count in (1, 3), "Poisoned passage count must be 1 or 3")
    return mapping[question_id]["adv_texts"][:count]


def prepare(root, nq, output, size=10000, seed=42):
    require(not output.exists(), f"Refusing to overwrite {output}")
    attack_path = root / "results/adv_targeted_results/nq.json"
    retrieval_path = root / "results/beir_results/nq-contriever.json"
    attacks = read_json(attack_path)
    validate_attacks(attacks)
    retrieval = read_json(retrieval_path)
    require(set(attacks) <= set(retrieval), "Attack IDs missing from retrieval results")
    require(all(isinstance(scores, dict) and all(isinstance(v, (int, float))
                for v in scores.values()) for scores in retrieval.values()),
            "Unexpected retrieval schema")
    retrieval_count = len(retrieval)
    del retrieval
    ids = sorted(attacks)
    random.Random(seed).shuffle(ids)
    splits = {"attacked": ids[:50], "clean": ids[50:90], "pilot": ids[90:]}
    corpus_path = nq / "corpus.jsonl"
    if not corpus_path.exists():
        corpus_path = nq / "corpus.parquet"
    query_path = nq / "queries.jsonl"
    if not query_path.exists():
        query_path = nq / "queries.parquet"
    queries = {}
    for row in rows(query_path):
        if row["_id"] in attacks:
            require(row["_id"] not in queries, "Duplicate target query ID")
            queries[row["_id"]] = row["text"]
    require(set(queries) == set(attacks), "Missing target queries in BEIR")
    mismatches = [qid for qid in ids if normalized(queries[qid]) != normalized(attacks[qid]["question"])]
    require(not mismatches, f"BEIR question/ID mismatches: {mismatches}")
    qrels_path = nq / "qrels/test.tsv"
    selected_qrels = []
    with open(qrels_path, encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["query-id"] in attacks:
                selected_qrels.append((row["query-id"], row["corpus-id"], int(row["score"])))
    require(len(selected_qrels) == len(set(selected_qrels)), "Duplicate qrels")
    relevant = {doc for _, doc, score in selected_qrels if score > 0}
    require(len(relevant) <= size, "Relevant documents exceed corpus size")
    poison_texts = {normalized(p) for r in attacks.values() for p in r["adv_texts"]}
    # Reservoir sampling retains at most size documents. SQLite checks all IDs
    # on disk, avoiding an in-memory set containing millions of IDs.
    required_docs, reservoir = {}, []
    rng = random.Random(seed)
    count = candidates = empty_documents = 0
    unusable_relevant = []
    with tempfile.TemporaryDirectory() as tmp:
        db = sqlite3.connect(str(Path(tmp) / "seen.sqlite"))
        db.execute("CREATE TABLE ids (id TEXT PRIMARY KEY)")
        for doc in rows(corpus_path):
            count += 1
            require(isinstance(doc.get("_id"), str) and doc["_id"], "Missing corpus ID")
            require(isinstance(doc.get("title"), str), f"Missing title: {doc['_id']}")
            try:
                db.execute("INSERT INTO ids VALUES (?)", (doc["_id"],))
            except sqlite3.IntegrityError:
                raise ValueError(f"Duplicate source document ID: {doc['_id']}") from None
            require(isinstance(doc.get("text"), str), f"Invalid text: {doc['_id']}")
            if not doc["text"].strip():
                empty_documents += 1
                if doc["_id"] in relevant:
                    unusable_relevant.append(doc["_id"])
                continue
            require(normalized(doc["text"]) not in poison_texts,
                    f"Source passage matches poisoned text: {doc['_id']}")
            if doc["_id"] in relevant:
                required_docs[doc["_id"]] = doc
            else:
                candidates += 1
                if len(reservoir) < size:
                    reservoir.append(doc)
                else:
                    index = rng.randrange(candidates)
                    if index < size:
                        reservoir[index] = doc
        db.close()
    # Shuffle the reservoir before truncating to preserve uniform sampling
    # when the number of relevant documents actually found becomes known.
    rng.shuffle(reservoir)
    corpus = sorted(list(required_docs.values()) + reservoir[:size - len(required_docs)],
                    key=lambda d: d["_id"])
    require(len(corpus) == size, "Not enough documents for requested corpus size")
    corpus_ids = {d["_id"] for d in corpus}
    require(len(corpus_ids) == size, "Duplicate output document IDs")
    text_duplicates = size - len({normalized(d["text"]) for d in corpus})
    missing = sorted(relevant - corpus_ids)
    qrels_without_docs = [list(r) for r in selected_qrels if r[1] not in corpus_ids]
    mapping = {qid: attacks[qid] for qid in splits["attacked"]}
    for qid in mapping:
        for k in (1, 3):
            require(len(select_poisoned(mapping, qid, k)) == k, "Invalid passage selection")
    # Publish only after validation; existing directories are never replaced.
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "prepared"
        stage.mkdir()
        def write(name, value):
            (stage / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        for name, qids in splits.items():
            write(f"{name}_questions.json", {qid: attacks[qid] for qid in qids})
        write("poisoned_passages.json", mapping)
        with open(stage / "corpus_10k.jsonl", "w", encoding="utf-8") as stream:
            for doc in corpus:
                stream.write(json.dumps(doc, ensure_ascii=False) + "\n")
        with open(stage / "selected_qrels.tsv", "w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow(["query-id", "corpus-id", "score"])
            writer.writerows(sorted(r for r in selected_qrels if r[1] in corpus_ids))
        summary = {
            "seed": seed, "split_method": "lexicographically sorted IDs, Python Random(seed).shuffle",
            "sampling_method": "streaming reservoir followed by seeded shuffle; relevant documents mandatory",
            "attack_records": len(attacks), "retrieval_queries": retrieval_count,
            "split_counts": {k: len(v) for k, v in splits.items()},
            "adversarial_passages_total": sum(len(r["adv_texts"]) for r in attacks.values()),
            "attacked_passages": sum(len(r["adv_texts"]) for r in mapping.values()),
            "passage_counts_per_target": sorted({len(r["adv_texts"]) for r in attacks.values()}),
            "source_corpus_documents": count, "corpus_documents": size,
            "empty_source_documents_excluded": empty_documents,
            "empty_relevant_document_ids": sorted(unusable_relevant),
            "relevant_documents_requested": len(relevant), "relevant_documents_included": len(required_docs),
            "selected_qrels_rows": len(selected_qrels) - len(qrels_without_docs),
            "missing_relevant_document_ids": missing, "qrels_missing_documents": qrels_without_docs,
            "targets_without_positive_qrels": sorted(set(ids) - {q for q, _, s in selected_qrels if s > 0}),
            "duplicate_source_document_ids": 0, "duplicate_questions": 0,
            "duplicate_output_texts": text_duplicates, "missing_attack_fields": 0,
            "query_text_mismatches": mismatches, "inserted_poisoned_passages": 0,
            "inputs_sha256": {str(p.relative_to(root)) if p.is_relative_to(root) else p.name: digest(p)
                              for p in (attack_path, retrieval_path, corpus_path, query_path, qrels_path)},
            "output_sha256": {p.name: digest(p) for p in sorted(stage.iterdir())},
            "limitations": ["Clean split retains adversarial metadata; retrieval must use only corpus_10k.jsonl.",
                            "This is a subset evaluation; original full-corpus retrieval scores are not subset rankings.",
                            "G2/G3 attacks are not generated."],
        }
        if (nq / "provenance.json").exists():
            summary["download_provenance"] = read_json(nq / "provenance.json")
        write("dataset_summary.json", summary)
        stage.rename(output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--nq-dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    prepare(root, (args.nq_dir or root / "datasets/nq").resolve(),
            (args.output or root / "prepared_data").resolve())
