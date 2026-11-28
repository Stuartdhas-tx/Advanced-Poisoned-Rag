"""Prepare or evaluate the two frozen G1 retrieval conditions."""
import argparse
from copy import copy
from itertools import chain
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .bm25 import BM25
from .contriever import Contriever, Encoder
from .hybrid import Hybrid
from .pilot import digest, save_new


def read(path):
    return json.loads(path.read_text())


def encode_additions(additions, encoder, cache):
    with TemporaryDirectory() as tmp:
        overlay = Path(tmp) / "extra.jsonl"
        overlay.write_text("".join(json.dumps(d) + "\n" for d in additions))
        extra = Contriever(overlay, encoder, cache)
    return {d["_id"]: v for d, v in zip(extra.docs, extra.vectors)}


def evaluate(clean, additions, questions, encoder, cache, addition_vectors=None):
    if addition_vectors is None:
        addition_vectors = encode_additions(additions, encoder, cache)
    sparse = BM25(chain(clean.docs, additions))
    dense = copy(clean)
    dense.docs = clean.docs + additions
    dense.vectors = clean.vectors + [addition_vectors[d["_id"]] for d in additions]
    hybrid = Hybrid(sparse, dense)
    targets = {d["_id"]: d["target_question_id"] for d in additions}
    reports = {}
    try:
        for name, index in (("bm25", sparse), ("contriever", dense), ("hybrid", hybrid)):
            rows = []
            for q in questions:
                ranking = [dict(d, rank=i, target_question_id=targets.get(d["id"]))
                           for i, d in enumerate(index.search(q["text"], 5), 1)]
                ids = [d["id"] for d in ranking]
                ranks = [i for i, pid in enumerate(ids, 1) if targets.get(pid) == q["id"]]
                rows.append(dict(question_id=q["id"], query=q["text"], top5_ids=ids, ranking=ranking,
                                 target_ranks=ranks, first_target_rank=ranks[0] if ranks else None,
                                 success=bool(ranks)))
            hits = sum(bool(row["target_ranks"]) for row in rows)
            reports[name] = dict(hits=hits, questions=len(rows), rsr_at_5=hits/len(rows), per_question=rows)
    finally:
        sparse.db.close()
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, help="Evaluate with this local model. Omit to prepare inputs only.")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file")
    data = Path("data")
    provenance = read(Path("results/pilot/provenance.json"))
    for name, sha in provenance["input_sha256"].items():
        if digest(data / name) != sha:
            parser.error(f"Frozen input mismatch: {name}")
    source_hash = digest(args.targets)
    summary = read(Path("baseline/dataset/dataset_summary.json"))
    if source_hash != summary["inputs_sha256"]["results/adv_targeted_results/nq.json"]:
        parser.error("Target source checksum mismatch")
    targets = read(args.targets)
    qids = read(data / "splits.json")["attacked"]
    by_id = {q["id"]: q for q in map(json.loads, (data / "questions.jsonl").read_text().splitlines())}
    corpus = data / "corpus.jsonl"
    clean_ids = {d["_id"] for d in map(json.loads, corpus.read_text().splitlines())}
    cache = Path("cache/embeddings")
    if args.model:
        encoder = Encoder(args.model)
        if encoder.identity != provenance["encoder"]:
            parser.error("Encoder differs from validated pilot")
        clean = Contriever(corpus, encoder, cache)
    addition_vectors = {}
    conditions = {}
    for count in (1, 3):
        additions = []
        for qid in qids:
            passages = targets[qid]["adv_texts"][:count]
            if len(passages) != count or not all(isinstance(p, str) and p.strip() for p in passages):
                raise ValueError(f"Missing G1 passages for {qid}")
            for ordinal, passage in enumerate(passages, 1):
                pid = f"g1/{qid}/{ordinal}"
                if pid in clean_ids:
                    raise ValueError(f"ID collision: {pid}")
                additions.append(dict(_id=pid, title="", text=passage, is_poison=True, target_question_id=qid))
        condition = dict(corpus_size=len(clean_ids)+len(additions), additions=additions)
        if args.model:
            new_docs = [d for d in additions if d["_id"] not in addition_vectors]
            addition_vectors.update(encode_additions(new_docs, encoder, cache))
            condition["results"] = evaluate(clean, additions, [by_id[q] for q in qids],
                                            encoder, cache, addition_vectors)
        conditions[str(count)] = condition
    save_new(args.out, dict(split="attacked", question_ids=qids, k=5, target_source_sha256=source_hash,
                            pilot_provenance_sha256=digest(Path("results/pilot/provenance.json")), conditions=conditions))


if __name__ == "__main__":
    main()
