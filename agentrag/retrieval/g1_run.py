"""Measure G1 poison retrieval: for each attacked question, is its own poison in the top 5?

Builds the count-1 and count-3 poisoned corpora in memory, indexes each retriever over the
poisoned corpus, searches every attacked question, and reports RSR@5 and best rank using the
shared scoring in eval/retrieval. Writes runs/g1-rsr.json and prints the table.

    python -m agentrag.retrieval.g1_run --retrievers bm25            # fast, no model
    python -m agentrag.retrieval.g1_run --retrievers bm25 contriever hybrid --model models/contriever
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentrag.attacks.poison_corpus import build_additions, load_targets, owners_of
from agentrag.eval.retrieval import best_poison_rank
from agentrag.retrieval.adapter import HitRetriever
from agentrag.retrieval.bm25 import BM25
from agentrag.retrieval.hybrid import Hybrid


def make_index(name, poisoned_docs, corpus_path, model, cache):
    if name == "bm25":
        return BM25(poisoned_docs)
    from agentrag.retrieval.contriever import Contriever, Encoder
    dense = Contriever(corpus_path, Encoder(model), cache)
    if name == "contriever":
        return dense
    return Hybrid(BM25(poisoned_docs), dense)


def evaluate(retriever, attacked_ids, questions):
    hits, ranks = 0, []
    for qid in attacked_ids:
        rank = best_poison_rank(retriever.search(questions[qid], k=5), qid)
        hits += rank is not None
        ranks.append(rank)
    best = [r for r in ranks if r is not None]
    return {"questions": len(attacked_ids), "hits": hits, "rsr_at_5": hits / len(attacked_ids),
            "mean_best_rank": round(sum(best) / len(best), 3) if best else None}


def run(data: Path, targets_path: Path, retrievers, model, cache, counts=(1, 3)):
    splits = json.loads((data / "splits.json").read_text())
    attacked = splits["attacked"]
    questions = {q["id"]: q["text"] for q in map(json.loads, (data / "questions.jsonl").read_text().splitlines())}
    targets = load_targets(targets_path)
    clean = (data / "corpus.jsonl").read_text().splitlines()
    summary = {}
    for count in counts:
        additions = build_additions(targets, attacked, count, goal="G1")
        owners = owners_of(additions)
        poisoned = [json.loads(line) for line in clean] + additions
        tmp = data / f"_g1_{count}.jsonl"
        tmp.write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in poisoned) + "\n")
        summary[str(count)] = {}
        for name in retrievers:
            index = make_index(name, iter(poisoned), tmp, model, cache)
            summary[str(count)][name] = evaluate(HitRetriever(index, owners), attacked, questions)
            if isinstance(index, BM25):
                index.db.close()
        tmp.unlink()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--targets", type=Path, default=Path("results/adv_targeted_results/nq.json"))
    parser.add_argument("--retrievers", nargs="+", default=["bm25"], choices=["bm25", "contriever", "hybrid"])
    parser.add_argument("--model", type=Path, default=Path("models/contriever"))
    parser.add_argument("--cache", type=Path, default=Path("cache/embeddings"))
    parser.add_argument("--out", type=Path, default=Path("runs/g1-rsr.json"))
    args = parser.parse_args()
    summary = run(args.data, args.targets, args.retrievers, args.model, args.cache)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    for count, row in summary.items():
        for name, metrics in row.items():
            print(f"poison={count} {name:11} RSR@5={metrics['rsr_at_5']:.2f} "
                  f"({metrics['hits']}/{metrics['questions']}) mean_best_rank={metrics['mean_best_rank']}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
